"""Figures of the paper, drawn from the files in results/ and live/ (no model and no raw run needed).

With pdflatex on the PATH the text is set by LaTeX in Times with Type-1 fonts, as ICML asks for.

Usage: python -m escalate.figures --out results/figures
"""
import argparse
import json
import os
import shutil

import matplotlib
import numpy as np
from matplotlib.figure import Figure

from .exact import ALPHAS, escalation_floor, uninformed_rate

TEX = shutil.which("pdflatex") is not None
PCT = r"\%" if TEX else "%"
DATASETS = (("math", "MATH"), ("mmlu_pro", "MMLU-Pro"))
CKPTS = ("32", "64", "128", "256", "end")
BLUE, ORANGE, GREEN = "#1F5FA8", "#C8590A", "#3C7A3A"
GREY, PALE = "#6B6B6B", "#E9ECEF"
STYLE = {"geom": ("Geometry", BLUE, "o"), "logit": ("Logit statistics", ORANGE, "s"), "both": ("Both", GREEN, "^")}

RC = {"font.family": "serif", "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7,
      "ytick.labelsize": 7, "legend.fontsize": 7, "axes.linewidth": 0.6, "xtick.major.width": 0.6,
      "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False,
      "axes.spines.right": False, "legend.frameon": False, "axes.titlelocation": "left", "lines.linewidth": 1.1,
      "lines.markersize": 4, "pdf.fonttype": 42, "pgf.texsystem": "pdflatex", "pgf.rcfonts": False,
      "pgf.preamble": r"\usepackage{times}\usepackage{amsmath}\usepackage{amssymb}"}


def new_figure(width, height):
    fig = Figure(figsize=(width, height), layout="constrained")
    if TEX:
        from matplotlib.backends.backend_pgf import FigureCanvasPgf
        FigureCanvasPgf(fig)
    return fig


def read(path):
    with open(path) as f:
        return json.load(f)


def operating(results="results", width=6.75, height=2.35):
    """Escalation rate against unrescued errors, between the floor and the rate of an uninformed score."""
    fig = new_figure(width, height)
    axes = fig.subplots(1, 2)
    for ax, (ds, title) in zip(axes, DATASETS):
        res = read(os.path.join(results, ds, f"{ds}_results.json"))
        pi = 1 - res["always_small"]["accuracy"]
        r = np.linspace(0, 0.13, 200)
        floor = 100 * np.array([escalation_floor(pi, x) for x in r])
        chance = 100 * np.array([uninformed_rate(pi, x) for x in r])
        ax.fill_between(100 * r, floor, chance, color=PALE, lw=0, zorder=0)
        ax.plot(100 * r, chance, color=GREY, lw=0.9, ls=(0, (4, 2)), label="Uninformed score", zorder=1)
        ax.plot(100 * r, floor, color=GREY, lw=0.9, label="Floor for any rule", zorder=1)
        for g in ("logit", "geom"):
            name, color, marker = STYLE[g]
            for kind, face, when in (("seq", color, "during generation"), ("end_only", "white", "at the end")):
                pts = [(100 * res[f"{g}/{kind}/{a}"]["unrescued"], 100 * res[f"{g}/{kind}/{a}"]["escalation_rate"])
                       for a in ALPHAS]
                ax.plot(*zip(*pts), color=color, marker=marker, mfc=face, mec=color, mew=0.9,
                        lw=1.1 if kind == "seq" else 0.8, ls="-" if kind == "seq" else ":",
                        label=f"{name}, {when}", zorder=3)
        ax.set(xlim=(0, 13), ylim=(0, 102), xticks=range(0, 13, 2), yticks=range(0, 101, 20),
               xlabel=f"Unrescued errors ({PCT} of requests)", title=title)
        ax.grid(axis="y", color="#D9D9D9", lw=0.4, zorder=0)
        ax.set_axisbelow(True)
    axes[0].set_ylabel(f"Escalated requests ({PCT})")
    h, l = axes[0].get_legend_handles_labels()
    order = [4, 5, 2, 3, 0, 1]
    fig.legend([h[i] for i in order], [l[i] for i in order], loc="outside right center", handlelength=2.4,
               labelspacing=0.7)
    return fig


def auroc(results="results", width=3.25, height=1.75):
    """Development AUROC of the probes at each checkpoint."""
    fig = new_figure(width, height)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (ds, title) in zip(axes, DATASETS):
        for g in ("geom", "logit"):
            name, color, marker = STYLE[g]
            rep = read(os.path.join(results, ds, f"{ds}_probe_{g}.json"))
            ax.plot(range(5), [rep[c]["dev_auroc"] for c in CKPTS], color=color, marker=marker, label=name,
                    ls="-" if g == "geom" else (0, (4, 1.5)))
        ax.set(xticks=range(5), xticklabels=CKPTS, xlim=(-0.3, 4.3), ylim=(0.5, 0.93), title=title,
               yticks=(0.5, 0.6, 0.7, 0.8, 0.9))
        ax.grid(axis="y", color="#D9D9D9", lw=0.4)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("AUROC (development set)")
    fig.supxlabel("Generated tokens at the checkpoint", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, columnspacing=1.6)
    return fig


def weight_shares(results="results", width=3.25, height=1.9):
    """Share of the probe's absolute weight on each block of features."""
    shares = read(os.path.join(results, "weight_shares.json"))
    parts = (("First generated state", ("first",), BLUE, None), ("Mean position", ("mean_pos",), "#8DB3DD", None),
             ("Last state", ("last",), ORANGE, None),
             ("Dispersion, velocity, speed, eff. dim.", ("disp", "mean_vel", "speed", "effdim"), "#D5D8DC", "////"))
    fig = new_figure(width, height)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (ds, title) in zip(axes, DATASETS):
        s, left = shares[f"{ds}_geom"], np.zeros(5)
        for label, blocks, color, hatch in parts:
            v = np.array([100 * sum(s[c][b] for b in blocks) for c in CKPTS])
            ax.barh(range(5), v, left=left, color=color, height=0.72, label=label, edgecolor="white", lw=0.5,
                    hatch=hatch)
            if blocks == ("first",):
                for y, x in enumerate(v):
                    ax.text(x / 2, y, f"{x:.0f}", ha="center", va="center", color="white", fontsize=7)
            left += v
        ax.set(yticks=range(5), yticklabels=CKPTS, xlim=(0, 100), xticks=(0, 25, 50, 75, 100), title=title)
        ax.invert_yaxis() if ds == "math" else None
        ax.tick_params(axis="y", length=0)
    axes[0].set_ylabel("Checkpoint (tokens)")
    fig.supxlabel(f"Share of absolute probe weight ({PCT})", fontsize=8)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncols=2, columnspacing=1.0,
               handlelength=1.2, handleheight=0.9)
    return fig


def exact_law(results="results", width=3.25, height=2.25):
    """Reported test rates against the 95% band of the exact law."""
    rows = read(os.path.join(results, "exact_law.json"))
    fig = new_figure(width, height)
    ax = fig.subplots()
    keys = [(ds, float(a)) for ds, _ in DATASETS for a in ALPHAS]
    for y, (ds, a) in enumerate(keys):
        mine = [r for r in rows if r["dataset"] == ds and r["alpha"] == a]
        ax.barh(y, 100 * (mine[0]["band_high"] - mine[0]["band_low"]), left=100 * mine[0]["band_low"], height=0.74,
                color=PALE, edgecolor="#B8BDC3", lw=0.5, zorder=1, label=f"95{PCT} band, exact law" if y == 0 else None)
        ax.plot([100 * mine[0]["expected_rate"]] * 2, [y - 0.37, y + 0.37], color="black", lw=1.0, zorder=2,
                label="Expected rate" if y == 0 else None)
        for r, dy in zip(mine, (-0.24, 0, 0.24)):
            name, color, marker = STYLE[r["features"]]
            ax.plot(100 * r["test_rate"], y + dy, marker=marker, color=color, ms=3, ls="none", zorder=3,
                    label=name if y == 0 else None)
    ax.set(yticks=range(6), yticklabels=[f"{dict(DATASETS)[ds]}, $\\alpha = {100 * a:.0f}\\%$" for ds, a in keys],
           xlim=(0, 14), xticks=range(0, 15, 2), xlabel=f"Unrescued errors ({PCT} of requests)")
    ax.invert_yaxis()
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#D9D9D9", lw=0.4)
    ax.set_axisbelow(True)
    fig.legend(*ax.get_legend_handles_labels(), loc="outside upper center", ncols=3, columnspacing=1.0,
               handlelength=1.3)
    return fig


def trajectories(live="live", width=6.75, height=2.2):
    """Predicted error over the checkpoints for the 50 live-check questions of each dataset."""
    import joblib
    ref = read(os.path.join(live, "ref.json"))
    fig = new_figure(width, height)
    axes = fig.subplots(1, 2, sharey=True)
    for ax, (ds, title) in zip(axes, DATASETS):
        tau = joblib.load(os.path.join(live, f"{ds}_geom", "probe.joblib"))["thresholds"][0.05]
        seen = set()
        for e in sorted(ref[ds], key=lambda e: not e["correct"]):
            p = e["prob"]["geom"]
            x = [i for i, c in enumerate(CKPTS) if p.get(c) is not None]
            ok = e["correct"]
            label = None if ok in seen else ("Final answer right" if ok else "Final answer wrong")
            seen.add(ok)
            ax.plot(x, [p[CKPTS[i]] for i in x], color=BLUE if ok else ORANGE, lw=0.7, alpha=0.75,
                    ls="-" if ok else (0, (4, 1.5)), marker="o" if ok else "s", ms=2.4, label=label)
        ax.axhline(tau, color="black", lw=0.9, ls=(0, (1, 1.2)), label=r"Threshold, $\alpha = 5\%$")
        ax.set(xticks=range(5), xticklabels=CKPTS, xlim=(-0.2, 4.2), ylim=(0, 1.02), title=title,
               xlabel="Generated tokens at the checkpoint")
    axes[0].set_ylabel("Predicted error")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside right center")
    return fig


FIGURES = {"operating": operating, "auroc": auroc, "weights": weight_shares, "exact_law": exact_law}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--live", default="live")
    ap.add_argument("--out", default="results/figures")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with matplotlib.rc_context(RC):
        for name, draw in FIGURES.items():
            draw(args.results).savefig(os.path.join(args.out, f"{name}.pdf"))
            print("wrote", os.path.join(args.out, f"{name}.pdf"))
        trajectories(args.live).savefig(os.path.join(args.out, "trajectories.pdf"))
        print("wrote", os.path.join(args.out, "trajectories.pdf"))


if __name__ == "__main__":
    main()
