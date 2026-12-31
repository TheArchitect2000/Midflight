"""LaTeX rows of the paper's tables, written from the result files so that no number is typed by hand.

The table of the baselines is written once results/<ds>/<ds>_baselines.json exists for both datasets
(python -m escalate.baselines runs/math math --out results/math/math_baselines.json).

Usage: python -m escalate.tables --out results/tables
"""
import argparse
import json
import os
from decimal import ROUND_HALF_UP, Decimal

from .exact import detection

NAMES = {"geom": "Geometry", "logit": "Logit statistics", "both": "Both"}
CKPTS = ("32", "64", "128", "256", "end")
# rows of baselines.py in the order of the table: (name, when the signal is read)
BASELINES = {"text": ("Question text (TF-IDF)", "before"), "prompt15": ("Prompt state, 15 components", "before"),
             "prompt": ("Prompt state", "before"), "first": ("First generated state", "during"),
             "entropy": ("Token entropy", "during"), "seqlik": ("Sequence likelihood", "during"),
             "logit": ("Logit statistics", "during"), "last": ("Last state", "during"),
             "nofirst": ("Trajectory without first state", "during"), "geom": ("Trajectory", "during"),
             "prompt+geom": ("Prompt state and trajectory", "before, during"), "verbal": ("Verbalized confidence", "end"),
             "logit@end": ("Logit statistics", "end"), "geom@end": ("Trajectory", "end")}


def read(path):
    with open(path) as f:
        return json.load(f)


def rounded(x, digits):
    """Half-up rounding of the stored decimal, so 0.8005 becomes 0.801."""
    return str(Decimal(repr(round(x, 10))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_UP))


def pct(x):
    return rounded(100 * x, 1)


def main_cells(results, ds, group, alpha):
    t = read(os.path.join(results, ds, f"test_{group}.json"))
    o, pi = t["by_alpha"][alpha], 1 - t["baselines"]["always_small_accuracy"]
    caught, false_esc = detection(pi, o["escalation_rate"], o["unrescued_errors"])
    return [pct(o["escalation_rate"]), rounded(o["small_tokens_before_escalation"], 0), pct(o["accuracy"]),
            pct(o["unrescued_errors"]), pct(caught), pct(false_esc), rounded(o["compute_vs_always_large"], 2)]


def main_table(results):
    """One line per alpha and feature set, MATH columns then MMLU-Pro columns."""
    lines = []
    for alpha, label in (("0.01", r"1\%"), ("0.05", r"5\%"), ("0.1", r"10\%")):
        for i, g in enumerate(NAMES):
            cells = main_cells(results, "math", g, alpha) + [""] + main_cells(results, "mmlu_pro", g, alpha)
            lines.append(" & ".join([label if i == 0 else "", NAMES[g], *cells]) + r" \\")
        lines.append(r"\midrule")
    for name, key, esc in (("Always small", "small", "0.0"), ("Always large", "large", "100.0")):
        cells = []
        for ds in ("math", "mmlu_pro"):
            cells += [""] if cells else []          # empty column between the two datasets
            b = read(os.path.join(results, ds, "test_geom.json"))["baselines"]
            unres = pct(1 - b["always_small_accuracy"]) if key == "small" else "0.0"
            comp = b["always_small_compute_vs_always_large"] if key == "small" else 1.0
            cells += [esc, "--", pct(b[f"always_{key}_accuracy"]), unres, "0.0" if key == "small" else "100.0",
                      "0.0" if key == "small" else "100.0", rounded(comp, 2)]
        lines.append(" & ".join(["--", name, *cells]) + r" \\")
    return "\n".join(lines) + "\n"


def timing_table(results):
    """The same probes read during generation and only at the end of the answer."""
    lines = []
    for ds, title in (("math", "MATH"), ("mmlu_pro", "MMLU-Pro")):
        res = read(os.path.join(results, ds, f"{ds}_results.json"))
        pi = 1 - res["always_small"]["accuracy"]
        for g in ("geom", "logit"):
            for kind, when in (("seq", "during"), ("end_only", "end")):
                cells = []
                for a in ("0.01", "0.05", "0.1"):
                    o = res[f"{g}/{kind}/{a}"]
                    cells += [pct(o["escalation_rate"]), pct(o["unrescued"]), pct(o["accuracy"])]
                first = title if (g, kind) == ("geom", "seq") else ""
                lines.append(" & ".join([first, NAMES[g] if kind == "seq" else "", when, *cells]) + r" \\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1]) + "\n"


def auroc_table(results):
    lines = []
    for ds, title in (("math", "MATH"), ("mmlu_pro", "MMLU-Pro")):
        for i, g in enumerate(NAMES):
            rep = read(os.path.join(results, ds, f"{ds}_probe_{g}.json"))
            lines.append(" & ".join([title if i == 0 else "", NAMES[g], *(rounded(rep[c]["dev_auroc"], 3) for c in CKPTS)])
                         + r" \\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1]) + "\n"


def law_table(results):
    lines = []
    rows = read(os.path.join(results, "exact_law.json"))
    for ds, title in (("math", "MATH"), ("mmlu_pro", "MMLU-Pro")):
        for i, a in enumerate((0.01, 0.05, 0.10)):
            mine = {r["features"]: r for r in rows if r["dataset"] == ds and r["alpha"] == a}
            r = mine["geom"]
            lines.append(" & ".join([title if i == 0 else "", f"{100 * a:.0f}", rounded(100 * r["expected_rate"], 2),
                                     f"[{pct(r['band_low'])}, {pct(r['band_high'])}]",
                                     *(pct(mine[g]["test_rate"]) for g in NAMES)]) + r" \\")
        lines.append(r"\midrule")
    return "\n".join(lines[:-1]) + "\n"


def simulation_table(results):
    lines, last = [], None
    for s in read(os.path.join(results, "exact_law_simulation.json")):
        size = (f"{s['n']:,}", f"{s['n_test']:,}")
        if last not in (None, size):
            lines.append(r"\midrule")
        q = {k: [pct(s[f"quantiles_{k}"][i]) for i in (0, -1)] for k in ("simulated", "exact")}
        lines.append(" & ".join([*(size if size != last else ("", "")), f"{100 * s['alpha']:.0f}",
                                 rounded(100 * s["mean_simulated"], 2), rounded(100 * s["mean_exact"], 2),
                                 pct(s["above_alpha_simulated"]), pct(s["above_alpha_exact"]),
                                 *(f"[{a}, {b}]" for a, b in q.values())]) + r" \\")
        last = size
    return "\n".join(lines) + "\n"


def baseline_table(results, alpha="0.05"):
    """All signals at one target, MATH columns then MMLU-Pro columns. Rows missing on a dataset show dashes."""
    reps = [read(os.path.join(results, ds, f"{ds}_baselines.json")) for ds in ("math", "mmlu_pro")]
    lines = []
    for kind, (name, when) in BASELINES.items():
        if not any(kind in rep for rep in reps):
            continue
        cells = []
        for rep in reps:
            cells += [""] if cells else []
            if kind not in rep:
                cells += ["--"] * 5
                continue
            o = rep[kind]["by_alpha"][alpha]
            cells += [pct(o["escalation_rate"]), rounded(o["small_tokens_before_escalation"], 0), pct(o["accuracy"]),
                      pct(o["unrescued_errors"]), rounded(o["compute_vs_always_large"], 2)]
        lines.append(" & ".join([name, when, *cells]) + r" \\")
    return "\n".join(lines) + "\n"


TABLES = {"main": main_table, "timing": timing_table, "auroc": auroc_table, "exact_law": law_table,
          "simulation": simulation_table}
OPTIONAL = {"baselines": baseline_table}        # needs runs that are not in the repository yet


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default="results/tables")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    for name, make in (TABLES | OPTIONAL).items():
        try:
            rows = make(args.results)
        except FileNotFoundError as e:
            if name not in OPTIONAL:
                raise
            print(f"skip {name}: {e.filename} not found")
            continue
        path = os.path.join(args.out, f"{name}.tex")
        with open(path, "w") as f:
            f.write(rows)
        print(f"--- {path}")
        print(rows)


if __name__ == "__main__":
    main()
