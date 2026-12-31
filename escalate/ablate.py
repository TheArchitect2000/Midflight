"""Ablations on the stored features. Nothing here needs a GPU.

  checkpoints  which decision points matter (32 only, early ones only, the end only, all)
  pca          number of PCA components kept, 2 to 15
  transfer     probes fit on one dataset and used on the other, with the threshold of the first
               dataset and with a threshold recalibrated on the second

Usage:
  python -m escalate.ablate runs/math math --what checkpoints,pca
  python -m escalate.ablate runs/math math --what transfer --other runs/mmlu_pro:mmlu_pro
"""
import argparse
import json
import os

import numpy as np

from . import crc
from .baselines import Run, checkpoint_probes
from .config import RunConfig
from .export import large_ok, measure
from .probe import columns, fit_checkpoint, predict

SUBSETS = {"32": ["32"], "32-64": ["32", "64"], "32-256": ["32", "64", "128", "256"],
           "32+end": ["32", "end"], "end": ["end"], "all": None}


def evaluate(P, ckpts, run, large, alpha, sizes):
    tau = float(crc.choose_tau(crc.request_score(P["cal"]), run.wrong["cal"], alpha))
    return measure(P["test"], run.wrong["test"], run.rows["test"], *large, ckpts, tau, *sizes) | {"threshold": tau}


def by_checkpoints(run, large, alphas, sizes, kind="geom"):
    P, ckpts, _ = checkpoint_probes(run, kind)
    out = {}
    for name, keep in SUBSETS.items():
        idx = [i for i, c in enumerate(ckpts) if keep is None or c in keep]
        sub = {s: P[s][:, idx] for s in P}
        out[name] = {str(a): evaluate(sub, [ckpts[i] for i in idx], run, large, a, sizes) for a in alphas}
    return out


def pca_columns(names, k):
    """Geometry features of the first k components. Speeds and effective dimension do not depend on k
    here: they were computed on all 15 components and on the full-width states."""
    def keep(n):
        head, _, i = n.rpartition("_")
        return head not in ("mean_pos", "disp", "first", "last", "mean_vel") or int(i) < k
    return [i for i in columns(names, "geom") if keep(names[i])]


def fit_columns(run, cols):
    P, kept, au = {s: [] for s in ("cal", "test")}, [], {}
    for c in run.ckpts:
        a, _, _, m = fit_checkpoint(run.X["train"][c][:, cols], run.wrong["train"],
                                    run.X["dev"][c][:, cols], run.wrong["dev"])
        kept.append(c)
        au[c] = float(a)
        for s in P:
            P[s].append(predict(m, run.X[s][c][:, cols]))
    return {s: np.stack(P[s], 1) for s in P}, kept, au


def by_pca(run, large, alphas, sizes, dims=(2, 5, 10, 15)):
    out = {}
    for k in dims:
        P, ckpts, au = fit_columns(run, pca_columns(run.names, k))
        out[str(k)] = {"dev_auroc": au} | {str(a): evaluate(P, ckpts, run, large, a, sizes) for a in alphas}
    return out


def transfer(src, dst, large_dst, alphas, sizes, kind="geom"):
    """Probes fit on src, used on dst."""
    if src.names != dst.names or src.ckpts != dst.ckpts:
        raise ValueError("the two runs do not share features and checkpoints")
    cols = columns(src.names, kind)
    P = {"src_cal": [], "cal": [], "test": []}
    for c in src.ckpts:
        _, _, _, m = fit_checkpoint(src.X["train"][c][:, cols], src.wrong["train"],
                                    src.X["dev"][c][:, cols], src.wrong["dev"])
        P["src_cal"].append(predict(m, src.X["cal"][c][:, cols]))
        for s in ("cal", "test"):
            P[s].append(predict(m, dst.X[s][c][:, cols]))
    P = {s: np.stack(p, 1) for s, p in P.items()}
    out = {}
    for a in alphas:
        tau = float(crc.choose_tau(crc.request_score(P["src_cal"]), src.wrong["cal"], a))
        kept = measure(P["test"], dst.wrong["test"], dst.rows["test"], *large_dst, src.ckpts, tau, *sizes)
        out[str(a)] = {"source_threshold": kept | {"threshold": tau},
                       "recalibrated": evaluate(P, src.ckpts, dst, large_dst, a, sizes)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("dataset")
    ap.add_argument("--what", default="checkpoints,pca")
    ap.add_argument("--other", default=None, help="run_dir:dataset to transfer to")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--small-b", type=float, default=7.6)
    ap.add_argument("--large-b", type=float, default=32.8)
    args = ap.parse_args()
    alphas, sizes = RunConfig().alphas, (args.small_b, args.large_b)

    run = Run(args.run_dir, args.dataset, args.splits)
    large = large_ok(args.run_dir, args.dataset, "test", run.rows["test"])
    out = {}
    for what in args.what.split(","):
        if what == "checkpoints":
            out[what] = by_checkpoints(run, large, alphas, sizes)
        elif what == "pca":
            out[what] = by_pca(run, large, alphas, sizes)
        elif what == "transfer":
            if not args.other:
                ap.error("--what transfer needs --other run_dir:dataset")
            other_dir, _, other_ds = args.other.rpartition(":")
            other = Run(other_dir, other_ds, args.splits)
            large_other = large_ok(other_dir, other_ds, "test", other.rows["test"])
            out[f"transfer_to_{other_ds}"] = transfer(run, other, large_other, alphas, sizes)
        else:
            ap.error(f"unknown ablation {what}")
    path = os.path.join(args.run_dir, f"{args.dataset}_ablations.json")
    if os.path.exists(path):                    # keep the ablations of earlier calls
        with open(path) as f:
            out = json.load(f) | out
    with open(path, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
