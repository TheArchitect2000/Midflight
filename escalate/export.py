"""Package a trained probe for use outside the experiments.

Refits the per-checkpoint probes with the settings probe.py chose on dev, calibrates the
threshold on the cal split for each alpha, measures the test split, and writes:

  <out>/probe.joblib   PCA basis, feature names, block index, checkpoints, models, thresholds
  <out>/RESULTS.md     what the probe does on the test split, with the honest caveats

Usage: python -m escalate.export runs/math_v1 math --group geom --out ../product/math_geom
"""
import argparse
import json
import os
import warnings

import joblib
import numpy as np

from . import crc
from .config import RunConfig
from .probe import columns, load, make_model, predict


def fit(run_dir, ds, group):
    pre = lambda s: os.path.join(run_dir, f"{ds}_{s}")
    with open(pre(f"probe_{group}.json")) as f:
        chosen = json.load(f)
    names, ckpts, Xtr, ytr, _ = load(pre("train"))
    cols = columns(names, group)
    models = {}
    for c in ckpts:
        if c not in chosen:
            continue
        ok = ~np.isnan(Xtr[c]).any(1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            models[c] = make_model(chosen[c]["C"], chosen[c]["l1_ratio"]).fit(Xtr[c][ok][:, cols], ytr[ok])
    return names, cols, models, chosen


def split_probs(run_dir, ds, split, cols, models):
    _, _, X, y, rows = load(os.path.join(run_dir, f"{ds}_{split}"))
    P = np.stack([predict(models[c], X[c][:, cols]) for c in models], 1)
    return P, y.astype(bool), rows


def large_ok(run_dir, ds, split, rows):
    with open(os.path.join(run_dir, f"{ds}_{split}.large.jsonl")) as f:
        lg = {json.loads(x)["id"]: json.loads(x) for x in f}
    return np.array([lg[r["id"]]["correct"] for r in rows]), np.array([lg[r["id"]]["n_out"] for r in rows])


def measure(P, wrong, rows, lok, lout, ckpts, tau, small_b, large_b):
    """Test-split numbers for one threshold. Token counts are of generated tokens only."""
    first = crc.first_escalation(P, tau)
    esc = first >= 0
    n_gen = np.array([r["n_gen"] for r in rows])
    stop = np.where(esc, [n_gen[i] if ckpts[k] == "end" else int(ckpts[k])
                          for i, k in enumerate(first)], n_gen)
    final_ok = np.where(esc, lok, ~wrong)
    # compute proxy: generated tokens times model size in billions of parameters
    used = small_b * stop + large_b * esc * lout
    all_large = large_b * lout
    early = esc & np.array([ckpts[k] != "end" for k in first])
    return {
        "escalation_rate": float(esc.mean()),
        "escalated_before_end": float(early.mean()),
        "accuracy": float(final_ok.mean()),
        "unrescued_errors": float(np.mean(wrong & ~esc)),
        "small_tokens_before_escalation": float(stop[esc].mean()) if esc.any() else 0.0,
        "compute_vs_always_large": float(used.sum() / all_large.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("dataset")
    ap.add_argument("--group", default="geom", choices=["geom", "logit", "both"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--small-b", type=float, default=7.6, help="small model size, billions of parameters")
    ap.add_argument("--large-b", type=float, default=32.8)
    args = ap.parse_args()
    cfg = RunConfig()
    os.makedirs(args.out, exist_ok=True)

    names, cols, models, chosen = fit(args.run_dir, args.dataset, args.group)
    ckpts = list(models)
    Pc, wc, _ = split_probs(args.run_dir, args.dataset, "cal", cols, models)
    Pt, wt, rows = split_probs(args.run_dir, args.dataset, "test", cols, models)
    lok, lout = large_ok(args.run_dir, args.dataset, "test", rows)
    taus = {a: float(crc.choose_tau(crc.request_score(Pc), wc, a)) for a in cfg.alphas}
    res = {a: measure(Pt, wt, rows, lok, lout, ckpts, taus[a], args.small_b, args.large_b) for a in cfg.alphas}
    n_gen = np.array([r["n_gen"] for r in rows])
    base = {"always_small_accuracy": float((~wt).mean()), "always_large_accuracy": float(lok.mean()),
            "small_wrong_large_right": float(np.mean(wt & lok)),
            "small_truncated": float(np.mean([r["truncated"] for r in rows])),
            "always_small_compute_vs_always_large": float((args.small_b * n_gen).sum() / (args.large_b * lout).sum())}

    pca = np.load(os.path.join(args.run_dir, "pca.npz"))
    joblib.dump({"small_model": cfg.small_model, "layer_frac": cfg.layer_frac,
                 "pca_mean": pca["mean"], "pca_components": pca["components"],
                 "feature_names": names, "columns": cols, "group": args.group,
                 "checkpoints": ckpts, "models": models, "thresholds": taus,
                 "dataset": args.dataset}, os.path.join(args.out, "probe.joblib"))
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump({"baselines": base, "by_alpha": {str(a): r for a, r in res.items()},
                   "thresholds": {str(a): t for a, t in taus.items()},
                   "dev_auroc": {c: chosen[c]["dev_auroc"] for c in ckpts}}, f, indent=1)
    print(json.dumps({"baselines": base, "by_alpha": {str(a): r for a, r in res.items()}}, indent=1))


if __name__ == "__main__":
    main()
