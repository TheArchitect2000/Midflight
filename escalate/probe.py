"""Train one probe per checkpoint that predicts whether the small model's final answer is wrong.

Regularisation and class weighting are chosen on the dev split only. The calibration and test
splits are scored but never used for fitting or model choice.

Feature groups:
  geom   trajectory geometry + effective dimension
  logit  token entropy, top-2 margin, log-probs (output-only baseline)
  both   everything
"""
import argparse
import json
import os
import warnings

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import LOGIT_NAMES

GRID = [(c, l1) for c in (0.01, 0.1, 1.0) for l1 in (0.0, 0.5)]


def load(prefix):
    f = np.load(prefix + ".features.npz", allow_pickle=False)
    with open(prefix + ".small.jsonl") as fh:
        rows = [json.loads(x) for x in fh]
    ckpts = [k[len("ckpt_"):] for k in f.files if k.startswith("ckpt_")]
    X = {c: f[f"ckpt_{c}"] for c in ckpts}
    y = np.array([0 if r["correct"] else 1 for r in rows])     # 1 = small model wrong
    return list(f["names"]), ckpts, X, y, rows


def columns(names, group):
    logit = [i for i, n in enumerate(names) if n in LOGIT_NAMES]
    geom = [i for i, n in enumerate(names) if n not in LOGIT_NAMES]
    return {"geom": geom, "logit": logit, "both": list(range(len(names)))}[group]


def make_model(c, l1):
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=c, l1_ratio=l1, solver="saga", class_weight="balanced", max_iter=5000),
    )


def auroc(y, p):
    return roc_auc_score(y, p) if 0 < y.sum() < len(y) else float("nan")


def fit_checkpoint(Xtr, ytr, Xdev, ydev):
    mtr, mdev = ~np.isnan(Xtr).any(1), ~np.isnan(Xdev).any(1)
    if len(set(ytr[mtr])) < 2:
        raise ValueError("only one class among training rows at this checkpoint")
    best = None
    for c, l1 in GRID:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = make_model(c, l1).fit(Xtr[mtr], ytr[mtr])
        a = auroc(ydev[mdev], m.predict_proba(Xdev[mdev])[:, 1])
        if best is None or a > best[0]:
            best = (a, c, l1, m)
    return best


def predict(model, X):
    out = np.full(len(X), np.nan)
    ok = ~np.isnan(X).any(1)
    if ok.any():
        out[ok] = model.predict_proba(X[ok])[:, 1]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("dataset")
    ap.add_argument("--group", default="both", choices=["geom", "logit", "both"])
    args = ap.parse_args()

    pre = lambda s: os.path.join(args.run_dir, f"{args.dataset}_{s}")
    names, ckpts, Xtr, ytr, _ = load(pre("train"))
    _, _, Xdev, ydev, _ = load(pre("dev"))
    cols = columns(names, args.group)

    models, report = {}, {}
    for c in ckpts:
        try:
            a, C, l1, m = fit_checkpoint(Xtr[c][:, cols], ytr, Xdev[c][:, cols], ydev)
        except ValueError as e:
            print(f"skip ckpt {c}: {e}")
            continue
        models[c] = m
        report[c] = {"dev_auroc": round(a, 4), "C": C, "l1_ratio": l1,
                     "n_train": int((~np.isnan(Xtr[c]).any(1)).sum())}
        print(f"{args.group:5s} ckpt {c:>4s}  dev AUROC {a:.3f}  C={C} l1={l1}")

    for split in ("dev", "cal", "test"):
        _, _, X, y, rows = load(pre(split))
        kept = [c for c in ckpts if c in models]
        P = np.stack([predict(models[c], X[c][:, cols]) for c in kept], 1)
        np.savez(pre(f"{split}.probs_{args.group}"), probs=P, ckpts=np.array(kept),
                 ids=np.array([r["id"] for r in rows]))
    with open(pre(f"probe_{args.group}.json"), "w") as f:
        json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
