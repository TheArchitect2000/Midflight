"""Calibrate the escalation threshold with CRC and report test results.

Needs, for one dataset:
  <ds>_{cal,test}.small.jsonl         small-model answers (from trace.py)
  <ds>_{cal,test}.probs_<group>.npz   probe outputs (from probe.py)
  <ds>_{cal,test}.large.jsonl         large-model answers (from large.py); without it the large
                                      model is assumed always right and its token counts are 0
"""
import argparse
import json
import os

import numpy as np

from . import crc
from .config import RunConfig


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(x) for x in f]


def load_split(run_dir, ds, split, group):
    small = read_jsonl(os.path.join(run_dir, f"{ds}_{split}.small.jsonl"))
    p = np.load(os.path.join(run_dir, f"{ds}_{split}.probs_{group}.npz"))
    assert list(p["ids"]) == [r["id"] for r in small]
    large_path = os.path.join(run_dir, f"{ds}_{split}.large.jsonl")
    large = {r["id"]: r for r in read_jsonl(large_path)} if os.path.exists(large_path) else {}
    lg = [large.get(r["id"], {"correct": True, "n_prompt": 0, "n_out": 0}) for r in small]
    return {
        "probs": p["probs"],
        "ckpts": [c for c in p["ckpts"]],
        "small_ok": np.array([r["correct"] for r in small]),
        "large_ok": np.array([r["correct"] for r in lg]),
        "n_prompt": np.array([r["n_prompt"] for r in small]),
        "n_gen": np.array([r["n_gen"] for r in small]),
        "large_in": np.array([r["n_prompt"] for r in lg]),
        "large_out": np.array([r["n_out"] for r in lg]),
    }


def cost(d, first, cfg):
    """Per-request cost given the index of the escalation checkpoint (-1 = never escalated)."""
    stop = d["n_gen"].astype(float).copy()
    esc = first >= 0
    for k, c in enumerate(d["ckpts"]):
        at = first == k
        stop[at] = d["n_gen"][at] if c == "end" else min(int(c), 10**9)
    small = (cfg.small_price_in * d["n_prompt"] + cfg.small_price_out * stop) / 1e6
    large = (cfg.large_price_in * d["large_in"] + cfg.large_price_out * d["large_out"]) / 1e6
    return small + esc * large


def summarize(d, first, cfg):
    esc = first >= 0
    final_ok = np.where(esc, d["large_ok"], d["small_ok"])
    c = cost(d, first, cfg)
    always_large = cost(d, np.full(len(first), len(d["ckpts"]) - 1), cfg)
    always_large -= (cfg.small_price_in * d["n_prompt"] + cfg.small_price_out * d["n_gen"]) / 1e6
    gap = d["large_ok"].mean() - d["small_ok"].mean()
    return {
        "unrescued": float(np.mean(~d["small_ok"] & ~esc)),
        "escalation_rate": float(esc.mean()),
        "accuracy": float(final_ok.mean()),
        "gap_recovered": float((final_ok.mean() - d["small_ok"].mean()) / gap) if gap > 0 else float("nan"),
        "cost_vs_always_large": float(c.sum() / always_large.sum()) if always_large.sum() > 0 else float("nan"),
        "mean_escalation_tokens": float(np.mean([int(d["ckpts"][k]) if d["ckpts"][k] != "end" else 0
                                                 for k in first[esc]])) if esc.any() else 0.0,
    }


def calibrate_and_test(cal, test, alpha, cols=None, cfg=None):
    pc = cal["probs"] if cols is None else cal["probs"][:, cols]
    pt = test["probs"] if cols is None else test["probs"][:, cols]
    tau = crc.choose_tau(crc.request_score(pc), ~cal["small_ok"], alpha)
    sub = dict(test, probs=pt, ckpts=[test["ckpts"][i] for i in (cols or range(pt.shape[1]))])
    first = crc.first_escalation(pt, tau)
    out = summarize(sub, first, cfg)
    out["tau"] = float(tau)
    return out


def resplit_check(cal, test, alpha, n_rep, seed, cfg):
    """Pool calibration and test, redraw them many times, and count how often risk > alpha."""
    keys = ["probs", "small_ok", "large_ok", "n_prompt", "n_gen", "large_in", "large_out"]
    pool = {k: np.concatenate([cal[k], test[k]]) for k in keys}
    n_cal, n = len(cal["small_ok"]), len(cal["small_ok"]) + len(test["small_ok"])
    rng = np.random.default_rng(seed)
    risks = []
    for _ in range(n_rep):
        idx = rng.permutation(n)
        a = {k: v[idx[:n_cal]] for k, v in pool.items()} | {"ckpts": cal["ckpts"]}
        b = {k: v[idx[n_cal:]] for k, v in pool.items()} | {"ckpts": cal["ckpts"]}
        risks.append(calibrate_and_test(a, b, alpha, cfg=cfg)["unrescued"])
    risks = np.array(risks)
    return {"mean_risk": float(risks.mean()), "frac_above_alpha": float((risks > alpha).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("dataset")
    ap.add_argument("--groups", default="both,geom,logit")
    ap.add_argument("--reps", type=int, default=100)
    args = ap.parse_args()
    cfg = RunConfig()

    results = {}
    for group in args.groups.split(","):
        cal = load_split(args.run_dir, args.dataset, "cal", group)
        test = load_split(args.run_dir, args.dataset, "test", group)
        end = [len(cal["ckpts"]) - 1]
        for alpha in cfg.alphas:
            results[f"{group}/seq/{alpha}"] = calibrate_and_test(cal, test, alpha, cfg=cfg) | \
                resplit_check(cal, test, alpha, args.reps, cfg.seed, cfg)
            results[f"{group}/end_only/{alpha}"] = calibrate_and_test(cal, test, alpha, cols=end, cfg=cfg)

    base = load_split(args.run_dir, args.dataset, "test", args.groups.split(",")[0])
    results["always_small"] = summarize(base, np.full(len(base["n_gen"]), -1), cfg)
    results["always_large"] = summarize(base, np.zeros(len(base["n_gen"]), dtype=int), cfg)

    for k, v in results.items():
        print(f"{k:22s} " + "  ".join(f"{a}={b:.3f}" for a, b in v.items() if isinstance(b, float)))
    with open(os.path.join(args.run_dir, f"{args.dataset}_results.json"), "w") as f:
        json.dump(results, f, indent=1)


if __name__ == "__main__":
    main()
