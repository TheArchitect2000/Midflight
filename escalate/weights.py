"""Which features the trained probes lean on.

The probes are logistic regressions on standardised features, so the absolute weights of a feature
block, divided by the total, say how much of the score the block can move. Correlated features share
weight, so this describes the fitted probe; it is not a causal attribution. The ablations "first" and
"nofirst" in baselines.py test the same question on data.

Usage: python -m escalate.weights        # live/*/probe.joblib -> results/weight_shares.json
"""
import argparse
import json
import os

import joblib
import numpy as np

from .features import EFFDIM_NAMES, LOGIT_NAMES

BLOCKS = ("first", "mean_pos", "last", "disp", "mean_vel", "speed", "effdim", "logit")


def block_of(name):
    for b in ("mean_pos", "disp", "first", "last", "mean_vel"):
        if name.startswith(b + "_"):
            return b
    if name in EFFDIM_NAMES:
        return "effdim"
    return "logit" if name in LOGIT_NAMES else "speed"


def shares(bundle):
    """{checkpoint: {block: share of the summed absolute weight}} for one exported probe."""
    blocks = np.array([block_of(bundle["feature_names"][i]) for i in bundle["columns"]])
    out = {}
    for c in bundle["checkpoints"]:
        w = np.abs(bundle["models"][c][-1].coef_[0])
        out[c] = {b: float(w[blocks == b].sum() / w.sum()) for b in BLOCKS if (blocks == b).any()}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--live", default="live")
    ap.add_argument("--out", default="results/weight_shares.json")
    args = ap.parse_args()
    out = {}
    for ds in ("math", "mmlu_pro"):
        for g in ("geom", "both"):
            bundle = joblib.load(os.path.join(args.live, f"{ds}_{g}", "probe.joblib"))
            out[f"{ds}_{g}"] = shares(bundle)
            print(f"{ds} {g}: first-state share " + "  ".join(f"{c}:{s['first']:.2f}" for c, s in out[f'{ds}_{g}'].items()))
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
