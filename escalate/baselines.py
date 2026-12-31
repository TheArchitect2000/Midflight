"""Baselines and ablations, all calibrated in the same way as the main method.

Each row is a score for "the small model's answer will be wrong". It becomes an escalation rule through
the same conformal risk control step, so rows differ only in the signal and in when it is read.

  geom, logit, both  the feature sets of the paper, read at every checkpoint
  entropy, seqlik    one output statistic (mean entropy, mean log-prob), read at every checkpoint
  last               the last state alone, i.e. a standard single-state probe
  first              the first generated state alone
  nofirst            geometry without the first generated state
  text               TF-IDF of the question, decided before any token is generated
  prompt             state of the last prompt token, decided before generation (prompt_states.py)
  prompt15           the same state on the 15-dimension PCA basis of the trajectory features
  prompt+geom        the prompt probe as checkpoint 0, then the geometry probes
  verbal             1 - P(yes) when the small model is asked whether its answer is right (verbal.py)

Add @end to a feature set to read it only when the answer is complete (e.g. geom@end). Rows whose input
file is missing are skipped with a message.

Usage: python -m escalate.baselines runs/math math --splits splits
"""
import argparse
import json
import os
import warnings

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import crc
from .config import RunConfig
from .export import large_ok, measure
from .probe import auroc, columns, fit_checkpoint, load, predict

ROWS = ["geom", "logit", "both", "geom@end", "logit@end", "entropy", "seqlik", "last", "first", "nofirst",
        "text", "prompt15", "prompt", "prompt+geom", "verbal"]
START = "0"        # name of a decision taken before the first generated token


def feature_columns(names, kind):
    """Column indices for a feature set; the three sets of the paper plus the ablations."""
    if kind in ("geom", "logit", "both"):
        return columns(names, kind)
    geom = columns(names, "geom")
    pick = {
        "entropy": [i for i, n in enumerate(names) if n == "ent_mean"],
        "seqlik": [i for i, n in enumerate(names) if n == "logp_mean"],
        "last": [i for i in geom if names[i].startswith("last_")],
        "first": [i for i in geom if names[i].startswith("first_")],
        "nofirst": [i for i in geom if not names[i].startswith("first_")],
    }
    return pick[kind]


class Run:
    """Stored features, answers and large-model answers of one dataset."""

    def __init__(self, run_dir, ds, splits_dir="splits"):
        self.dir, self.ds, self.splits_dir = run_dir, ds, splits_dir
        self.X, self.wrong, self.rows = {}, {}, {}
        for s in ("train", "dev", "cal", "test"):
            self.names, self.ckpts, self.X[s], y, self.rows[s] = load(self.path(s))
            self.wrong[s] = y.astype(bool)

    def path(self, split):
        return os.path.join(self.dir, f"{self.ds}_{split}")

    def questions(self, split):
        with open(os.path.join(self.splits_dir, self.ds, f"{split}.jsonl")) as f:
            q = {e["id"]: e for e in map(json.loads, f)}
        return [" ".join([q[r["id"]]["question"], *q[r["id"]].get("options", [])]) for r in self.rows[split]]

    def prompt_states(self, split):
        f = np.load(self.path(split) + ".prompt.npz")
        at = {i: k for k, i in enumerate(f["ids"])}
        return f["states"][[at[r["id"]] for r in self.rows[split]]].astype(np.float32)

    def verbal(self, split):
        with open(self.path(split) + ".verbal.jsonl") as f:
            p = {r["id"]: r["p_yes"] for r in map(json.loads, f)}
        return 1 - np.array([p[r["id"]] for r in self.rows[split]])


def checkpoint_probes(run, kind):
    """One probe per checkpoint, tuned on dev exactly as in probe.py."""
    kind, _, only_end = kind.partition("@")
    cols = feature_columns(run.names, kind)
    ckpts = ["end"] if only_end else run.ckpts
    P = {s: [] for s in ("cal", "test")}
    kept, au = [], {}
    for c in ckpts:
        try:
            a, _, _, model = fit_checkpoint(run.X["train"][c][:, cols], run.wrong["train"],
                                            run.X["dev"][c][:, cols], run.wrong["dev"])
        except ValueError as e:
            print(f"skip {kind} at {c}: {e}")
            continue
        kept.append(c)
        au[c] = float(a)
        for s in P:
            P[s].append(predict(model, run.X[s][c][:, cols]))
    return {s: np.stack(P[s], 1) for s in P}, kept, au


def _best(make, grid, Xtr, ytr, Xdev, ydev):
    best = None
    for c in grid:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = make(c).fit(Xtr, ytr)
        a = auroc(ydev, m.predict_proba(Xdev)[:, 1])
        if best is None or a > best[0]:
            best = (a, m)
    return best


def before_generation(run, inputs, make, grid):
    """A single decision at checkpoint 0. inputs(split) returns the design matrix or the texts."""
    a, m = _best(make, grid, inputs("train"), run.wrong["train"], inputs("dev"), run.wrong["dev"])
    return {s: m.predict_proba(inputs(s))[:, 1:] for s in ("cal", "test")}, [START], {START: float(a)}


def _dense(c):
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, class_weight="balanced", max_iter=3000))


def _text(c):
    return make_pipeline(TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
                         LogisticRegression(C=c, class_weight="balanced", max_iter=3000))


def scores(run, kind):
    """Predicted error at each decision point: ({cal, test: (n, K)}, checkpoint names, dev AUROC)."""
    if kind == "text":
        return before_generation(run, run.questions, _text, (0.1, 1.0, 10.0))
    if kind == "prompt":
        return before_generation(run, run.prompt_states, _dense, (1e-5, 1e-4, 1e-3, 1e-2))
    if kind == "prompt15":
        pca = np.load(os.path.join(run.dir, "pca.npz"))
        return before_generation(run, lambda s: (run.prompt_states(s) - pca["mean"]) @ pca["components"].T,
                                 _dense, (0.01, 0.1, 1.0))
    if kind == "prompt+geom":
        P0, c0, a0 = scores(run, "prompt")
        P1, c1, a1 = scores(run, "geom")
        return {s: np.hstack([P0[s], P1[s]]) for s in P0}, c0 + c1, a0 | a1
    if kind == "verbal":
        return ({s: run.verbal(s)[:, None] for s in ("cal", "test")}, ["end"],
                {"end": float(auroc(run.wrong["dev"], run.verbal("dev")))})
    return checkpoint_probes(run, kind)


def rule(P, ckpts, run, alpha):
    """Threshold from the calibration split, then the escalation checkpoint of each test request."""
    tau = float(crc.choose_tau(crc.request_score(P["cal"]), run.wrong["cal"], alpha))
    return tau, crc.first_escalation(P["test"], tau)


def compute_used(run, first, ckpts, lout, small_b, large_b):
    n_gen = np.array([r["n_gen"] for r in run.rows["test"]])
    stop = np.array([g if k < 0 or ckpts[k] == "end" else int(ckpts[k]) for g, k in zip(n_gen, first)])
    return small_b * stop + large_b * (first >= 0) * lout


def paired_bootstrap(a, b, denom, draws=5000, seed=0):
    """Mean and 95% interval of sum(a - b) / sum(denom), resampling test requests."""
    rng = np.random.default_rng(seed)
    d, n = np.asarray(a, float) - np.asarray(b, float), len(denom)
    boot = np.empty(draws)
    for i in range(draws):
        k = rng.integers(0, n, n)
        boot[i] = d[k].sum() / denom[k].sum()
    return [float(d.sum() / denom.sum()), *(float(x) for x in np.quantile(boot, (0.025, 0.975)))]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("dataset")
    ap.add_argument("--splits", default="splits")
    ap.add_argument("--rows", default=",".join(ROWS))
    ap.add_argument("--small-b", type=float, default=7.6)
    ap.add_argument("--large-b", type=float, default=32.8)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = RunConfig()

    run = Run(args.run_dir, args.dataset, args.splits)
    lok, lout = large_ok(args.run_dir, args.dataset, "test", run.rows["test"])
    wrong, pi = run.wrong["test"], run.wrong["test"].mean()
    ones = np.ones(len(wrong))
    report, ref = {}, {}
    wanted = args.rows.split(",")
    if "geom" in wanted:                     # the reference of the paired comparisons goes first
        wanted = ["geom"] + [w for w in wanted if w != "geom"]
    for kind in wanted:
        try:
            P, ckpts, au = scores(run, kind)
        except FileNotFoundError as e:
            print(f"skip {kind}: {os.path.basename(e.filename)} not found")
            continue
        report[kind] = {"dev_auroc": au, "by_alpha": {}}
        for alpha in cfg.alphas:
            tau, first = rule(P, ckpts, run, alpha)
            r = measure(P["test"], wrong, run.rows["test"], lok, lout, ckpts, tau, args.small_b, args.large_b)
            r["caught"] = 1 - r["unrescued_errors"] / pi
            r["false_escalation"] = (r["escalation_rate"] - pi + r["unrescued_errors"]) / (1 - pi)
            r["threshold"] = tau
            used = compute_used(run, first, ckpts, lout, args.small_b, args.large_b)
            if kind == "geom":
                ref[alpha] = (first >= 0, used)
            elif alpha in ref:
                r["escalation_minus_geom"] = paired_bootstrap(first >= 0, ref[alpha][0], ones)
                r["compute_minus_geom"] = paired_bootstrap(used, ref[alpha][1], args.large_b * lout)
            report[kind]["by_alpha"][str(alpha)] = r
        r = report[kind]["by_alpha"]["0.05"]
        print(f"{kind:12s} esc {r['escalation_rate']:.3f}  tokens {r['small_tokens_before_escalation']:6.1f}  "
              f"acc {r['accuracy']:.3f}  unrescued {r['unrescued_errors']:.3f}  compute {r['compute_vs_always_large']:.3f}  "
              f"dev AUROC {', '.join(f'{c}:{a:.3f}' for c, a in au.items())}", flush=True)
    out = args.out or os.path.join(args.run_dir, f"{args.dataset}_baselines.json")
    with open(out, "w") as f:
        json.dump(report, f, indent=1)
    print("wrote", out)


if __name__ == "__main__":
    main()
