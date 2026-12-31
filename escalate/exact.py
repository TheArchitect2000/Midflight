"""What the calibrated threshold guarantees, in closed form.

Notation: a request is "wrong" when the small model's complete answer is wrong, m is its score
(largest predicted error over the checkpoints it reached), n is the number of calibration requests
and pi is the small model's error rate.

1. The threshold crc.choose_tau returns is the j-th smallest score among the wrong calibration
   requests, j = floor(alpha * (n + 1)). For i.i.d. requests with continuous scores the risk of that
   threshold, P(wrong and m < tau), is distributed as min(pi, B) with B ~ Beta(j, n + 1 - j), and the
   number of unrescued errors among n_test new requests is beta-binomial. No assumption on the probe.
2. A rule with risk r escalates at least pi - r of the requests, whatever signal it uses (the bound is known
   for abstention: Kotte 2026, arXiv:2606.29054). A score that is independent of the outcome escalates 1 - r / pi.
3. If only the error rate moves (pi -> pi') and the scores of wrong answers keep their distribution,
   the risk is multiplied by pi' / pi.

Usage:
  python -m escalate.exact                  # reported test rates against the exact law
  python -m escalate.exact --simulate 20000 # and a check of choose_tau on synthetic scores
"""
import argparse
import json
import os

import numpy as np
from scipy import stats

from . import crc

GROUPS = ("geom", "logit", "both")
ALPHAS = ("0.01", "0.05", "0.1")
SIZES = {"math": (2498, 500), "mmlu_pro": (3000, 3032)}     # calibration and test questions


def order_index(n, alpha):
    """j: the threshold is the j-th smallest score among the wrong calibration requests."""
    return int(np.floor(alpha * (n + 1) + 1e-9))


def risk_law(n, alpha):
    """Law of P(wrong, m < tau) over calibration draws (truncated at the error rate, which is far away)."""
    j = order_index(n, alpha)
    if j < 1:
        raise ValueError("calibration set too small for this alpha: every request is escalated")
    return stats.beta(j, n + 1 - j)


def test_count_law(n, n_test, alpha):
    """Law of the number of unrescued errors among n_test new requests."""
    j = order_index(n, alpha)
    if j < 1:
        raise ValueError("calibration set too small for this alpha: every request is escalated")
    return stats.betabinom(n_test, j, n + 1 - j)


def escalation_floor(error_rate, risk):
    """No rule with this risk escalates less, even one that knows which answers are wrong."""
    return max(0.0, error_rate - risk)


def uninformed_rate(error_rate, risk):
    """Escalation rate of a score that says nothing about the outcome, at the same risk."""
    return max(0.0, 1 - risk / error_rate)


def detection(error_rate, escalation_rate, risk):
    """Share of wrong answers that were escalated, and share of right answers that were."""
    caught = 1 - risk / error_rate
    false_escalation = (escalation_rate - (error_rate - risk)) / (1 - error_rate)
    return caught, false_escalation


def shifted_risk(risk, error_rate, new_error_rate):
    return risk * new_error_rate / error_rate


def reported(results_dir):
    """One row per dataset, feature set and alpha: the reported test rate next to its exact law."""
    rows = []
    for ds, (n, n_test) in SIZES.items():
        with open(os.path.join(results_dir, ds, f"{ds}_results.json")) as f:
            res = json.load(f)
        pi = 1 - res["always_small"]["accuracy"]
        for a in ALPHAS:
            alpha = float(a)
            law = test_count_law(n, n_test, alpha)
            lo, hi = law.ppf(0.025) / n_test, law.ppf(0.975) / n_test
            for g in GROUPS:
                o = res[f"{g}/seq/{a}"]
                caught, false_esc = detection(pi, o["escalation_rate"], o["unrescued"])
                rows.append({
                    "dataset": ds, "features": g, "alpha": alpha, "error_rate": pi,
                    "test_rate": o["unrescued"], "expected_rate": order_index(n, alpha) / (n + 1),
                    "band_low": lo, "band_high": hi, "inside_band": bool(lo <= o["unrescued"] <= hi),
                    "escalation_rate": o["escalation_rate"],
                    "floor": escalation_floor(pi, o["unrescued"]),
                    "uninformed": uninformed_rate(pi, o["unrescued"]),
                    "caught": caught, "false_escalation": false_esc,
                    "resplit_mean": o["mean_risk"], "resplit_above_alpha": o["frac_above_alpha"],
                    "exact_above_alpha": float(law.sf(np.floor(alpha * n_test + 1e-9))),
                })
    return rows


def simulate(n, n_test, alpha, error_rate, reps, seed=0, shift=1.6):
    """Runs choose_tau on synthetic scores and compares the test rate with the exact law."""
    rng = np.random.default_rng(seed)
    rates = np.empty(reps)
    for r in range(reps):
        wrong = rng.random(n + n_test) < error_rate
        score = rng.normal(shift * wrong, 1.0)
        tau = crc.choose_tau(score[:n], wrong[:n], alpha)
        rates[r] = crc.unrescued_rate(score[n:], wrong[n:], tau)
    law = test_count_law(n, n_test, alpha)
    q = (0.025, 0.25, 0.5, 0.75, 0.975)
    return {
        "n": n, "n_test": n_test, "alpha": alpha, "error_rate": error_rate, "reps": reps,
        "mean_simulated": float(rates.mean()), "mean_exact": float(law.mean() / n_test),
        "above_alpha_simulated": float((rates > alpha + 1e-12).mean()),
        "above_alpha_exact": float(law.sf(np.floor(alpha * n_test + 1e-9))),
        "quantiles": list(q),
        "quantiles_simulated": [float(x) for x in np.quantile(rates, q)],
        "quantiles_exact": [float(x / n_test) for x in law.ppf(q)],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--simulate", type=int, default=0, help="number of synthetic calibration draws per setting")
    args = ap.parse_args()

    rows = reported(args.results)
    print("dataset   features alpha  test   exact  95% band          caught  right answers escalated")
    for r in rows:
        print(f"{r['dataset']:9s} {r['features']:7s} {r['alpha']:.2f}  {r['test_rate']:.4f} {r['expected_rate']:.4f}"
              f"  [{r['band_low']:.4f}, {r['band_high']:.4f}] {'ok ' if r['inside_band'] else 'OUT'}"
              f"  {r['caught']:.3f}   {r['false_escalation']:.3f}")
    print(f"{sum(r['inside_band'] for r in rows)} of {len(rows)} reported rates are inside the 95% band")
    with open(os.path.join(args.results, "exact_law.json"), "w") as f:
        json.dump(rows, f, indent=1)

    if args.simulate:
        sims = []
        for (n, n_test), pi in ((SIZES["math"], 0.314), (SIZES["mmlu_pro"], 0.455)):
            for a in ALPHAS:
                s = simulate(n, n_test, float(a), pi, args.simulate)
                sims.append(s)
                print(f"n={n} n_test={n_test} alpha={a:4s} mean {s['mean_simulated']:.4f} (exact {s['mean_exact']:.4f})"
                      f"  above alpha {s['above_alpha_simulated']:.3f} (exact {s['above_alpha_exact']:.3f})")
        with open(os.path.join(args.results, "exact_law_simulation.json"), "w") as f:
            json.dump(sims, f, indent=1)


if __name__ == "__main__":
    main()
