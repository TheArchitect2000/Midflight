# TrajEscalate probe: results on MATH and MMLU-Pro (December 30, 2026)

Small model Qwen2.5-7B-Instruct (fp16, greedy, 1,024 new tokens at most). Large model
Qwen2.5-32B-Instruct-AWQ (served by vLLM, greedy). The probe reads the small model's residual
stream at block 20 of 28 (75% depth), projects it on a 15-dimension PCA basis, and decides at
32, 64, 128 and 256 generated tokens and at the end. Thresholds come from conformal risk control
on 2,498 calibration questions (MATH) and 3,000 (MMLU-Pro). The MATH numbers are on the 500
MATH-500 test questions; the MMLU-Pro numbers are in their own section below.

"Unrescued errors" are questions the small model got wrong and the probe did not send on. The
calibration targets this at alpha in expectation.

## MATH

### Baselines

| | Accuracy | Compute vs always-large |
|---|---|---|
| Always small | 68.6% | 0.25 |
| Always large | 71.4% | 1.00 |

Compute is a proxy: generated tokens times model size (7.6B, 32.8B parameters). The small
model's prompt tokens and the large model's prompt tokens are not counted.

### Probe, alpha = 0.05

| Features | Escalated | Escalated before the end | Small tokens before escalating | Accuracy | Unrescued errors | Compute vs always-large |
|---|---|---|---|---|---|---|
| Geometry (`math_geom`) | 40.8% | 37.4% | 115 | 72.2% | 5.8% | 0.68 |
| Logit statistics (`math_logit`) | 49.8% | 32.2% | 407 | 71.4% | 5.8% | 0.79 |
| Both (`math_both`) | 41.6% | 38.0% | 121 | 72.4% | 6.2% | 0.69 |

Paired bootstrap over test questions (5,000 draws), logit minus geometry: escalation rate
+9.0 points (95% CI 5.0 to 12.8), compute +10.3 points of always-large (95% CI 6.6 to 14.0).

Other alphas for the geometry probe: alpha 0.01 escalates 82.0% (compute 0.94, unrescued 1.6%);
alpha 0.10 escalates 25.2% (compute 0.55, unrescued 11.2%). Full numbers in each folder's
`results.json`.

Probe quality on dev (AUROC for "small model will be wrong"): geometry 0.80 at 32 tokens and
0.89 at the end; logit statistics 0.57 at 32 tokens and 0.87 at the end. A probe on MATH level
and subject alone reaches 0.71, so the early geometry signal is more than question difficulty
(it is also not available in deployment).

## MMLU-Pro (3,032 test questions)

The small model is wrong on 45.5% of these questions (accuracy 54.5%; always-large 66.2%), and
the large model is right where the small model is wrong on 17.7%. Holding unrescued errors at 5%
therefore sends most requests to the large model, whatever the features.

| Features (alpha 0.05) | Escalated | Escalated before the end | Small tokens before escalating | Accuracy | Unrescued errors | Compute vs always-large |
|---|---|---|---|---|---|---|
| Geometry (`mmlu_pro_geom`) | 73.7% | 70.4% | 70 | 64.3% | 5.0% | 0.88 |
| Logit statistics (`mmlu_pro_logit`) | 76.1% | 71.1% | 99 | 64.2% | 5.5% | 0.89 |
| Both (`mmlu_pro_both`) | 74.5% | 71.0% | 72 | 64.5% | 4.7% | 0.89 |
| Always small | 0% | | | 54.5% | 45.5% | 0.26 |
| Always large | 100% | | | 66.2% | 0% | 1.00 |

Paired bootstrap (5,000 draws), logit minus geometry: escalation rate +2.4 points (95% CI 0.8
to 4.0), compute +1.4 points (95% CI 0.1 to 2.7). Geometry still wins, by much less than on MATH.

Geometry at alpha 0.10 escalates 59.9% (compute 0.79, unrescued 9.8%); at 0.01, 90.4% (0.98, 0.9%).

Dev AUROC: geometry 0.67 at 32 tokens and 0.76 at the end; logits 0.62 and 0.70. The probes
are trained per dataset (a MATH probe is not used on MMLU-Pro). Over 100 re-splits the mean
unrescued rate at alpha 0.05 was 5.0%, above alpha in 49% of re-splits.

What this means for the product: the router saves real compute only when the small model is
right on most requests. On MATH (small model right 69%) it uses 0.68 of always-large; on
MMLU-Pro (right 55%) it uses 0.88.

## Live generation loop

`trajescalate/runtime.py` was run inside a token-by-token greedy loop of the 7B model (Hugging Face,
fp16, 2xT4) on the first 50 test questions of each dataset, with all three probes. Scores were compared
with the offline scores wherever the live tokens matched the stored vLLM tokens up to that checkpoint.

| Dataset | Same answer | Checkpoints compared | Max abs diff (geom/logit/both) | Decision agreement at alpha 0.05 |
|---|---|---|---|---|
| MATH | 39/50 | 222 | 0.005 / 0.003 / 0.005 | 221/222, 222/222, 222/222 |
| MMLU-Pro | 40/50 | 219 | 0.015 / 0.003 / 0.014 | 219/219 for all three |

- Answers that differ from the stored ones come from small fp16 differences between Hugging Face and
  vLLM; greedy decoding then takes another path. Those checkpoints are left out of the comparison.
- Cost: 63 ms per token. Scoring all three probes takes 113-137 ms per checkpoint, about 2% of the
  run time. The hook adds 2.4% (63.6 against 62.1 ms per token without it).
- Output: `icml2027/code/runs/livecheck_v1/livecheck.json`.

## Exact law of the unrescued rate

The threshold is the j-th smallest score among the wrong calibration answers, j = floor(alpha (n + 1)).
For i.i.d. questions the risk of this threshold follows min(pi, Beta(j, n + 1 - j)), where pi is the error
rate of the small model, and the number of unrescued errors in a test set is beta-binomial. This holds for
any probe (`escalate/exact.py`, checked with 20,000 synthetic draws per setting).

| Dataset | alpha | Expected | 95% band | Geometry | Logits | Both |
|---|---|---|---|---|---|---|
| MATH | 0.01 | 0.96% | 0.2 to 2.0% | 1.6% | 1.4% | 1.2% |
| MATH | 0.05 | 4.96% | 3.0 to 7.2% | 5.8% | 5.8% | 6.2% |
| MATH | 0.10 | 9.96% | 7.2 to 13.0% | 11.2% | 10.6% | 11.0% |
| MMLU-Pro | 0.01 | 1.00% | 0.6 to 1.6% | 0.9% | 1.1% | 0.9% |
| MMLU-Pro | 0.05 | 5.00% | 4.0 to 6.1% | 5.0% | 5.5% | 4.7% |
| MMLU-Pro | 0.10 | 10.00% | 8.5 to 11.5% | 9.8% | 10.0% | 9.8% |

All 18 rates are inside the band. On MATH all nine are above the expected value. They share the same 500
questions, and MATH-500 comes from the test set of MATH while the calibration questions come from its training set.

A rule with risk r escalates at least pi - r of the requests, whatever it reads (the same bound is known for
abstention, Kotte 2026, arXiv:2606.29054). At a risk of 5% this is 26.4% on MATH and 40.5% on MMLU-Pro. A score
without information escalates 1 - r/pi, i.e. 84.1% and 89.0%.

## What the early probes read

Share of the absolute weight on the first generated state (15 of 81 features), `results/weight_shares.json`:
46%, 44%, 43%, 39% on MATH and 57%, 45%, 51%, 39% on MMLU-Pro at 32, 64, 128 and 256 tokens; 16% and 20% at
the end. The AUROC does not change between 32 and 256 tokens. This suggests that much of the early signal is
already there when the question has been read. A probe on the last prompt token has to confirm it.

## Caveats

- The gap between the two models is small: the large model is right and the small model wrong
  on only 7.4% of test questions. Accuracy above always-large comes from escalating questions
  the small model gets wrong and keeping some the large model gets wrong.
- 10.6% of the small model's answers hit the 1,024-token limit and count as wrong.
- One model pair (Qwen2.5 7B and 32B). Probes are fit per dataset; cross-dataset transfer is not tested.
- The risk guarantee is marginal and holds under exchangeability. Over 100 re-splits of
  calibration and test, the mean unrescued rate on MATH was 4.7% at alpha 0.05 and was above alpha in
  25% of re-splits. The exact law above gives 4.96% and 43% for these sample sizes, so 25% is lower than
  expected. All rows use the same 100 re-splits, so this can be chance. Repeat the check with
  `python -m escalate.evaluate runs/math math --reps 1000` before quoting it.
  On MMLU-Pro the two agree (49% and 49%).
- Probes are pickled with scikit-learn 1.10.0. Load them with that version; 1.6.1 fails with
  `'LogisticRegression' object has no attribute 'multi_class'`.

## Files

- `math_geom/probe.joblib`: PCA basis, block index, feature columns, one logistic-regression probe with an
  elastic-net penalty (tuned on dev) per checkpoint, and thresholds for alpha 0.01, 0.05 and 0.10. Load with `joblib.load`.
- `math_logit/`, `math_both/`: the same for the other feature sets.
- `mmlu_pro_geom/`, `mmlu_pro_logit/`, `mmlu_pro_both/`: the same, fit on MMLU-Pro.
- `trajescalate/runtime.py`: hooks the block, records states, scores at each checkpoint.
- `trajescalate/features.py`, `trajescalate/crc.py`: the feature and calibration code used in
  the experiments.
- Training and evaluation code: `icml2027/code` (repository TheArchitect2000/TrajEscalate).
