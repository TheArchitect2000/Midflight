# TrajEscalate probe: results on MATH (December 30, 2026)

Small model Qwen2.5-7B-Instruct (fp16, greedy, 1,024 new tokens at most). Large model
Qwen2.5-32B-Instruct-AWQ (served by vLLM, greedy). The probe reads the small model's residual
stream at block 20 of 28 (75% depth), projects it on a 15-dimension PCA basis, and decides at
32, 64, 128 and 256 generated tokens and at the end. Thresholds come from conformal risk control
on 2,498 calibration questions. All numbers below are on the 500 MATH-500 test questions.

"Unrescued errors" are questions the small model got wrong and the probe did not send on. The
calibration targets this at alpha in expectation.

## Baselines

| | Accuracy | Compute vs always-large |
|---|---|---|
| Always small | 68.6% | 0.25 |
| Always large | 71.4% | 1.00 |

Compute is a proxy: generated tokens times model size (7.6B, 32.8B parameters). The small
model's prompt tokens and the large model's prompt tokens are not counted.

## Probe, alpha = 0.05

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

## Caveats

- The gap between the two models is small: the large model is right and the small model wrong
  on only 7.4% of test questions. Accuracy above always-large comes from escalating questions
  the small model gets wrong and keeping some the large model gets wrong.
- 10.6% of the small model's answers hit the 1,024-token limit and count as wrong.
- One dataset so far. MMLU-Pro is running on Kaggle.
- The risk guarantee is marginal and holds under exchangeability. Over 100 re-splits of
  calibration and test, the mean unrescued rate was 4.7% at alpha 0.05 and was above alpha in
  25% of re-splits, as expected for an in-expectation bound.
- `trajescalate/runtime.py` was checked against the stored test features. It has not yet been
  run end to end inside a live generation loop.

## Files

- `math_geom/probe.joblib`: PCA basis, block index, feature columns, one logistic-regression probe with an
  elastic-net penalty (tuned on dev) per checkpoint, and thresholds for alpha 0.01, 0.05 and 0.10. Load with `joblib.load`.
- `math_logit/`, `math_both/`: the same for the other feature sets.
- `trajescalate/runtime.py`: hooks the block, records states, scores at each checkpoint.
- `trajescalate/features.py`, `trajescalate/crc.py`: the feature and calibration code used in
  the experiments.
- Training and evaluation code: `icml2027/code` (repository TheArchitect2000/TrajEscalate).
