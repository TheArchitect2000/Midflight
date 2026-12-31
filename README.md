# TrajEscalate: early escalation from reasoning trajectories

A small model reasons. After 32, 64, 128 and 256 generated tokens (and at the end) a probe reads the
hidden-state trajectory and the token log-probs and predicts whether the final answer will be wrong.
The first time the predicted error passes a threshold, the request goes to a larger model. The
threshold is set with conformal risk control so that the rate of wrong answers returned without
escalation is at most alpha on average.

## Pipeline

```
python -m escalate.make_splits                                   # fixed splits in splits/
python -m escalate.trace sample splits/math/train.jsonl --n 800  # PCA basis from ~100K token states
python -m escalate.trace trace  splits/math/{train,dev,cal,test}.jsonl
python -m escalate.large splits/math/cal.jsonl  runs/math_cal.large.jsonl    # needs LARGE_API_* env
python -m escalate.large splits/math/test.jsonl runs/math_test.large.jsonl
python -m escalate.probe runs math --group both    # also: geom, logit
python -m escalate.evaluate runs math
```

`./smoke.sh` runs the whole thing on a laptop with Qwen2.5-0.5B and tiny splits. It checks the
plumbing only; the numbers mean nothing.

## Files

- `escalate/trace.py` generation with a forward hook on one block (75% depth) and a logits processor
  for entropy, margin and chosen-token log-prob. Stores only checkpoint features.
- `escalate/features.py` trajectory features (the seven statistics of Masoomi et al., 2026, arXiv:2607.01571, plus effective dimension and path length).
- `escalate/probe.py` one elastic-net logistic regression per checkpoint, chosen on dev.
- `escalate/crc.py` threshold choice and the sequential stopping rule.
- `escalate/evaluate.py` test metrics, cost, answer-time-only baseline, and a 100-resplit check of the risk bound.
- `escalate/large.py` large-model answers through any OpenAI-compatible endpoint.

## Running on Kaggle or Colab

`kaggle/run_job.py` runs the trace steps inside one Kaggle session and stops before the 9-hour
limit. `kaggle/push.sh job1` uploads the code and splits as a private dataset and starts the job on
two T4 GPUs. See `RUN_ON_KAGGLE_COLAB.md`.

## Results so far

MATH, with Qwen2.5-7B-Instruct as the small model and Qwen2.5-32B-Instruct-AWQ as the large model
(500 test questions, alpha 0.05):

| Features | Escalated | Small tokens before escalating | Accuracy | Unrescued errors | Compute vs always-large |
|---|---|---|---|---|---|
| Geometry | 40.8% | 115 | 72.2% | 5.8% | 0.68 |
| Logit statistics | 49.8% | 407 | 71.4% | 5.8% | 0.79 |

Always small: 68.6%. Always large: 71.4%.

MMLU-Pro (3,032 test questions, alpha 0.05). The small model is wrong on 45% of these, so most
requests have to go to the large model:

| Features | Escalated | Small tokens before escalating | Accuracy | Unrescued errors | Compute vs always-large |
|---|---|---|---|---|---|
| Geometry | 73.7% | 70 | 64.3% | 5.0% | 0.88 |
| Logit statistics | 76.1% | 99 | 64.2% | 5.5% | 0.89 |

Always small: 54.5%. Always large: 66.2%. Details, other alphas and caveats are in
`results/RESULTS.md`.

`runs/smoke/` holds the laptop smoke run (Qwen2.5-0.5B). It only shows that every step runs.

## How the MATH run was made

The first version traced with `generate()` and a hook, about 55 s per question on two T4s.
`escalate/fasttrace.py` splits it in two passes: vLLM writes the greedy answers, then one forward
pass over prompt plus answer reads the block states and the full logits. On the smoke model the
states match `trace.py` and the logit statistics match to 1e-4 once the default repetition penalty
of `generate()` is turned off (`trace.py` computed them on the penalised scores). The whole MATH
set (6,000 questions) then took about 2.4 GPU-hours on Kaggle.

```
python -m escalate.fasttrace gen  splits/math/dev.jsonl splits/math/train.jsonl:2000 splits/math/cal.jsonl splits/math/test.jsonl --out-dir runs/math
python -m escalate.fasttrace feat splits/math/dev.jsonl splits/math/train.jsonl:2000 splits/math/cal.jsonl splits/math/test.jsonl --out-dir runs/math
python -m escalate.probe runs/math math --group geom
python -m escalate.evaluate runs/math math
python -m escalate.export runs/math math --group geom --out product/math_geom
```

MMLU-Pro uses the same commands with `splits/mmlu_pro/...` and `mmlu_pro`, and the PCA basis fit on MATH.

## Live loop check

`escalate/livecheck.py` runs the product probe (`live/trajescalate/runtime.py`) inside a token-by-token
generation loop and compares its scores with the offline ones (`python kaggle/run_job.py livecheck`).
On 50 test questions per dataset, every escalation decision at alpha 0.05 matched the offline one except
1 of 222 on MATH (geometry); the largest score difference was 0.015. The probes cost about 2% of the run
time and the hook 2.4%. Result: `results/livecheck/livecheck.json`. The probes need scikit-learn 1.10.0.

## Not done yet

- Baselines: semantic entropy, self-consistency, P(True), prompt-only router, FrugalGPT, AutoMix,
  Hybrid LLM, CALM-style exit, LLM-Check probe, Chain-of-Embedding.
- AIME stress test, ablations, figures.
- A prompt-only probe as a baseline for the early checkpoints.
