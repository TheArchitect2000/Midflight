# Midflight: early escalation from reasoning trajectories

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
- `escalate/exact.py` closed-form law of the calibrated risk, lower limit of the escalation rate, and a simulation of both.
- `escalate/baselines.py` other signals under the same calibration (single states, output statistics, question text,
  prompt state, P(True)), with paired bootstrap intervals against the geometry probe.
- `escalate/ablate.py` checkpoint subsets, number of PCA components, transfer between the datasets.
- `escalate/prompt_states.py`, `escalate/verbal.py` the two GPU passes that the prompt and P(True) baselines need.
- `escalate/weights.py` probe weights.
- `escalate/fasttrace.py` the same features from vLLM answers in a separate forward pass (gen, pca, feat).
- `escalate/localgen.py` greedy answers with Hugging Face on one machine (used on a Mac with MPS).
- `light_pairs.sh` the 0.5B and 1.5B runs against the 7B.

## Running on Kaggle or Colab

`kaggle/run_job.py` runs the trace steps inside one Kaggle session and stops before the 9-hour
limit. `kaggle/push.sh job1` uploads the code and splits as a private dataset and starts the job on
two T4 GPUs. See `RUN_ON_KAGGLE_COLAB.md`.
