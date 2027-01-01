# Calibration

A probe keeps its error limit only on requests like the ones it was calibrated on. There are two
levels of calibration.

## Recalibrate the thresholds of an existing probe

Use this when the small model and the kind of request match a probe you have (for example a built-in
probe), but your traffic differs.

**1. Requests.** One JSON object per line:

```json
{"id": "q1", "messages": [{"role": "user", "content": "..."}], "reference": "42"}
{"id": "q2", "prompt": "...", "reference": "B"}
```

`reference` is optional. Use a few thousand requests.

**2. Collect.** Run the small model to the end on every request and record the probe score at each
checkpoint:

```bash
midflight collect requests.jsonl scored.jsonl --probe qwen2.5-7b-math --grader boxed
```

`--grader boxed` compares the last `\boxed{...}` in the answer with `reference`; `--grader exact`
compares the whole answer. Without a grader, add `"correct": true` or `false` to each line of
`scored.jsonl` yourself, or with your own checker.

**3. Calibrate.**

```bash
midflight calibrate scored.jsonl --probe qwen2.5-7b-math --alpha 0.01 0.05 0.1 --out my-probe.joblib
```

It prints, for each limit, the threshold, the share of requests that would be flagged, and the share of
unflagged wrong answers on this set. The threshold is the largest one for which
`(1 + unflagged wrong answers) / (n + 1) <= alpha` (conformal risk control), so the limit holds on
average for new requests from the same distribution. Check the probe on held-out requests before you
rely on it, and recalibrate when your traffic, prompt or model changes.

**4. Use it.** `PROBE=my-probe.joblib midflight serve`, or `Router.from_pretrained(probe="my-probe.joblib")`.

## Train a probe for a different small model

The pipeline in `escalate/` traces the small model on labelled requests, fits the projection and the
per-checkpoint probes, and exports a probe file:

1. Split your labelled requests into train, dev, cal and test JSONL files (`python -m escalate.make_splits`
   shows the format).
2. `python -m escalate.trace sample splits/<name>/train.jsonl --n 800` fits the projection.
3. `python -m escalate.trace trace splits/<name>/{train,dev,cal,test}.jsonl` records the features.
4. `python -m escalate.large splits/<name>/cal.jsonl runs/<name>_cal.large.jsonl` gets large-model
   answers for cal and test (OpenAI-compatible endpoint, set `LARGE_API_*`).
5. `python -m escalate.probe runs <name> --group geom` trains the probes.
6. `python -m escalate.export runs <name> <dataset> --group geom --out my-probe/` writes `probe.joblib`.

Set `SMALL_MODEL` to your model. `./smoke.sh` runs the whole pipeline on a laptop with a 0.5B model and
tiny splits to check the setup.
