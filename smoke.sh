#!/bin/sh
# End-to-end check on a laptop with Qwen2.5-0.5B: tiny splits, short generations.
set -e
PY=.venv/bin/python
[ -f splits/math/train.jsonl ] || $PY -m escalate.make_splits
mkdir -p runs/smoke/splits/math
for s in train:80 dev:40 cal:80 test:60; do
  name=${s%%:*}; n=${s##*:}
  head -n "$n" splits/math/$name.jsonl > runs/smoke/splits/math/$name.jsonl
done
$PY -m escalate.trace sample runs/smoke/splits/math/train.jsonl --n 24 --smoke --max-states 3000
for s in train dev cal test; do
  $PY -m escalate.trace trace runs/smoke/splits/math/$s.jsonl --smoke
done
for g in both geom logit; do $PY -m escalate.probe runs/smoke math --group $g; done
$PY -m escalate.evaluate runs/smoke math --reps 20
