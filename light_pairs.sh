# Small models 0.5B and 1.5B against the 7B, on one machine (tested on an M4 Pro with MPS).
# The 7B answers must already be in runs/math_v1, runs/mmlu_pro_v1 and runs/gsm8k_7b.
set -e
ALL="splits/math/dev.jsonl splits/math/train.jsonl:2000 splits/math/cal.jsonl splits/math/test.jsonl
splits/mmlu_pro/dev.jsonl splits/mmlu_pro/train.jsonl:2000 splits/mmlu_pro/cal.jsonl splits/mmlu_pro/test.jsonl
splits/gsm8k/dev.jsonl splits/gsm8k/train.jsonl:2000 splits/gsm8k/cal.jsonl splits/gsm8k/test.jsonl"

for M in 0.5B:0.49 1.5B:1.54; do
  SIZE=${M%%:*}; B=${M##*:}
  D=runs/qwen2.5-$(echo $SIZE | tr A-Z a-z)
  export SMALL_MODEL=Qwen/Qwen2.5-$SIZE-Instruct
  mkdir -p $D
  python -m escalate.localgen $ALL --out-dir $D
  python -m escalate.fasttrace pca splits/gsm8k/train.jsonl:400 --out-dir $D
  python -m escalate.fasttrace feat $ALL --out-dir $D

  # the 7B answers are the large-model answers
  python - $D <<'PY'
import json, sys
D = sys.argv[1]
src = {"math": "runs/math_v1/math_%s.small.jsonl", "mmlu_pro": "runs/mmlu_pro_v1/mmlu_pro_%s.small.jsonl",
       "gsm8k": "runs/gsm8k_7b/gsm8k_%s.small.jsonl"}
for ds, p in src.items():
    for s in ["cal", "test"]:
        with open(p % s) as f, open(f"{D}/{ds}_{s}.large.jsonl", "w") as o:
            for line in f:
                r = json.loads(line)
                o.write(json.dumps({"id": r["id"], "correct": r["correct"], "n_prompt": r["n_prompt"], "n_out": r["n_gen"]}) + "\n")
PY

  for ds in math mmlu_pro gsm8k; do
    for g in geom logit both; do
      python -m escalate.probe $D $ds --group $g
      python -m escalate.export $D $ds --group $g --out $D/export_${ds}_$g --small-b $B --large-b 7.6
    done
  done
done
