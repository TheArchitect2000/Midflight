#!/bin/sh
# Uploads the code + splits as a private Kaggle dataset and starts a GPU job (T4 x2).
# Needs a Kaggle login first: .venv/bin/kaggle auth login
# Usage: sh kaggle/push.sh job1
set -e
cd "$(dirname "$0")/.."
K=.venv/bin/kaggle
JOB=${1:-job1}
USER=${KAGGLE_USER:-$($K config view 2>/dev/null | awk -F': ' '/username/{print $2}' | tr -d ' ')}
[ -n "$USER" ] || { echo "Not logged in to Kaggle. Run: $K auth login"; exit 1; }
B=kaggle/build; rm -rf $B; mkdir -p $B/data/code $B/kernel
cp -r escalate splits live pcas requirements.txt $B/data/code/
find $B/data -name __pycache__ -prune -exec rm -rf {} +
cat > $B/data/dataset-metadata.json <<J
{"title": "trajescalate-code", "id": "$USER/trajescalate-code", "licenses": [{"name": "other"}]}
J
if [ -n "$SKIP_DATA" ]; then
  echo "SKIP_DATA set: using the code dataset already uploaded"
elif $K datasets status "$USER/trajescalate-code" >/dev/null 2>&1; then
  $K datasets version -p $B/data -m "update" -r zip -q
else
  $K datasets create -p $B/data -r zip -q   # private by default
fi
[ -n "$SKIP_DATA" ] || { echo "waiting for the dataset to be ready"; sleep 60; }
cp kaggle/run_job.py $B/kernel/
SRC="\"$USER/trajescalate-code\""
[ -n "$RUNS" ] && SRC="$SRC, \"$RUNS\""   # RUNS=<user>/<dataset> attaches saved runs uploaded as a dataset
KSRC=""
[ -n "$PREV" ] && KSRC="\"$PREV\""    # PREV=<user>/<kernel> attaches an earlier job's output for resuming
cat > $B/kernel/kernel-metadata.json <<J
{"id": "$USER/trajescalate-$JOB", "title": "trajescalate-$JOB", "code_file": "run_job.py",
 "language": "python", "kernel_type": "script", "is_private": true,
 "enable_gpu": true, "enable_internet": true,
 "dataset_sources": [$SRC], "kernel_sources": [$KSRC], "competition_sources": []}
J
# the script gets the job name from this line, since Kaggle runs it without arguments
printf 'import sys; sys.argv[1:] = ["%s"]\n' "$JOB" | cat - $B/kernel/run_job.py > $B/kernel/tmp && mv $B/kernel/tmp $B/kernel/run_job.py
$K kernels push -p $B/kernel --accelerator NvidiaTeslaT4
echo "started: https://www.kaggle.com/code/$USER/trajescalate-$JOB"
