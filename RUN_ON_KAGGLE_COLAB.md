# Running on Kaggle or Colab

Both stop sessions without warning (Kaggle: 9 hours max; Colab: idle or quota). `trace` saves every
batch to `<out-dir>/<dataset>_<split>.parts/` and skips finished batches on the next run, so just run
the same command again. Keep `--n` and `--batch-size` the same between runs (the code refuses otherwise).

## Kaggle (free, 30 GPU-hours a week)
Settings: Accelerator = GPU T4 x2, Internet = on. Output must go to /kaggle/working, which is saved
when you "Save Version". To continue later, add the previous version's output as an input and copy it back.

```
!git clone <your private repo> code && cd code && pip install -q -r requirements.txt
!cd code && python -m escalate.make_splits
!cd code && python -m escalate.trace trace splits/math/train.jsonl --out-dir /kaggle/working/runs --batch-size 8
```
The 7B model in fp16 (~15 GB) is split across the two T4s automatically. T4s are slow; use Kaggle for
the PCA pass, the dev split and MMLU-Pro parts, and a faster GPU for the big MATH splits if needed.

## Colab
Runtime > Change runtime type > A100 (paid) or T4 (free). Write to Google Drive so nothing is lost:

```
from google.colab import drive; drive.mount('/content/drive')
!git clone <your private repo> code && cd code && pip install -q -r requirements.txt
!cd code && python -m escalate.trace trace splits/math/train.jsonl --out-dir /content/drive/MyDrive/midflight_runs
```

## Inputs of the baselines
State of the last prompt token for all splits (one T4 is enough, no earlier run needed):

```
!cd code && python -m escalate.prompt_states splits/math/train.jsonl:2000 splits/math/dev.jsonl splits/math/cal.jsonl splits/math/test.jsonl --out-dir runs/math
!cd code && python -m escalate.prompt_states splits/mmlu_pro/train.jsonl:2000 splits/mmlu_pro/dev.jsonl splits/mmlu_pro/cal.jsonl splits/mmlu_pro/test.jsonl --out-dir runs/mmlu_pro
```

P(True) needs vLLM and the `.small.jsonl` files of the earlier runs in the same folder:

```
!cd code && python -m escalate.verbal splits/math/dev.jsonl splits/math/cal.jsonl splits/math/test.jsonl --out-dir runs/math
```

On Kaggle the same steps are the jobs `prompts`, `verbalmath` and `verbalmmlu` of `kaggle/run_job.py`. Attach the
earlier runs with `RUNS=` for the last two.

## After a session ends
Run the same command. It prints "k of n batches already done" and continues. When all batches are
done it writes `<dataset>_<split>.features.npz` and `.small.jsonl` for `probe.py`.
