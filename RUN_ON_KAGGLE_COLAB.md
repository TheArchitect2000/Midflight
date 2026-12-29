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
!cd code && python -m escalate.trace trace splits/math/train.jsonl --out-dir /content/drive/MyDrive/icml_runs
```

## After a session ends
Run the same command. It prints "k of n batches already done" and continues. When all batches are
done it writes `<dataset>_<split>.features.npz` and `.small.jsonl` for `probe.py`.
