"""Write the fixed splits once, so every later step reads the same questions.

MATH:     probe train 4,000 / dev 1,000 / calibration = rest of the MATH train set / test = MATH500
MMLU-Pro: probe train 5,000 / dev 1,000 / calibration 3,000 / test = rest
GSM8K:    probe train 4,000 / dev 1,000 / calibration = rest of the GSM8K train set / test = GSM8K test
"""
import argparse
import json
import os

from . import data


def write(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows):6d}  {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="splits")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--datasets", default="math,mmlu_pro,gsm8k")
    args = ap.parse_args()
    which = args.datasets.split(",")

    if "gsm8k" in which:
        tr, dev, cal = data.split(data.load_gsm8k("train"), [4000, 1000, None], seed=args.seed)
        for name, rows in [("train", tr), ("dev", dev), ("cal", cal), ("test", data.load_gsm8k("test"))]:
            write(rows, f"{args.out}/gsm8k/{name}.jsonl")
    if "math" in which:
        write_math(args)
    if "mmlu_pro" in which:
        mp = data.load_mmlu_pro()
        for name, rows in zip(["train", "dev", "cal", "test"],
                              data.split(mp, [5000, 1000, 3000, None], seed=args.seed)):
            write(rows, f"{args.out}/mmlu_pro/{name}.jsonl")


def write_math(args):
    math500 = data.load_math500()
    test_q = {r["question"].strip() for r in math500}
    train = [r for r in data.load_math_train() if r["question"].strip() not in test_q]
    tr, dev, cal = data.split(train, [4000, 1000, None], seed=args.seed)
    for name, rows in [("train", tr), ("dev", dev), ("cal", cal), ("test", math500)]:
        write(rows, f"{args.out}/math/{name}.jsonl")


if __name__ == "__main__":
    main()
