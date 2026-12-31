"""Datasets, prompts and answer checking.

Each example is a dict with: id, dataset, question, gold, and (for MMLU-Pro) options.
"""
import random
import re

from datasets import load_dataset

MATH_SUBJECTS = [
    "algebra", "counting_and_probability", "geometry", "intermediate_algebra",
    "number_theory", "prealgebra", "precalculus",
]

MATH_PROMPT = (
    "Solve the problem. Reason step by step, then put the final answer in \\boxed{{}}.\n\n"
    "Problem: {question}"
)

MCQ_PROMPT = (
    "Answer the multiple-choice question. Think step by step, then finish with "
    "\"The answer is (X)\" where X is the letter of your choice.\n\n"
    "Question: {question}\n\nOptions:\n{options}"
)

LETTERS = "ABCDEFGHIJ"


# ---------- loading ----------

def load_math_train():
    rows = []
    for subj in MATH_SUBJECTS:
        ds = load_dataset("EleutherAI/hendrycks_math", subj, split="train")
        for i, r in enumerate(ds):
            gold = last_boxed(r["solution"])
            if gold is None:
                continue
            rows.append({"id": f"math-train-{subj}-{i}", "dataset": "math",
                         "question": r["problem"], "gold": gold, "level": r["level"]})
    return rows


def load_math500():
    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    return [{"id": f"math500-{r['unique_id']}", "dataset": "math", "question": r["problem"],
             "gold": r["answer"], "level": r["level"]} for r in ds]


def load_mmlu_pro():
    ds = load_dataset("TIGER-Lab/MMLU-Pro", split="test")
    return [{"id": f"mmlupro-{r['question_id']}", "dataset": "mmlu_pro", "question": r["question"],
             "options": r["options"], "gold": r["answer"], "category": r["category"]} for r in ds]


def load_gsm8k(split_name):
    ds = load_dataset("openai/gsm8k", "main", split=split_name)
    # the reference solution ends with "#### <number>"
    return [{"id": f"gsm8k-{split_name}-{i}", "dataset": "gsm8k", "question": r["question"],
             "gold": r["answer"].split("####")[-1].strip().replace(",", "")} for i, r in enumerate(ds)]


def split(rows, sizes, seed=0):
    """Shuffle once and cut into consecutive parts. sizes may contain one None (= the rest)."""
    rows = list(rows)
    random.Random(seed).shuffle(rows)
    fixed = sum(s for s in sizes if s is not None)
    if fixed > len(rows):
        raise ValueError(f"asked for {fixed} rows, have {len(rows)}")
    sizes = [s if s is not None else len(rows) - fixed for s in sizes]
    out, start = [], 0
    for s in sizes:
        out.append(rows[start:start + s])
        start += s
    return out


def make_prompt(ex):
    if ex["dataset"] in ("math", "gsm8k"):
        return MATH_PROMPT.format(question=ex["question"])
    opts = "\n".join(f"({LETTERS[i]}) {o}" for i, o in enumerate(ex["options"]))
    return MCQ_PROMPT.format(question=ex["question"], options=opts)


# ---------- answer checking ----------

def last_boxed(text):
    """Content of the last \\boxed{...}, with nested braces handled. None if absent."""
    start = text.rfind("\\boxed")
    if start < 0:
        return None
    i = text.find("{", start)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        if text[j] == "{":
            depth += 1
        elif text[j] == "}":
            depth -= 1
            if depth == 0:
                return text[i + 1:j]
    return None


def _norm_math(s):
    s = s.strip()
    s = s.replace("\\left", "").replace("\\right", "").replace("\\!", "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\%", "").replace("%", "")
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s)
    s = s.replace("$", "").replace(" ", "")
    s = s.rstrip(".")
    if s.startswith("x=") or s.startswith("y="):
        s = s[2:]
    # 0.5 vs .5 and 5.0 vs 5
    try:
        f = float(s)
        s = repr(int(f)) if f == int(f) else repr(f)
    except ValueError:
        pass
    return s


def grade_math(output, gold):
    pred = last_boxed(output)
    if pred is None:
        return False
    return _norm_math(pred) == _norm_math(gold)


_NUM_RE = re.compile(r"-?\d+(?:\.\d+)?")


def grade_gsm8k(output, gold):
    """GSM8K answers are numbers: compare the last number inside the last \\boxed{} with the gold one."""
    pred = last_boxed(output)
    if pred is None:
        return False
    nums = _NUM_RE.findall(pred.replace(",", ""))
    if not nums:
        return False
    try:
        return abs(float(nums[-1]) - float(gold)) < 1e-6
    except ValueError:
        return False


_MCQ_RE = re.compile(r"answer is \(?([A-J])\)?", re.IGNORECASE)


def grade_mcq(output, gold):
    m = _MCQ_RE.findall(output)
    return bool(m) and m[-1].upper() == gold


def grade(ex, output):
    if ex["dataset"] == "math":
        return grade_math(output, ex["gold"])
    if ex["dataset"] == "gsm8k":
        return grade_gsm8k(output, ex["gold"])
    return grade_mcq(output, ex["gold"])
