"""Calibrate a probe's thresholds on your own traffic.

Step 1, collect: run the small model on your requests and record the probe's score at every
checkpoint, with the small model's full answer.

    midflight collect requests.jsonl scored.jsonl --probe qwen2.5-7b-math

requests.jsonl has one request per line: {"messages": [...]} or {"prompt": "..."}, plus an optional
"reference" (the right answer). With --grader boxed or --grader exact the answers are marked right or
wrong against the reference; otherwise fill in "correct": true/false yourself (or with your own
grader) before step 2.

Step 2, calibrate: choose the thresholds for your error limits and write a new probe file.

    midflight calibrate scored.jsonl --probe qwen2.5-7b-math --alpha 0.05 --out my-probe.joblib

The threshold is chosen with conformal risk control: the share of wrong answers that the small model
returns without a flag stays under alpha on average, for requests like the calibration set. Use at
least a few thousand labelled requests, keep a held-out set to check the result, and recalibrate when
your traffic changes.
"""
import json
import re
import time

import joblib
import numpy as np

from . import crc


def last_boxed(text):
    start = text.rfind("\\boxed")
    if start < 0:
        return None
    i = text.find("{", start)
    if i < 0:
        return None
    depth = 0
    for j in range(i, len(text)):
        depth += {"{": 1, "}": -1}.get(text[j], 0)
        if depth == 0:
            return text[i + 1:j]
    return None


def _norm(s):
    s = re.sub(r"\\text\{\s*([^}]*)\}", r"\1", s.strip())
    s = s.replace("dfrac", "frac").replace("$", "").replace(" ", "").rstrip(".")
    try:
        f = float(s)
        s = repr(int(f)) if f == int(f) else repr(f)
    except ValueError:
        pass
    return s.lower()


def grade(answer, reference, grader):
    if grader == "boxed":
        got = last_boxed(answer)
        return got is not None and _norm(got) == _norm(str(reference))
    if grader == "exact":
        return _norm(answer) == _norm(str(reference))
    raise ValueError(grader)


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def collect(router, in_path, out_path, grader=None, max_new_tokens=None):
    rows = read_jsonl(in_path)
    with open(out_path, "w") as out:
        for i, r in enumerate(rows):
            messages = r.get("messages") or [{"role": "user", "content": r["prompt"]}]
            gen, probs, _ = router.run_small(messages, max_new_tokens, stop_on_flag=False)
            answer = router.tok.decode(gen, skip_special_tokens=True)
            rec = {"id": r.get("id", i), "answer": answer, "n_tokens": len(gen), "probs": probs}
            if "reference" in r:
                rec["reference"] = r["reference"]
                if grader:
                    rec["correct"] = grade(answer, r["reference"], grader)
            out.write(json.dumps(rec) + "\n")
            print(f"{i + 1}/{len(rows)}  tokens {len(gen)}", flush=True)


def calibrate(probe_path_or_bundle, scored_path, alphas, out_path):
    bundle = dict(probe_path_or_bundle) if isinstance(probe_path_or_bundle, dict) else joblib.load(probe_path_or_bundle)
    rows = read_jsonl(scored_path)
    missing = [r["id"] for r in rows if "correct" not in r]
    if missing:
        raise ValueError(f"{len(missing)} rows have no 'correct' label (first: {missing[0]})")
    ckpts = bundle["checkpoints"]
    P = np.array([[r["probs"].get(c, np.nan) for c in ckpts] for r in rows], dtype=float)
    wrong = np.array([not r["correct"] for r in rows])
    score = crc.request_score(P)
    report = {"requests": len(rows), "small_model_right": float(1 - wrong.mean()), "by_alpha": {}}
    th = dict(bundle["thresholds"])
    for a in alphas:
        tau = float(crc.choose_tau(score, wrong, a))
        th[float(a)] = tau
        report["by_alpha"][str(a)] = {
            "threshold": tau,
            "flagged": float(np.mean(score >= tau)),
            "unflagged_wrong_on_this_set": float(np.mean(wrong & (score < tau))),
        }
    bundle["thresholds"] = th
    bundle["calibration"] = {"requests": len(rows), "alphas": [float(a) for a in alphas],
                             "date": time.strftime("%Y-%m-%d"), "source": str(scored_path)}
    joblib.dump(bundle, out_path)
    return report
