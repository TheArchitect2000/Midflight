"""P(True) baseline: the small model is shown its own answer and asked whether it is right.

Follows Kadavath et al. (2022): the confidence is the probability of "Yes" against "No" as the next
token. One extra prefill per question and one generated token, with vLLM. Needs <ds>_<split>.small.jsonl
from the trace step and writes <ds>_<split>.verbal.jsonl.

Usage: python -m escalate.verbal splits/math/dev.jsonl splits/math/cal.jsonl splits/math/test.jsonl --out-dir runs/math
"""
import argparse
import json
import math
import os

from . import data
from .config import SMOKE, RunConfig

ASK = ("\n\nProposed solution:\n{answer}\n\nIs the final answer of the proposed solution correct? "
       "Reply with one word, Yes or No.")


def verbal_prompt(ex, answer):
    return data.make_prompt(ex) + ASK.format(answer=answer.strip())


def p_yes(logprobs):
    """logprobs: {token text: log-prob} of the most likely next tokens. Case and spaces are ignored."""
    mass = {"yes": 0.0, "no": 0.0}
    for t, lp in logprobs.items():
        key = t.strip().lower()
        if key in mass:
            mass[key] += math.exp(lp)
    total = mass["yes"] + mass["no"]
    return mass["yes"] / total if total > 0 else 0.5        # neither word among the top tokens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--model", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = SMOKE if args.smoke else RunConfig()

    import torch
    from vllm import LLM, SamplingParams
    llm = LLM(args.model or cfg.small_model, tensor_parallel_size=max(1, torch.cuda.device_count()), dtype="half",
              max_model_len=4096, gpu_memory_utilization=0.90, seed=cfg.seed, disable_custom_all_reduce=True)
    sp = SamplingParams(temperature=0, max_tokens=1, logprobs=20)
    for path in args.splits:
        tag, name = os.path.basename(os.path.dirname(path)), os.path.splitext(os.path.basename(path))[0]
        pre = os.path.join(args.out_dir, f"{tag}_{name}")
        with open(pre + ".small.jsonl") as f:
            rows = [json.loads(x) for x in f]
        with open(path) as f:
            ex = {e["id"]: e for e in map(json.loads, f)}
        chats = [[{"role": "user", "content": verbal_prompt(ex[r["id"]], r["output"])}] for r in rows]
        res = llm.chat(chats, sp)
        with open(pre + ".verbal.jsonl", "w") as f:
            for r, o in zip(rows, res):
                top = {v.decoded_token: v.logprob for v in o.outputs[0].logprobs[0].values()}
                f.write(json.dumps({"id": r["id"], "p_yes": p_yes(top)}) + "\n")
        print(f"{len(rows)} answers -> {pre}.verbal.jsonl", flush=True)


if __name__ == "__main__":
    main()
