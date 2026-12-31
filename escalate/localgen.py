"""Greedy answers with Hugging Face generate(), for machines without vLLM (e.g. a Mac with MPS).

Writes the same <out-dir>/<dataset>_<split>.gen.jsonl rows as fasttrace.py gen, so the
fasttrace pca and feat steps run on them unchanged. Finished questions are skipped on a rerun.

Usage: SMALL_MODEL=Qwen/Qwen2.5-0.5B-Instruct python -m escalate.localgen splits/math/dev.jsonl ... --out-dir runs/x
"""
import argparse
import json
import os
import time

import torch

from .config import RunConfig
from .fasttrace import chat_ids, read_jsonl
from .trace import load_model, pick_device


@torch.no_grad()
def gen_batch(cfg, tok, model, prompts, eos_ids, im_end, device):
    L = max(len(p) for p in prompts)
    ids = torch.full((len(prompts), L), tok.pad_token_id, dtype=torch.long)
    mask = torch.zeros((len(prompts), L), dtype=torch.long)
    for b, p in enumerate(prompts):
        ids[b, L - len(p):] = torch.tensor(p)
        mask[b, L - len(p):] = 1
    out = model.generate(input_ids=ids.to(device), attention_mask=mask.to(device),
                         max_new_tokens=cfg.max_new_tokens, do_sample=False,
                         eos_token_id=list(eos_ids), pad_token_id=tok.pad_token_id)
    res = []
    for row in out[:, L:].tolist():
        stop = next((i for i, t in enumerate(row) if t in eos_ids), None)
        # as in fasttrace.generate: a stopped answer ends with <|im_end|>
        res.append(row if stop is None else row[:stop] + [im_end])
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="+", help="split files; add :N to keep the first N questions")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()
    cfg = RunConfig()
    os.makedirs(args.out_dir, exist_ok=True)
    device = pick_device()
    tok, model = load_model(cfg.small_model, device)
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    eos_ids = {im_end, tok.convert_tokens_to_ids("<|endoftext|>")}
    for spec in args.splits:
        path, _, n = spec.partition(":")
        with open(path) as f:
            examples = [json.loads(x) for x in f][:int(n) if n else None]
        tag = os.path.basename(os.path.dirname(path))
        name = os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(args.out_dir, f"{tag}_{name}.gen.jsonl")
        done = {r["id"] for r in read_jsonl(out)}
        todo = [e for e in examples if e["id"] not in done]
        # similar prompt lengths in one batch waste less padding
        todo.sort(key=lambda e: len(e["question"]) + len(str(e.get("options", ""))))
        print(f"{cfg.small_model} {tag}/{name}: {len(todo)} to generate ({len(done)} done)", flush=True)
        t0 = time.time()
        for i in range(0, len(todo), args.batch_size):
            part = todo[i:i + args.batch_size]
            prompts = [chat_ids(tok, e) for e in part]
            gens = gen_batch(cfg, tok, model, prompts, eos_ids, im_end, device)
            with open(out, "a") as f:
                for e, p, g in zip(part, prompts, gens):
                    f.write(json.dumps({"id": e["id"], "prompt_ids": p, "gen_ids": g}) + "\n")
            k = i + len(part)
            print(f"  {k}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)
        if device == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    main()
