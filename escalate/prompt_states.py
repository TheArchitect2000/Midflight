"""State of the last prompt token at the probe block, for the prompt-only baseline.

One forward pass over the prompt, no generation. Only the blocks up to the probe block are kept, so a
7B model in fp16 needs about 11 GB and fits on a single T4. Writes <out>/<ds>_<split>.prompt.npz with
the full-width states (float16) and the question ids, in the order of the split.

Usage: python -m escalate.prompt_states splits/math/train.jsonl:2000 splits/math/dev.jsonl ... --out-dir runs/math
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from .config import SMOKE, RunConfig
from .fasttrace import chat_ids
from .trace import pick_device


def probe_block(n_layers, frac):
    """Same block as trace.hook_layer."""
    return min(n_layers - 1, int(round(frac * n_layers)) - 1)


def load_lower_half(name, frac, device):
    """The model without the blocks above the probe block. Its last hidden state is the block's output."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    cfg = AutoConfig.from_pretrained(name)
    cfg.num_hidden_layers = probe_block(cfg.num_hidden_layers, frac) + 1
    if getattr(cfg, "layer_types", None):
        cfg.layer_types = cfg.layer_types[:cfg.num_hidden_layers]
    dtype = torch.float16 if device != "cpu" else torch.float32
    model = AutoModel.from_pretrained(name, config=cfg, dtype=dtype).to(device).eval()
    model.norm = torch.nn.Identity()            # the hook in trace.py reads the state before the final norm
    return tok, model


@torch.no_grad()
def last_states(model, prompts, pad_id, device, batch_tokens=16000):
    """prompts: list of token-id lists. Returns (n, d) float16, in the order given."""
    order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))
    out, batch = [None] * len(prompts), []

    def flush():
        if not batch:
            return
        width = max(len(prompts[i]) for i in batch)
        ids = torch.full((len(batch), width), pad_id, dtype=torch.long)
        mask = torch.zeros((len(batch), width), dtype=torch.long)
        for b, i in enumerate(batch):           # left padding, so the last position is the last token
            ids[b, width - len(prompts[i]):] = torch.tensor(prompts[i])
            mask[b, width - len(prompts[i]):] = 1
        h = model(input_ids=ids.to(device), attention_mask=mask.to(device), use_cache=False).last_hidden_state
        for b, i in enumerate(batch):
            out[i] = h[b, -1].to(torch.float16).cpu().numpy()
        del h
        if device == "mps":                      # without this the MPS cache grows until the machine swaps
            torch.mps.empty_cache()
        batch.clear()

    for i in order:
        if batch and len(prompts[i]) * (len(batch) + 1) > batch_tokens:
            flush()
        batch.append(i)
    flush()
    return np.stack(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("splits", nargs="+", help="split files; add :N to keep the first N questions")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--model", default=None)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--batch-tokens", type=int, default=16000, help="use about 3000 on a 24 GB laptop")
    args = ap.parse_args()
    cfg = SMOKE if args.smoke else RunConfig()
    device = pick_device()
    os.makedirs(args.out_dir, exist_ok=True)
    tok, model = load_lower_half(args.model or cfg.small_model, cfg.layer_frac, device)
    print(f"{args.model or cfg.small_model} on {device}, blocks 0-{len(model.layers) - 1}", flush=True)
    for spec in args.splits:
        path, _, n = spec.partition(":")
        with open(path) as f:
            examples = [json.loads(x) for x in f][:int(n) if n else None]
        tag, name = os.path.basename(os.path.dirname(path)), os.path.splitext(os.path.basename(path))[0]
        out = os.path.join(args.out_dir, f"{tag}_{name}.prompt.npz")
        if os.path.exists(out):
            print(out, "already there, skipping", flush=True)
            continue
        t0 = time.time()
        states = last_states(model, [chat_ids(tok, e) for e in examples], tok.pad_token_id, device,
                             args.batch_tokens)
        np.savez(out, states=states, ids=np.array([e["id"] for e in examples]))
        print(f"{len(examples)} prompts in {time.time() - t0:.0f} s -> {out}", flush=True)


if __name__ == "__main__":
    main()
