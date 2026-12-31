"""Faster trace in two passes, with the same features as trace.py.

HF generate() with a hook and a logits processor ran at about 55 s per question on Kaggle's
2 x T4, which is too slow for 20k questions. Here the work is split:

  gen    vLLM writes the small model's greedy answers (token ids) for a split
  feat   one forward pass over prompt + answer reads the block-20 states and the full logits

With teacher forcing the forward pass sees the same inputs the model saw while generating, so
the states and logit statistics are those of the generated tokens. The answers come from vLLM's
greedy decoding, which can differ from HF's greedy decoding by a few tokens on near-ties; the
features are always computed on the answer that was actually graded.
"""
import argparse
import json
import os
import time

import numpy as np
import torch

from . import data
from .config import SMOKE, RunConfig


def chat_ids(tok, ex):
    text = tok.apply_chat_template([{"role": "user", "content": data.make_prompt(ex)}],
                                   tokenize=False, add_generation_prompt=True)
    return tok(text)["input_ids"]


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f]


def generate(cfg, examples, out_path, chunk=500, outs=None):
    """outs maps question id -> output file; out_path is used when outs is None."""
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    outs = outs or {e["id"]: out_path for e in examples}
    done = {r["id"] for p in set(outs.values()) for r in read_jsonl(p)}
    todo = [e for e in examples if e["id"] not in done]
    print(f"{len(todo)} to generate ({len(done)} already done)", flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(cfg.small_model)
    llm = LLM(cfg.small_model, tensor_parallel_size=torch.cuda.device_count(), dtype="half",
              max_model_len=3072, gpu_memory_utilization=0.90, seed=cfg.seed,
              disable_custom_all_reduce=True)
    sp = SamplingParams(temperature=0, max_tokens=cfg.max_new_tokens)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    t0 = time.time()
    for i in range(0, len(todo), chunk):
        part = todo[i:i + chunk]
        prompts = [chat_ids(tok, e) for e in part]
        res = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp)
        for ex, p, o in zip(part, prompts, res):
            g = list(o.outputs[0].token_ids)
            if o.outputs[0].finish_reason == "stop" and (not g or g[-1] != eos):
                g.append(eos)       # keep the stop token, as trace.py counts it
            with open(outs[ex["id"]], "a") as f:
                f.write(json.dumps({"id": ex["id"], "prompt_ids": p, "gen_ids": g}) + "\n")
        print(f"{i + len(part)}/{len(todo)}  {(time.time() - t0) / 60:.1f} min", flush=True)


class FullHook:
    def __init__(self):
        self.h = None

    def __call__(self, module, inp, out):
        self.h = out[0] if isinstance(out, tuple) else out


@torch.no_grad()
def forward_batch(model, hook, lm_head, rows, pad_id, device):
    """Left-padded forward pass. Returns per-example states (n-1, d) and ent/margin/logp (n,)."""
    seqs = [r["prompt_ids"] + r["gen_ids"] for r in rows]
    L = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    mask = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        ids[b, L - len(s):] = torch.tensor(s)
        mask[b, L - len(s):] = 1
    first = model.model.embed_tokens.weight.device
    out = model.model(input_ids=ids.to(first), attention_mask=mask.to(first))
    last = out.last_hidden_state
    res = []
    for b, r in enumerate(rows):
        n, plen = len(r["gen_ids"]), len(r["prompt_ids"])
        start = L - len(seqs[b]) + plen            # position of the first generated token
        # states of generated tokens 0..n-2 (the hook in trace.py skips the prefill step)
        st = hook.h[b, start:start + n - 1].to(torch.float16)
        # logits at the positions that predicted generated tokens 0..n-1
        pos = slice(start - 1, start - 1 + n)
        lp = torch.log_softmax(lm_head(last[b, pos].to(lm_head.weight.device)).float(), -1)
        top2 = lp.topk(2, -1).values
        tgt = torch.tensor(r["gen_ids"], device=lp.device).unsqueeze(1)
        res.append((st.clone(), (-(lp.exp() * lp).sum(-1)).cpu().numpy(),
                    (top2[:, 0] - top2[:, 1]).cpu().numpy(),
                    lp.gather(1, tgt).squeeze(1).cpu().numpy()))
    return res


def load_hooked(cfg):
    from .trace import load_model, pick_device
    tok, model = load_model(cfg.small_model, pick_device())
    layers = model.model.layers
    idx = min(len(layers) - 1, int(round(cfg.layer_frac * len(layers))) - 1)   # same block as trace.py
    full = FullHook()
    layers[idx].register_forward_hook(full)
    return tok, model, full


def forward_split(model, hook, rows, pad_id, device):
    """forward_batch, halving the batch when a card runs out of memory."""
    try:
        return forward_batch(model, hook, model.lm_head, rows, pad_id, device)
    except torch.OutOfMemoryError:
        if len(rows) == 1:
            raise
        hook.h = None
        torch.cuda.empty_cache()
        h = len(rows) // 2
        return (forward_split(model, hook, rows[:h], pad_id, device)
                + forward_split(model, hook, rows[h:], pad_id, device))


def featurize(cfg, examples, gen_path, pca_path, out_prefix, batch_tokens=8000, max_rows=16, loaded=None):
    from .trace import _feature_rows
    from . import features

    if os.path.exists(out_prefix + ".features.npz"):
        print(f"{out_prefix}.features.npz already there, skipping", flush=True)
        return
    # the caller loads the model once for all splits (a second copy does not fit on the GPUs)
    tok, model, full = loaded or load_hooked(cfg)
    if torch.cuda.is_available():
        dm = getattr(model, "hf_device_map", {})
        print("dtype", next(model.parameters()).dtype, "blocks per device",
              {d: sum(1 for k, v in dm.items() if v == d) for d in set(dm.values())}, flush=True)
        print("GiB allocated after load", [round(torch.cuda.memory_allocated(i) / 2**30, 2)
                                           for i in range(torch.cuda.device_count())], flush=True)
    gens = {r["id"]: r for r in read_jsonl(gen_path)}
    missing = [e["id"] for e in examples if e["id"] not in gens]
    if missing:
        raise RuntimeError(f"{len(missing)} questions have no generated answer in {gen_path}")

    p = np.load(pca_path)
    dev = next(model.parameters()).device
    mean = torch.tensor(p["mean"], device=dev, dtype=torch.float32)
    comps = torch.tensor(p["components"], device=dev, dtype=torch.float32)
    ckpts = list(cfg.checkpoints) + ["end"]
    names = features.geometric_names(comps.shape[0]) + features.EFFDIM_NAMES + features.LOGIT_NAMES
    width = len(names)

    # batches of similar length, fixed by the order of the split so a restart sees the same plan
    order = sorted(range(len(examples)), key=lambda i: len(gens[examples[i]["id"]]["prompt_ids"])
                   + len(gens[examples[i]["id"]]["gen_ids"]))
    batches, cur, longest = [], [], 0
    for i in order:
        n = len(gens[examples[i]["id"]]["prompt_ids"]) + len(gens[examples[i]["id"]]["gen_ids"])
        if cur and (max(longest, n) * (len(cur) + 1) > batch_tokens or len(cur) == max_rows):
            batches.append(cur)
            cur, longest = [], 0
        cur.append(i)
        longest = max(longest, n)
    if cur:
        batches.append(cur)

    # trace.py uses .parts; the batch size is in the name so a changed size starts a new folder
    parts = f"{out_prefix}.fparts{batch_tokens}x{max_rows}"
    os.makedirs(parts, exist_ok=True)
    plan = [[examples[i]["id"] for i in b] for b in batches]
    manifest = os.path.join(parts, "manifest.json")
    if os.path.exists(manifest):
        with open(manifest) as f:
            if json.load(f) != plan:
                raise RuntimeError(f"{parts} was started with a different plan; delete it or use another --out-dir")
    else:
        with open(manifest, "w") as f:
            json.dump(plan, f)
    todo = [j for j in range(len(batches)) if not os.path.exists(os.path.join(parts, f"{j:05d}.json"))]
    print(f"{len(batches) - len(todo)} of {len(batches)} batches already done", flush=True)

    t0 = time.time()
    for k, j in enumerate(todo, 1):
        batch = [examples[i] for i in batches[j]]
        rows = [gens[e["id"]] for e in batch]
        res = forward_split(model, full, rows, tok.pad_token_id, dev)
        if k <= 3 and torch.cuda.is_available():
            print("batch", j, "rows", len(rows), "longest", max(len(r["prompt_ids"]) + len(r["gen_ids"]) for r in rows),
                  "peak GiB", [round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
                               for i in range(torch.cuda.device_count())], flush=True)
        T = max(len(r["gen_ids"]) for r in rows)
        d = res[0][0].shape[-1]
        states = torch.zeros((len(rows), max(1, T - 1), d), dtype=torch.float16, device=dev)
        ent, margin, logp = (np.zeros((len(rows), T), dtype=np.float32) for _ in range(3))
        for b, (st, e, m, l) in enumerate(res):
            states[b, :len(st)] = st.to(dev)
            ent[b, :len(e)], margin[b, :len(m)], logp[b, :len(l)] = e, m, l
        lens = [len(r["gen_ids"]) for r in rows]
        texts = tok.batch_decode([r["gen_ids"] for r in rows], skip_special_tokens=True)
        out = (texts, lens, states, ent, margin, logp, [len(r["prompt_ids"]) for r in rows])
        feats, out_rows = _feature_rows(cfg, batch, out, mean, comps, ckpts, width)
        base = os.path.join(parts, f"{j:05d}")
        np.savez(base + ".npz", **{f"ckpt_{c}": feats[c] for c in ckpts})
        with open(base + ".tmp", "w") as f:
            json.dump(out_rows, f)
        os.replace(base + ".tmp", base + ".json")
        del res, states
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            torch.mps.empty_cache()
        if k % 10 == 0 or k == len(todo):
            rate = (time.time() - t0) / k
            print(f"batch {k}/{len(todo)}  {rate:.1f}s/batch  ~{rate * (len(todo) - k) / 60:.0f} min left", flush=True)

    # merge in the split's own order
    merge_parts_by_id(parts, len(batches), ckpts, names, out_prefix, [e["id"] for e in examples])


def fit_pca_from_gen(cfg, examples, gen_path, out_path, max_states=100_000, keep_p=0.25, rows_per_batch=8):
    """PCA basis from the states of generated answers, as trace.py's sample step does it.
    Used for the smaller models, whose hidden size differs from the 7B's."""
    from sklearn.decomposition import PCA
    tok, model, full = load_hooked(cfg)
    gens = {r["id"]: r for r in read_jsonl(gen_path)}
    rows = [gens[e["id"]] for e in examples if e["id"] in gens]
    dev = next(model.parameters()).device
    rng = np.random.default_rng(cfg.seed)
    pool = []
    for i in range(0, len(rows), rows_per_batch):
        for st, *_ in forward_split(model, full, rows[i:i + rows_per_batch], tok.pad_token_id, dev):
            s = st.float().cpu().numpy()
            pool.append(s[rng.random(len(s)) < keep_p])
        if sum(len(p) for p in pool) >= max_states:
            break
    x = np.concatenate(pool)[:max_states]
    pca = PCA(n_components=cfg.pca_dims, svd_solver="randomized", random_state=cfg.seed).fit(x)
    np.savez(out_path, mean=pca.mean_, components=pca.components_,
             explained=pca.explained_variance_ratio_, n_states=len(x))
    print(f"PCA on {len(x)} states from {len(rows)} answers, explained "
          f"{pca.explained_variance_ratio_.sum():.3f} -> {out_path}", flush=True)


def merge_parts_by_id(parts, n_batches, ckpts, names, out_prefix, expected_ids):
    feats, rows = {c: {} for c in ckpts}, {}
    for j in range(n_batches):
        base = os.path.join(parts, f"{j:05d}")
        z = np.load(base + ".npz")
        with open(base + ".json") as f:
            rs = json.load(f)
        for b, r in enumerate(rs):
            rows[r["id"]] = r
            for c in ckpts:
                feats[c][r["id"]] = z[f"ckpt_{c}"][b]
    np.savez(out_prefix + ".features.npz", names=np.array(names), ids=np.array(expected_ids),
             **{f"ckpt_{c}": np.stack([feats[c][i] for i in expected_ids]) for c in ckpts})
    with open(out_prefix + ".small.jsonl", "w") as f:
        for i in expected_ids:
            f.write(json.dumps(rows[i]) + "\n")
    print(f"merged {len(expected_ids)} examples -> {out_prefix}.features.npz  accuracy "
          f"{np.mean([rows[i]['correct'] for i in expected_ids]):.3f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["gen", "feat", "pca"])
    ap.add_argument("splits", nargs="+", help="split files; add :N to keep the first N questions")
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--pca", default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    cfg = SMOKE if args.smoke else RunConfig()
    os.makedirs(args.out_dir, exist_ok=True)
    jobs = []
    for spec in args.splits:
        path, _, n = spec.partition(":")
        with open(path) as f:
            examples = [json.loads(x) for x in f][:int(n) if n else None]
        tag = os.path.basename(os.path.dirname(path))
        name = os.path.splitext(os.path.basename(path))[0]
        jobs.append((examples, os.path.join(args.out_dir, f"{tag}_{name}")))
    if args.mode == "gen":
        # one vLLM engine for all splits; loading it takes several minutes
        generate(cfg, [e for ex, _ in jobs for e in ex], None, outs={e["id"]: p + ".gen.jsonl"
                 for ex, p in jobs for e in ex})
    elif args.mode == "pca":
        examples, prefix = jobs[0]
        out = args.pca or os.path.join(args.out_dir, "pca.npz")
        if os.path.exists(out):
            print(out, "already there, skipping", flush=True)
        else:
            fit_pca_from_gen(cfg, examples, prefix + ".gen.jsonl", out)
    else:
        loaded = None
        for examples, prefix in jobs:
            if loaded is None and not os.path.exists(prefix + ".features.npz"):
                loaded = load_hooked(cfg)
            featurize(cfg, examples, prefix + ".gen.jsonl",
                      args.pca or os.path.join(args.out_dir, "pca.npz"), prefix, loaded=loaded)


if __name__ == "__main__":
    main()
