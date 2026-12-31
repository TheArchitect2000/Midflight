"""Run the small model and record what the probe needs.

Two modes:
  sample  collect a random subset of hidden states from training questions and fit the PCA basis
  trace   generate answers and compute trajectory + logit features at every checkpoint

Hidden states are read with a forward hook on one decoder block, so we never ask the model for
all layers. The prefill call is skipped: each later call gives the state of the token generated
in the step before, which is "one state per generated token".
"""
import argparse
import json
import os
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

from . import data, features
from .config import SMOKE, RunConfig


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class StateHook:
    def __init__(self):
        self.steps = []
        self.active = False

    def __call__(self, module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        if not self.active or h.shape[1] != 1:   # skip prefill
            return
        self.steps.append(h[:, -1, :].detach().to(torch.float16))


class LogitStats(LogitsProcessor):
    """Records entropy and top-2 margin per step, and the log-prob of the token actually chosen.

    The chosen token is only known on the next call, so the previous log-softmax is kept one step.
    Scores are returned unchanged.
    """

    def __init__(self, prompt_len):
        self.prompt_len = prompt_len
        self.ent, self.margin, self.logp = [], [], []
        self._prev = None

    def __call__(self, input_ids, scores):
        lp = torch.log_softmax(scores.float(), dim=-1)
        if self._prev is not None:
            chosen = input_ids[:, -1:]
            self.logp.append(self._prev.gather(1, chosen).squeeze(1).cpu())
        top2 = lp.topk(2, dim=-1).values
        self.margin.append((top2[:, 0] - top2[:, 1]).cpu())
        self.ent.append(-(lp.exp() * lp).sum(-1).cpu())
        self._prev = lp
        return scores

    def finish(self, sequences):
        if self._prev is not None and sequences.shape[1] > self.prompt_len + len(self.logp):
            chosen = sequences[:, self.prompt_len + len(self.logp)].unsqueeze(1).to(self._prev.device)
            self.logp.append(self._prev.gather(1, chosen).squeeze(1).cpu())
        return (torch.stack(self.ent, 1).numpy(), torch.stack(self.margin, 1).numpy(),
                torch.stack(self.logp, 1).numpy())


def split_map(name, devices):
    """device_map that gives each device an equal run of decoder blocks."""
    from transformers import AutoConfig
    n = AutoConfig.from_pretrained(name).num_hidden_layers
    per = -(-n // len(devices))
    m = {f"model.layers.{i}": devices[i // per] for i in range(n)}
    m.update({"model.embed_tokens": devices[0], "model.norm": devices[-1],
              "model.rotary_emb": devices[-1], "lm_head": devices[-1]})
    return m


def load_model(name, device):
    tok = AutoTokenizer.from_pretrained(name, padding_side="left")
    if device == "cuda":
        # T4 and P100 (Kaggle, free Colab) have no bfloat16
        # (is_bf16_supported() says yes on a T4, but there bf16 is emulated and several times slower)
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    else:
        dtype = torch.float16 if device == "mps" else torch.float32
    from transformers import AutoConfig
    # 0.5B and 1.5B tie lm_head to the embeddings, so a split map puts the embedding on the last card;
    # they fit on one 16 GB card anyway
    tied = getattr(AutoConfig.from_pretrained(name), "tie_word_embeddings", False)
    if device == "cuda" and torch.cuda.device_count() > 1 and not tied:
        # e.g. Kaggle's 2 x T4: a 7B model in fp16 does not fit on one 16 GB card.
        # "auto" filled GPU 0 to the top and the forward pass then ran out of memory, so the
        # blocks are split in half by hand, which leaves room for activations on both cards.
        import transformers.modeling_utils as mu
        mu.caching_allocator_warmup = lambda *a, **k: None   # its up-front block also ran out of memory
        model = AutoModelForCausalLM.from_pretrained(
            name, dtype=dtype, device_map=split_map(name, list(range(torch.cuda.device_count())))).eval()
    else:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()   # cuda = card 0
    return tok, model


def hook_layer(model, frac):
    layers = model.model.layers
    idx = min(len(layers) - 1, int(round(frac * len(layers))) - 1)
    hook = StateHook()
    layers[idx].register_forward_hook(hook)
    return hook, idx


def encode(tok, examples):
    texts = [tok.apply_chat_template([{"role": "user", "content": data.make_prompt(e)}],
                                     tokenize=False, add_generation_prompt=True) for e in examples]
    return tok(texts, return_tensors="pt", padding=True)


def gen_lengths(tok, new_tokens):
    """Number of generated tokens up to and including the first EOS."""
    eos = set([tok.eos_token_id] + ([tok.pad_token_id] if tok.pad_token_id is not None else []))
    lens = []
    for row in new_tokens.tolist():
        n = len(row)
        for i, t in enumerate(row):
            if t in eos:
                n = i + 1
                break
        lens.append(n)
    return lens


@torch.no_grad()
def run_batch(cfg, tok, model, hook, examples, device):
    enc = encode(tok, examples).to(device)
    plen = enc["input_ids"].shape[1]
    stats = LogitStats(plen)
    hook.steps, hook.active = [], True
    out = model.generate(**enc, max_new_tokens=cfg.max_new_tokens, do_sample=False,
                         temperature=None, top_p=None, top_k=None,
                         logits_processor=LogitsProcessorList([stats]),
                         pad_token_id=tok.pad_token_id)
    hook.active = False
    new = out[:, plen:]
    ent, margin, logp = stats.finish(out)
    states = torch.stack(hook.steps, 1) if hook.steps else None   # (B, T-1, d)
    lens = gen_lengths(tok, new)
    texts = tok.batch_decode(new, skip_special_tokens=True)
    n_prompt = enc["attention_mask"].sum(1).tolist()
    return texts, lens, states, ent, margin, logp, n_prompt


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def fit_pca(cfg, tok, model, hook, device, examples, max_states, out_path):
    from sklearn.decomposition import PCA
    rng = np.random.default_rng(cfg.seed)
    keep_p = 0.25
    pool = []
    for i in range(0, len(examples), cfg.batch_size):
        _, lens, states, *_ = run_batch(cfg, tok, model, hook, examples[i:i + cfg.batch_size], device)
        if states is None:
            continue
        for b, n in enumerate(lens):
            s = states[b, :max(0, n - 1)].float().cpu().numpy()
            pool.append(s[rng.random(len(s)) < keep_p])
        if sum(len(p) for p in pool) >= max_states:
            break
    x = np.concatenate(pool)[:max_states]
    pca = PCA(n_components=cfg.pca_dims, svd_solver="randomized", random_state=cfg.seed).fit(x)
    np.savez(out_path, mean=pca.mean_, components=pca.components_,
             explained=pca.explained_variance_ratio_, n_states=len(x))
    print(f"PCA on {len(x)} states, explained {pca.explained_variance_ratio_.sum():.3f} -> {out_path}")


def _feature_rows(cfg, batch, out, mean, comps, ckpts, width):
    """Features for one batch: dict ckpt -> (len(batch), width) array, plus the answer rows."""
    texts, lens, states, ent, margin, logp, n_prompt = out
    feats = {c: np.full((len(batch), width), np.nan) for c in ckpts}
    rows = []
    for b, ex in enumerate(batch):
        n = lens[b]
        st = states[b, :max(1, n - 1)].float().to(mean.device) if states is not None else None
        proj = ((st - mean) @ comps.T).cpu().numpy() if st is not None else None
        for c in ckpts:
            upto = n if c == "end" else c
            if c != "end" and n < c:
                continue          # finished before this checkpoint: no decision here
            m = max(1, min(upto - 1, len(proj)))
            feats[c][b] = np.concatenate([
                features.geometric(proj[:m]),
                features.effective_dim(st[:m]),
                features.logit_summary(ent[b, :upto], margin[b, :upto], logp[b, :upto]),
            ])
        rows.append({"id": ex["id"], "dataset": ex["dataset"], "n_prompt": n_prompt[b], "n_gen": n,
                     "truncated": n >= cfg.max_new_tokens,
                     "correct": bool(data.grade(ex, texts[b])), "output": texts[b]})
    return feats, rows


def trace(cfg, tok, model, hook, device, examples, pca_path, out_prefix):
    """Writes one small file per batch under <out_prefix>.parts/, so a run that is cut off
    (Kaggle and Colab sessions end without warning) restarts where it stopped. The parts are
    merged into <out_prefix>.features.npz and .small.jsonl once every example is done."""
    p = np.load(pca_path)
    mean = torch.tensor(p["mean"], device=device, dtype=torch.float32)
    comps = torch.tensor(p["components"], device=device, dtype=torch.float32)
    k = comps.shape[0]
    ckpts = list(cfg.checkpoints) + ["end"]
    names = features.geometric_names(k) + features.EFFDIM_NAMES + features.LOGIT_NAMES
    width = len(names)

    parts = out_prefix + ".parts"
    os.makedirs(parts, exist_ok=True)
    batches = [examples[i:i + cfg.batch_size] for i in range(0, len(examples), cfg.batch_size)]
    manifest = os.path.join(parts, "manifest.json")
    plan = [[e["id"] for e in b] for b in batches]
    if os.path.exists(manifest):
        with open(manifest) as f:
            if json.load(f) != plan:
                raise RuntimeError(f"{parts} was started with different questions or batch size. "
                                   "Delete the folder or use another --out-dir.")
    else:
        with open(manifest, "w") as f:
            json.dump(plan, f)
    todo = [j for j in range(len(batches)) if not os.path.exists(os.path.join(parts, f"{j:05d}.json"))]
    print(f"{len(batches) - len(todo)} of {len(batches)} batches already done", flush=True)

    t0 = time.time()
    for n_done, j in enumerate(todo, 1):
        batch = batches[j]
        out = run_batch(cfg, tok, model, hook, batch, device)
        feats, rows = _feature_rows(cfg, batch, out, mean, comps, ckpts, width)
        base = os.path.join(parts, f"{j:05d}")
        np.savez(base + ".npz", **{f"ckpt_{c}": feats[c] for c in ckpts})
        with open(base + ".tmp", "w") as f:          # the .json marks the batch as finished
            json.dump(rows, f)
        os.replace(base + ".tmp", base + ".json")
        rate = (time.time() - t0) / n_done
        print(f"batch {j + 1}/{len(batches)}  {rate:.1f}s/batch  ~{rate * (len(todo) - n_done) / 60:.0f} min left",
              flush=True)

    merge_parts(parts, len(batches), ckpts, names, out_prefix, [e["id"] for e in examples])


def merge_parts(parts, n_batches, ckpts, names, out_prefix, expected_ids):
    feats = {c: [] for c in ckpts}
    rows = []
    for j in range(n_batches):
        base = os.path.join(parts, f"{j:05d}")
        z = np.load(base + ".npz")
        for c in ckpts:
            feats[c].append(z[f"ckpt_{c}"])
        with open(base + ".json") as f:
            rows += json.load(f)
    if [r["id"] for r in rows] != expected_ids:
        raise RuntimeError(f"{parts} holds a different set of questions (was --n or --batch-size "
                           "changed?). Delete the folder or use another --out-dir.")
    np.savez(out_prefix + ".features.npz", names=np.array(names),
             ids=np.array([r["id"] for r in rows]),
             **{f"ckpt_{c}": np.concatenate(feats[c]) for c in ckpts})
    with open(out_prefix + ".small.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"merged {len(rows)} examples -> {out_prefix}.features.npz  accuracy "
          f"{np.mean([r['correct'] for r in rows]):.3f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["sample", "trace"])
    ap.add_argument("split", help="path to a split jsonl from make_splits.py")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--pca", default=None)
    ap.add_argument("--max-states", type=int, default=100_000)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-dir", default=None, help="e.g. /kaggle/working/runs or a Google Drive folder")
    ap.add_argument("--batch-size", type=int, default=None)
    args = ap.parse_args()

    cfg = SMOKE if args.smoke else RunConfig()
    if args.out_dir:
        cfg.out_dir = args.out_dir
    if args.batch_size:
        cfg.batch_size = args.batch_size
    os.makedirs(cfg.out_dir, exist_ok=True)
    device = pick_device()
    torch.manual_seed(cfg.seed)
    examples = read_jsonl(args.split)[:args.n]
    tok, model = load_model(cfg.small_model, device)
    hook, idx = hook_layer(model, cfg.layer_frac)
    print(f"{cfg.small_model} on {device}, reading block {idx}, {len(examples)} examples")

    name = os.path.splitext(os.path.basename(args.split))[0]
    tag = os.path.basename(os.path.dirname(args.split))
    pca_path = args.pca or os.path.join(cfg.out_dir, "pca.npz")
    if args.mode == "sample":
        fit_pca(cfg, tok, model, hook, device, examples, args.max_states, pca_path)
    else:
        trace(cfg, tok, model, hook, device, examples, pca_path,
              os.path.join(cfg.out_dir, f"{tag}_{name}"))


if __name__ == "__main__":
    main()
