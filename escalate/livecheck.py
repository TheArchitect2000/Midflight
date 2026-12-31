"""Runs the product probe (product/trajescalate/runtime.py) inside a real token-by-token generation
loop and compares it with the offline numbers.

For each question the small model decodes greedily with a KV cache, one token per step, with the
runtime's hook on the probe block. At every checkpoint the probe is called the way a serving loop
would call it (Probe.error_prob and Probe.should_escalate). The answers are not cut short, so every
checkpoint can be compared with the probabilities computed from the stored features (live/ref.json,
built from the vLLM answers and the teacher-forced pass).

Reported per dataset and feature group:
  - how many questions produced exactly the vLLM tokens (fp16 greedy decoding can drift),
  - |live - offline| error probability at checkpoints where the tokens so far are identical,
  - agreement of the escalate / continue decision at alpha 0.05,
  - time per generated token, and time spent in the probe per checkpoint.

Usage: python -m escalate.livecheck live/ --n 50 --out runs/livecheck.json
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from .config import RunConfig
from .trace import load_model, pick_device

GROUPS = ("geom", "logit", "both")


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def run_one(model, rec, probes, prompt_ids, max_new, eos_ids):
    """Greedy decoding of one question. Returns the tokens, the probe outputs at each checkpoint and timings."""
    first = next(model.parameters()).device
    rec.states.clear()
    rec._last = None
    ent, margin, logp, gen = [], [], [], []
    checks = {}
    t_probe = 0.0
    _sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=torch.tensor([prompt_ids], device=first), use_cache=True)
        # the prefill step leaves the last prompt token in the hook; it is not one of the answer's states
        while True:
            lp = torch.log_softmax(out.logits[0, -1].float(), -1)
            top2 = lp.topk(2).values
            tok = int(lp.argmax())
            ent.append(float(-(lp.exp() * lp).sum()))
            margin.append(float(top2[0] - top2[1]))
            logp.append(float(lp[tok]))
            gen.append(tok)
            n = len(gen)
            finished = tok in eos_ids or n >= max_new
            any_probe = next(iter(probes.values()))
            ck = any_probe.checkpoint_for(n, finished)
            if ck is not None:
                tp = time.perf_counter()
                stats = dict(ent=np.array(ent), margin=np.array(margin), logp=np.array(logp))
                checks[ck] = {g: {"prob": p.error_prob(rec.states, ck, **stats),
                                  "escalate": p.should_escalate(rec.states, alpha=0.05, finished=finished, **stats)}
                              for g, p in probes.items()}
                t_probe += time.perf_counter() - tp
            if finished:
                break
            out = model(input_ids=torch.tensor([[tok]], device=first),
                        past_key_values=out.past_key_values, use_cache=True)
            rec.record()      # state of the token just fed in
    _sync()
    total = time.perf_counter() - t0
    return gen, checks, total, t_probe


def common_prefix(a, b):
    k = 0
    for x, y in zip(a, b):
        if x != y:
            break
        k += 1
    return k


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("live_dir")
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    sys.path.insert(0, args.live_dir)
    from trajescalate.runtime import Probe

    cfg = RunConfig()
    ref = json.load(open(os.path.join(args.live_dir, "ref.json")))
    tok, model = load_model(cfg.small_model, pick_device())
    eos_ids = {tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")}

    report = {}
    for ds, items in ref.items():
        probes = {g: Probe.load(os.path.join(args.live_dir, f"{ds}_{g}", "probe.joblib")) for g in GROUPS}
        # one hook is enough: every probe of a dataset reads the same block
        layers = model.model.layers
        for l in layers:
            l._forward_hooks.clear()
        rec = probes["geom"].attach(model)
        rows = []
        for i, e in enumerate(items[:args.n]):
            gen, checks, total, t_probe = run_one(model, rec, probes, e["prompt_ids"], cfg.max_new_tokens, eos_ids)
            rows.append({"id": e["id"], "n_live": len(gen), "n_ref": len(e["gen_ids"]),
                         "same_tokens": gen == e["gen_ids"], "prefix": common_prefix(gen, e["gen_ids"]),
                         "checks": checks, "seconds": total, "probe_seconds": t_probe})
            print(f"{ds} {i + 1}/{args.n}  tokens {len(gen)}  same={gen == e['gen_ids']}  "
                  f"{total / len(gen) * 1000:.0f} ms/token  probe {t_probe * 1000:.0f} ms", flush=True)

        summ = {"questions": len(rows), "identical_answers": sum(r["same_tokens"] for r in rows)}
        for g in GROUPS:
            tau = probes[g].b["thresholds"][0.05]
            diffs, agree, total_dec = [], 0, 0
            for r, e in zip(rows, items):
                for ck, v in r["checks"].items():
                    off = e["prob"][g].get(ck)
                    upto = r["n_ref"] if ck == "end" else int(ck)
                    if off is None or r["prefix"] < upto or (ck == "end" and not r["same_tokens"]):
                        continue      # the live answer differs before this checkpoint
                    diffs.append(abs(v[g]["prob"] - off))
                    agree += v[g]["escalate"] == (off >= tau)
                    total_dec += 1
            d = np.array(diffs) if diffs else np.array([np.nan])
            summ[g] = {"compared_checkpoints": total_dec, "max_abs_diff": float(d.max()),
                       "mean_abs_diff": float(d.mean()), "decision_agreement": agree / max(1, total_dec)}
        n_tok = sum(r["n_live"] for r in rows)
        n_ck = sum(len(r["checks"]) for r in rows)
        summ["ms_per_token"] = 1000 * sum(r["seconds"] - r["probe_seconds"] for r in rows) / n_tok
        summ["probe_ms_per_checkpoint_all_three_groups"] = 1000 * sum(r["probe_seconds"] for r in rows) / n_ck
        summ["probe_share_of_time"] = sum(r["probe_seconds"] for r in rows) / sum(r["seconds"] for r in rows)
        report[ds] = {"summary": summ, "rows": rows}
        print(ds, json.dumps(summ, indent=1), flush=True)

    # cost of the hook itself: the first 10 MATH questions again with no hook
    for l in model.model.layers:
        l._forward_hooks.clear()
    items = ref["math"][:10]
    t_hook = sum(r["seconds"] - r["probe_seconds"] for r in report["math"]["rows"][:10])
    n_hook = sum(r["n_live"] for r in report["math"]["rows"][:10])
    t_plain, n_plain = 0.0, 0
    for e in items:
        gen, total = _plain(model, e["prompt_ids"], cfg.max_new_tokens, eos_ids)
        t_plain += total
        n_plain += len(gen)
    report["hook_overhead"] = {"ms_per_token_with_hook": 1000 * t_hook / n_hook,
                               "ms_per_token_without_hook": 1000 * t_plain / n_plain}
    print(json.dumps(report["hook_overhead"]), flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)


def _plain(model, prompt_ids, max_new, eos_ids):
    first = next(model.parameters()).device
    gen = []
    _sync()
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model(input_ids=torch.tensor([prompt_ids], device=first), use_cache=True)
        while True:
            lp = torch.log_softmax(out.logits[0, -1].float(), -1)
            tok = int(lp.argmax())
            gen.append(tok)
            if tok in eos_ids or len(gen) >= max_new:
                break
            out = model(input_ids=torch.tensor([[tok]], device=first),
                        past_key_values=out.past_key_values, use_cache=True)
    _sync()
    return gen, time.perf_counter() - t0


if __name__ == "__main__":
    main()
