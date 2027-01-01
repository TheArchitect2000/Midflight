"""Midflight quickstart: run a small model token by token and hand a question to the large model
the moment the probe says the answer is likely to be wrong.

Uses the probe shipped in live/math_geom (trained and calibrated for Qwen2.5-7B-Instruct on math
questions). For your own model pair and traffic, train and calibrate your own probe (docs/calibrate.md).

    pip install -e .
    python examples/quickstart.py "What is 17 * 23?"

Needs about 16 GB of GPU or Apple-silicon memory for the 7B model in fp16.
"""
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from midflight import Probe

SMALL = "Qwen/Qwen2.5-7B-Instruct"
PROBE = "live/math_geom/probe.joblib"
ALPHA = 0.05            # the error limit this probe was calibrated for
MAX_NEW = 1024


def ask_large_model(question):
    """Replace with a call to your large model (self-hosted or an API)."""
    return "[sent to the large model]"


def answer(question, model, tok, probe, rec):
    device = next(model.parameters()).device
    # the shipped math probe was trained on this prompt; keep it, or calibrate your own probe
    prompt = "Solve the problem. Reason step by step, then put the final answer in \\boxed{}.\n\nProblem: " + question
    text = tok.apply_chat_template([{"role": "user", "content": prompt}], add_generation_prompt=True, tokenize=False)
    ids = tok(text, add_special_tokens=False)["input_ids"]
    eos = {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}
    rec.states.clear()
    rec._last = None
    gen = []
    with torch.no_grad():
        out = model(input_ids=torch.tensor([ids], device=device), use_cache=True)
        while True:
            t = int(out.logits[0, -1].argmax())
            gen.append(t)
            finished = t in eos or len(gen) >= MAX_NEW
            if probe.should_escalate(rec.states, alpha=ALPHA, finished=finished):
                return "large", len(gen), ask_large_model(question)
            if finished:
                return "small", len(gen), tok.decode(gen, skip_special_tokens=True)
            out = model(input_ids=torch.tensor([[t]], device=device),
                        past_key_values=out.past_key_values, use_cache=True)
            rec.record()


def main():
    question = sys.argv[1] if len(sys.argv) > 1 else "What is 17 * 23?"
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(SMALL)
    model = AutoModelForCausalLM.from_pretrained(SMALL, torch_dtype=torch.float16).to(device).eval()
    probe = Probe.load(PROBE)
    rec = probe.attach(model)
    who, n, text = answer(question, model, tok, probe, rec)
    print(f"answered by the {who} model after {n} small-model tokens")
    print(text)


if __name__ == "__main__":
    main()
