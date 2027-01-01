"""The router: runs the small model token by token, asks the probe at each checkpoint whether the
answer is likely to be wrong, and hands flagged requests to the large model (or flags them)."""
import os
import time
from dataclasses import dataclass, field
from importlib import resources

import numpy as np
import torch

from .fallback import FallbackError
from .runtime import Probe

MATH_TEMPLATE = ("Solve the problem. Reason step by step, then put the final answer in \\boxed{{}}.\n\n"
                 "Problem: {question}")
MCQ_TEMPLATE = ("Answer the multiple-choice question. Think step by step, then finish with "
                "\"The answer is (X)\" where X is the letter of your choice.\n\n{question}")

# Probes shipped with the package. Each was trained and calibrated for one small model, on one kind
# of request, with one prompt. For your own traffic, calibrate (midflight collect / calibrate).
BUILTIN_PROBES = {
    "qwen2.5-7b-math": {"file": "qwen2.5-7b-math.joblib", "template": MATH_TEMPLATE,
                        "about": "Qwen2.5-7B-Instruct, math word problems (MATH)"},
    "qwen2.5-7b-mmlu-pro": {"file": "qwen2.5-7b-mmlu-pro.joblib", "template": MCQ_TEMPLATE,
                            "about": "Qwen2.5-7B-Instruct, multiple-choice knowledge questions (MMLU-Pro)"},
}


def load_probe(name_or_path):
    """A built-in probe name or a path to a probe.joblib file. Returns (Probe, default template)."""
    if name_or_path in BUILTIN_PROBES:
        spec = BUILTIN_PROBES[name_or_path]
        path = resources.files("midflight").joinpath("probes", spec["file"])
        with resources.as_file(path) as p:
            probe = Probe.load(str(p))
        return probe, spec["template"]
    if not os.path.exists(name_or_path):
        raise FileNotFoundError(f"no built-in probe or file called {name_or_path!r}; "
                                f"built-in probes: {', '.join(BUILTIN_PROBES)}")
    probe = Probe.load(name_or_path)
    return probe, probe.b.get("template")


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@dataclass
class Result:
    text: str
    route: str                      # "small", "large" or "flagged"
    small_tokens: int               # tokens the small model wrote
    checkpoint: str = None          # where the probe flagged the answer ("32", ..., "end")
    score: float = None             # predicted chance the small model's answer is wrong
    large_usage: dict = field(default_factory=dict)
    seconds: float = 0.0
    prompt_tokens: int = 0


class Router:
    """Serve requests with a small model and switch to a large model when an answer looks wrong.

    model, tokenizer: a Hugging Face causal LM and its tokenizer (the small model the probe was
    trained for). probe: a Probe. large: a callable (messages, max_tokens) -> (text, usage), such as
    OpenAICompatible, or None. on_flag: "forward" sends flagged requests to `large`; "flag" returns
    them with route "flagged" so your code can send them to a person or a fallback.
    """

    def __init__(self, model, tokenizer, probe, alpha=0.05, large=None, on_flag="forward",
                 template=None, max_new_tokens=1024, flag_message=None):
        if on_flag not in ("forward", "flag"):
            raise ValueError("on_flag must be 'forward' or 'flag'")
        if on_flag == "forward" and large is None:
            raise ValueError("on_flag='forward' needs a large model (large=OpenAICompatible(...))")
        self.model, self.tok, self.probe = model, tokenizer, probe
        self.alpha = self._check_alpha(alpha)
        self.large, self.on_flag = large, on_flag
        self.template = template
        self.max_new_tokens = max_new_tokens
        self.flag_message = flag_message or "This request needs review before it can be answered."
        self._check_width()
        self.rec = probe.attach(model)
        self.device = next(model.parameters()).device
        eos = set()
        for x in (tokenizer.eos_token_id, getattr(getattr(model, "generation_config", None), "eos_token_id", None)):
            if isinstance(x, int):
                eos.add(x)
            elif x:
                eos.update(x)
        im_end = tokenizer.convert_tokens_to_ids("<|im_end|>") if hasattr(tokenizer, "convert_tokens_to_ids") else None
        if isinstance(im_end, int) and im_end != getattr(tokenizer, "unk_token_id", None):
            eos.add(im_end)
        self.eos = eos

    @classmethod
    def from_pretrained(cls, small_model=None, probe="qwen2.5-7b-math", device=None, dtype=None, **kw):
        """Load the small model from the Hugging Face Hub (or a local folder) and a probe."""
        from transformers import AutoModelForCausalLM, AutoTokenizer
        p, template = load_probe(probe)
        small_model = small_model or p.b.get("small_model")
        device = device or pick_device()
        if dtype is None:
            dtype = {"cuda": torch.bfloat16, "mps": torch.float16}.get(device, torch.float32)
        tok = AutoTokenizer.from_pretrained(small_model)
        model = AutoModelForCausalLM.from_pretrained(small_model, dtype=dtype).to(device).eval()
        kw.setdefault("template", template)
        return cls(model, tok, p, **kw)

    def _check_alpha(self, alpha):
        th = self.probe.b["thresholds"]
        for a in th:
            if abs(float(a) - float(alpha)) < 1e-9:
                return a
        raise ValueError(f"this probe is calibrated for error limits {sorted(map(float, th))}; "
                         f"run `midflight calibrate` to add {alpha}")

    def _check_width(self):
        width = self.probe.comps.shape[1]
        hidden = getattr(self.model.config, "hidden_size", width)
        if hidden != width:
            raise ValueError(f"the probe reads {width}-wide hidden states but this model's are {hidden}; "
                             f"the probe was trained for {self.probe.b.get('small_model')}")

    def _prompt_ids(self, messages):
        msgs = [dict(m) for m in messages]
        if self.template:
            for m in reversed(msgs):
                if m.get("role") == "user":
                    m["content"] = self.template.format(question=m["content"])
                    break
        text = self.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return self.tok(text, add_special_tokens=False)["input_ids"]

    @torch.no_grad()
    def run_small(self, messages, max_new_tokens=None, stop_on_flag=True):
        """Run the small model. Returns (token ids, {checkpoint: probability}, flagged checkpoint or None)."""
        max_new = max_new_tokens or self.max_new_tokens
        rec, probe = self.rec, self.probe
        tau = probe.b["thresholds"][self.alpha]
        rec.states.clear()
        rec._last = None
        ids = self._prompt_ids(messages)
        self.last_prompt_tokens = len(ids)
        gen, ent, margin, logp, probs = [], [], [], [], {}
        flagged = None
        out = self.model(input_ids=torch.tensor([ids], device=self.device), use_cache=True)
        while True:
            lp = torch.log_softmax(out.logits[0, -1].float(), -1)
            top2 = lp.topk(2).values
            t = int(lp.argmax())
            ent.append(float(-(lp.exp() * lp).sum()))
            margin.append(float(top2[0] - top2[1]))
            logp.append(float(lp[t]))
            gen.append(t)
            finished = t in self.eos or len(gen) >= max_new
            ck = probe.checkpoint_for(len(gen), finished)
            if ck is not None and rec.states:
                p = probe.error_prob(rec.states, ck, ent=np.array(ent), margin=np.array(margin), logp=np.array(logp))
                probs[ck] = p
                if flagged is None and p >= tau:
                    flagged = ck
                    if stop_on_flag:
                        break
            if finished:
                break
            out = self.model(input_ids=torch.tensor([[t]], device=self.device),
                             past_key_values=out.past_key_values, use_cache=True)
            rec.record()
        return gen, probs, flagged

    def generate(self, messages, max_new_tokens=None):
        """Answer a chat request. messages: [{"role": "user", "content": "..."}, ...]."""
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        t0 = time.perf_counter()
        gen, probs, flagged = self.run_small(messages, max_new_tokens)
        if flagged is None:
            text = self.tok.decode(gen, skip_special_tokens=True)
            score = probs.get("end", max(probs.values()) if probs else None)
            return Result(text, "small", len(gen), None, score, seconds=time.perf_counter() - t0,
                          prompt_tokens=self.last_prompt_tokens)
        score = probs[flagged]
        if self.on_flag == "flag":
            return Result(self.flag_message, "flagged", len(gen), flagged, score,
                          seconds=time.perf_counter() - t0)
        try:
            text, usage = self.large(messages, max_new_tokens)
        except FallbackError:
            raise
        return Result(text, "large", len(gen), flagged, score, usage, time.perf_counter() - t0)
