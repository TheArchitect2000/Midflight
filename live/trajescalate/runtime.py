"""Decide, while the small model is still writing, whether to hand the question to the large model.

Usage with Hugging Face transformers (the small model must be the one the probe was trained on):

    probe = Probe.load("product/math_geom/probe.joblib")
    hook = probe.attach(model)            # forward hook on the block the probe reads
    ... generate token by token; after each step call hook.record() ...
    if probe.should_escalate(hook.states, alpha=0.05, logits_stats=None):
        send the original question to the large model

The probe is checked only at its checkpoints (32, 64, 128, 256 generated tokens, and the end).
Between checkpoints should_escalate() returns False.
"""
import joblib
import numpy as np
import torch

from . import features


class StateRecorder:
    """Keeps the hidden state of each generated token at one decoder block."""

    def __init__(self):
        self.states = []
        self._last = None

    def __call__(self, module, inp, out):
        h = out[0] if isinstance(out, tuple) else out
        self._last = h[0, -1].detach().float().cpu()

    def record(self):
        if self._last is not None:
            self.states.append(self._last)


class Probe:
    def __init__(self, bundle):
        self.b = bundle
        self.mean = np.asarray(bundle["pca_mean"])
        self.comps = np.asarray(bundle["pca_components"])

    @classmethod
    def load(cls, path):
        return cls(joblib.load(path))

    def attach(self, model):
        layers = model.model.layers
        idx = min(len(layers) - 1, int(round(self.b["layer_frac"] * len(layers))) - 1)
        rec = StateRecorder()
        layers[idx].register_forward_hook(rec)
        return rec

    def checkpoint_for(self, n_tokens, finished):
        if finished:
            return "end"
        name = str(n_tokens)
        return name if name in self.b["checkpoints"] else None

    def error_prob(self, states, ckpt, ent=None, margin=None, logp=None):
        """Predicted chance that the small model's final answer is wrong."""
        st = torch.stack(states) if isinstance(states, list) else torch.as_tensor(states)
        proj = (st.numpy() - self.mean) @ self.comps.T
        logit = (features.logit_summary(ent, margin, logp) if ent is not None
                 else np.full(len(features.LOGIT_NAMES), np.nan))
        x = np.concatenate([features.geometric(proj), features.effective_dim(st), logit])
        x = x[self.b["columns"]]
        if np.isnan(x).any():
            raise ValueError("this probe needs logit statistics; pass ent, margin and logp")
        return float(self.b["models"][ckpt].predict_proba(x[None])[0, 1])

    def should_escalate(self, states, alpha=0.05, finished=False, **logit_stats):
        # states holds one entry per generated token except the last (see trace.py)
        ckpt = self.checkpoint_for(len(states) + 1, finished)
        if ckpt is None:
            return False
        tau = self.b["thresholds"][alpha]
        return self.error_prob(states, ckpt, **logit_stats) >= tau
