"""Tests of the midflight package: a tiny random model and a made-up probe, so nothing is downloaded.
The probe's decisions mean nothing here; the tests check the plumbing."""
import json

import joblib
import numpy as np
import pytest
import torch
from sklearn.linear_model import LogisticRegression

from midflight import Probe, Router
from midflight import features
from midflight.calibrate import calibrate, grade
from midflight.router import load_probe

HIDDEN = 32


class TinyTokenizer:
    eos_token_id = 1
    unk_token_id = None

    def convert_tokens_to_ids(self, t):
        return 2 if t == "<|im_end|>" else None

    def apply_chat_template(self, msgs, add_generation_prompt=True, tokenize=False):
        return " ".join(m["content"] for m in msgs)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [3 + (ord(c) % 90) for c in text][:64] or [3]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(65 + (i % 26)) for i in ids if i not in (1, 2))


def tiny_model():
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=100, hidden_size=HIDDEN, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512)
    m = Qwen2ForCausalLM(cfg).eval()
    m.generation_config.eos_token_id = 1
    return m


def make_probe(path, tau=0.5, k=4):
    rng = np.random.default_rng(0)
    names = features.geometric_names(k) + features.EFFDIM_NAMES + features.LOGIT_NAMES
    cols = list(range(len(features.geometric_names(k)) + len(features.EFFDIM_NAMES)))
    models = {}
    for c in ["32", "64", "128", "256", "end"]:
        X = rng.normal(size=(40, len(cols)))
        models[c] = LogisticRegression().fit(X, np.arange(40) % 2)
    q, _ = np.linalg.qr(rng.normal(size=(HIDDEN, k)))
    bundle = {"small_model": "tiny", "layer_frac": 0.75, "pca_mean": np.zeros(HIDDEN),
              "pca_components": q.T, "feature_names": names, "columns": cols, "group": "geom",
              "checkpoints": ["32", "64", "128", "256", "end"], "models": models,
              "thresholds": {0.05: tau}, "dataset": "test"}
    joblib.dump(bundle, path)
    return path


class FakeLarge:
    def __init__(self):
        self.calls = 0

    def __call__(self, messages, max_tokens=None):
        self.calls += 1
        return "large answer", {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7}


def router(tmp_path, tau, **kw):
    probe = Probe.load(make_probe(tmp_path / "p.joblib", tau))
    return Router(tiny_model(), TinyTokenizer(), probe, max_new_tokens=40, **kw)


def test_builtin_probes_load():
    for name in ("qwen2.5-7b-math", "qwen2.5-7b-mmlu-pro"):
        p, template = load_probe(name)
        assert p.comps.shape[1] == 3584 and "{question}" in template


def test_small_route_when_threshold_is_high(tmp_path):
    large = FakeLarge()
    r = router(tmp_path, tau=1.01, large=large)       # never flags
    res = r.generate("hello")
    assert res.route == "small" and large.calls == 0 and res.small_tokens > 0


def test_forward_when_threshold_is_low(tmp_path):
    large = FakeLarge()
    r = router(tmp_path, tau=-1.0, large=large)       # always flags at the first checkpoint
    res = r.generate("hello")
    assert res.route == "large" and res.text == "large answer" and large.calls == 1
    assert res.checkpoint in ("32", "end")


def test_flag_mode(tmp_path):
    r = router(tmp_path, tau=-1.0, on_flag="flag", flag_message="held")
    res = r.generate("hello")
    assert res.route == "flagged" and res.text == "held"


def test_wrong_width_is_refused(tmp_path):
    probe = Probe.load(make_probe(tmp_path / "p.joblib"))
    probe.comps = np.zeros((4, HIDDEN + 1))
    with pytest.raises(ValueError, match="wide"):
        Router(tiny_model(), TinyTokenizer(), probe, on_flag="flag")


def test_unknown_alpha_is_refused(tmp_path):
    with pytest.raises(ValueError, match="calibrate"):
        router(tmp_path, tau=0.5, alpha=0.2, on_flag="flag")


def test_calibrate_writes_thresholds(tmp_path):
    rng = np.random.default_rng(1)
    rows = []
    for i in range(500):
        correct = bool(rng.random() < 0.7)
        p = float(np.clip(rng.normal(0.3 if correct else 0.7, 0.15), 0, 1))
        rows.append({"id": i, "probs": {"32": p, "end": p}, "correct": correct})
    scored = tmp_path / "scored.jsonl"
    scored.write_text("\n".join(json.dumps(r) for r in rows))
    out = tmp_path / "cal.joblib"
    rep = calibrate(joblib.load(make_probe(tmp_path / "p.joblib")), scored, [0.05, 0.1], out)
    b = joblib.load(out)
    assert set(b["thresholds"]) >= {0.05, 0.1}
    assert rep["by_alpha"]["0.05"]["unflagged_wrong_on_this_set"] <= 0.05 + 1e-9


def test_grader():
    assert grade("so the answer is \\boxed{\\dfrac{1}{2}}.", "\\frac{1}{2}", "boxed")
    assert not grade("no box here", "2", "boxed")


def test_server(tmp_path):
    pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from midflight.server import create_app
    r = router(tmp_path, tau=-1.0, large=FakeLarge())
    c = TestClient(create_app(r, api_key="k"))
    assert c.get("/healthz").json() == {"status": "ok"}
    assert c.get("/readyz").status_code == 200
    body = {"model": "midflight", "messages": [{"role": "user", "content": "hi"}]}
    assert c.post("/v1/chat/completions", json=body).status_code == 401
    resp = c.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer k"})
    assert resp.status_code == 200
    j = resp.json()
    assert j["choices"][0]["message"]["content"] == "large answer"
    assert j["midflight"]["route"] == "large" and resp.headers["x-midflight-route"] == "large"
    assert c.post("/v1/chat/completions", json={**body, "stream": True},
                  headers={"Authorization": "Bearer k"}).status_code == 400
    assert 'route="large"} 1' in c.get("/metrics").text
