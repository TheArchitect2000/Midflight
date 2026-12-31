"""Tests for the exact law, the baselines, the ablations and the prompt-state pass (no downloads)."""
import json
import math
import os

import numpy as np
import pytest

from escalate import ablate, baselines, crc, exact, features, verbal, weights


# ---------- exact law ----------

def test_threshold_is_the_jth_smallest_wrong_score():
    rng = np.random.default_rng(3)
    for n, alpha in ((200, 0.05), (2498, 0.05), (999, 0.01)):
        wrong, score = rng.random(n) < 0.4, rng.random(n)
        j = exact.order_index(n, alpha)
        assert crc.choose_tau(score, wrong, alpha) == np.sort(score[wrong])[j - 1]


def test_exact_law_matches_simulation():
    s = exact.simulate(n=400, n_test=300, alpha=0.05, error_rate=0.3, reps=4000, seed=1)
    assert abs(s["mean_simulated"] - s["mean_exact"]) < 0.001
    assert abs(s["above_alpha_simulated"] - s["above_alpha_exact"]) < 0.03
    assert np.allclose(s["quantiles_simulated"], s["quantiles_exact"], atol=0.004)


def test_mean_risk_is_below_alpha_and_tight():
    for n in (100, 2498, 3000):
        for alpha in (0.01, 0.05, 0.1):
            if exact.order_index(n, alpha) >= 1:
                mean = exact.risk_law(n, alpha).mean()
                assert alpha - 1 / (n + 1) < mean <= alpha


def test_floor_and_uninformed_rate():
    rng = np.random.default_rng(0)
    n, pi = 200_000, 0.3
    wrong = rng.random(n) < pi
    oracle, noise = wrong + rng.random(n) * 0.5, rng.random(n)
    for score, limit in ((oracle, exact.escalation_floor), (noise, exact.uninformed_rate)):
        tau = crc.choose_tau(score[: n // 2], wrong[: n // 2], 0.05)
        esc, risk = np.mean(score[n // 2:] >= tau), crc.unrescued_rate(score[n // 2:], wrong[n // 2:], tau)
        assert abs(esc - limit(wrong[n // 2:].mean(), risk)) < 0.01


def test_detection_recovers_the_rates():
    rng = np.random.default_rng(5)
    wrong, esc = rng.random(5000) < 0.3, rng.random(5000) < 0.4
    caught, false_esc = exact.detection(wrong.mean(), esc.mean(), np.mean(wrong & ~esc))
    assert caught == pytest.approx(esc[wrong].mean()) and false_esc == pytest.approx(esc[~wrong].mean())


# ---------- baselines and ablations on a small synthetic run ----------

@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    """A run in the format of trace.py: the first state carries signal, the end carries more."""
    root = tmp_path_factory.mktemp("run")
    rng = np.random.default_rng(7)
    names = features.geometric_names(15) + features.EFFDIM_NAMES + features.LOGIT_NAMES
    first = [names.index(f"first_{i}") for i in range(3)]
    os.makedirs(root / "splits" / "toy")
    np.savez(root / "pca.npz", mean=np.zeros(32), components=np.eye(15, 32))
    for split, n in (("train", 300), ("dev", 150), ("cal", 300), ("test", 200)):
        wrong, n_gen = rng.random(n) < 0.35, rng.integers(20, 400, n)
        rows = [{"id": f"{split}-{i}", "correct": bool(~wrong[i]), "n_gen": int(n_gen[i]), "n_prompt": 50,
                 "truncated": False, "output": "x"} for i in range(n)]
        feats = {}
        for c in ("32", "64", "end"):
            X = rng.normal(size=(n, len(names)))
            X[:, first] += 1.2 * wrong[:, None]
            X[:, names.index("ent_mean")] += (2.0 if c == "end" else 0.3) * wrong
            if c != "end":
                X[n_gen < int(c)] = np.nan
            feats[f"ckpt_{c}"] = X
        np.savez(root / f"toy_{split}.features.npz", names=np.array(names), ids=np.array([r["id"] for r in rows]), **feats)
        states = rng.normal(size=(n, 32)).astype(np.float16)
        states[:, :3] += wrong[:, None].astype(np.float16)
        order = rng.permutation(n)                      # the loader must put them back in the split's order
        np.savez(root / f"toy_{split}.prompt.npz", states=states[order], ids=np.array([rows[i]["id"] for i in order]))
        for suffix, content in (("small", rows),
                                ("large", [{"id": r["id"], "correct": True, "n_out": 300} for r in rows]),
                                ("verbal", [{"id": r["id"], "p_yes": float(0.3 + 0.4 * r["correct"] + 0.2 * rng.random())}
                                            for r in rows])):
            with open(root / f"toy_{split}.{suffix}.jsonl", "w") as f:
                f.writelines(json.dumps(r) + "\n" for r in content)
        with open(root / "splits" / "toy" / f"{split}.jsonl", "w") as f:
            f.writelines(json.dumps({"id": r["id"], "question": ("prove the hard lemma" if w else "add two small numbers")
                                     + f" case {i % 7}"}) + "\n" for i, (r, w) in enumerate(zip(rows, wrong)))
    return root


@pytest.fixture(scope="module")
def run(run_dir):
    return baselines.Run(str(run_dir), "toy", str(run_dir / "splits"))


@pytest.mark.parametrize("kind", baselines.ROWS)
def test_every_baseline_keeps_the_risk_near_alpha(run, kind):
    P, ckpts, au = baselines.scores(run, kind)
    assert P["cal"].shape == (300, len(ckpts)) and P["test"].shape == (200, len(ckpts)) and set(au) == set(ckpts)
    tau, first = baselines.rule(P, ckpts, run, 0.10)
    # the exact law puts 99.9% of the test rates below this bound
    assert np.mean(run.wrong["test"] & (first < 0)) <= exact.test_count_law(300, 200, 0.10).ppf(0.999) / 200


def test_prompt_states_are_matched_by_id(run):
    a = baselines.scores(run, "prompt15")[2]["0"]
    assert a > 0.75            # would be near 0.5 if states and labels were out of step


def test_decision_before_generation_costs_no_small_tokens(run):
    P, ckpts, _ = baselines.scores(run, "prompt")
    first = np.zeros(200, dtype=int)
    used = baselines.compute_used(run, first, ckpts, np.full(200, 300), 1.0, 4.0)
    assert np.all(used == 1200)


def test_paired_bootstrap_of_identical_rules_is_zero():
    a = np.arange(50) % 2
    assert baselines.paired_bootstrap(a, a, np.ones(50), draws=50) == [0.0, 0.0, 0.0]


def test_first_state_columns_partition_the_geometry():
    names = features.geometric_names(15) + features.EFFDIM_NAMES + features.LOGIT_NAMES
    first, rest = (set(baselines.feature_columns(names, k)) for k in ("first", "nofirst"))
    assert len(first) == 15 and not first & rest and first | rest == set(baselines.feature_columns(names, "geom"))


def test_pca_columns():
    names = features.geometric_names(15) + features.EFFDIM_NAMES + features.LOGIT_NAMES
    assert ablate.pca_columns(names, 15) == baselines.feature_columns(names, "geom")
    assert len(ablate.pca_columns(names, 5)) == 5 * 5 + 3 + 3


def test_ablations_run(run):
    large = (np.ones(200, bool), np.full(200, 300))
    out = ablate.by_checkpoints(run, large, (0.10,), (7.6, 32.8))
    assert out["end"]["0.1"]["escalated_before_end"] == 0 and out["32"]["0.1"]["small_tokens_before_escalation"] == 32
    t = ablate.transfer(run, run, large, (0.10,), (7.6, 32.8))["0.1"]
    assert t["source_threshold"] == t["recalibrated"]       # same dataset, same threshold


def test_main_writes_a_report(run_dir, monkeypatch, capsys):
    out = run_dir / "report.json"
    monkeypatch.setattr("sys.argv", ["baselines", str(run_dir), "toy", "--splits", str(run_dir / "splits"),
                                     "--rows", "logit,geom,text", "--out", str(out)])
    monkeypatch.setattr(baselines, "paired_bootstrap", lambda a, b, d: [0.0, 0.0, 0.0])
    baselines.main()
    rep = json.load(open(out))
    assert list(rep) == ["geom", "logit", "text"] and "compute_minus_geom" in rep["text"]["by_alpha"]["0.05"]


# ---------- prompt states, verbal confidence, weights ----------

def test_prompt_states_match_the_hook_of_the_full_model():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from escalate.prompt_states import last_states, probe_block
    cfg = transformers.Qwen2Config(vocab_size=60, hidden_size=16, intermediate_size=32, num_hidden_layers=8,
                                   num_attention_heads=2, num_key_value_heads=1)
    torch.manual_seed(0)
    full = transformers.Qwen2ForCausalLM(cfg).eval()
    b = probe_block(8, 0.75)
    assert b == 5
    seen = {}
    full.model.layers[b].register_forward_hook(lambda m, i, o: seen.update(h=o[0] if isinstance(o, tuple) else o))
    low = transformers.Qwen2ForCausalLM(cfg).model.eval()
    low.load_state_dict(full.model.state_dict())
    low.layers, low.norm = low.layers[:b + 1], torch.nn.Identity()
    prompts = [[5, 9, 2], [7, 1, 3, 3, 8, 12], [4]]
    got = last_states(low, prompts, pad_id=0, device="cpu", batch_tokens=12)
    for p, g in zip(prompts, got):
        with torch.no_grad():
            full(input_ids=torch.tensor([p]))
        want = seen["h"][0, -1] if seen["h"].dim() == 3 else seen["h"][-1]
        assert np.allclose(g, want.numpy(), atol=2e-3)


def test_p_yes():
    assert verbal.p_yes({"Yes": math.log(0.6), " no": math.log(0.2), "Maybe": math.log(0.1)}) == pytest.approx(0.75)
    assert verbal.p_yes({"Maybe": -0.1}) == 0.5


def test_verbal_prompt_contains_question_and_answer():
    p = verbal.verbal_prompt({"dataset": "math", "question": "What is 1+1?"}, " \\boxed{2} ")
    assert "What is 1+1?" in p and "\\boxed{2}" in p and p.endswith("Yes or No.")


def test_weight_blocks_cover_every_feature():
    names = features.geometric_names(15) + features.EFFDIM_NAMES + features.LOGIT_NAMES
    count = {b: sum(weights.block_of(n) == b for n in names) for b in weights.BLOCKS}
    assert count == {"first": 15, "mean_pos": 15, "last": 15, "disp": 15, "mean_vel": 15, "speed": 3, "effdim": 3, "logit": 5}
