import numpy as np
import torch

from escalate import crc, data, features


def test_crc_risk_is_controlled_on_average():
    rng = np.random.default_rng(1)
    alpha, risks = 0.05, []
    for _ in range(400):
        n = 2000
        wrong = rng.random(n) < 0.3
        score = np.clip(0.3 * wrong + rng.normal(0.4, 0.2, n), 0, 1)
        cal, test = slice(0, 500), slice(500, n)
        tau = crc.choose_tau(score[cal], wrong[cal], alpha)
        risks.append(crc.unrescued_rate(score[test], wrong[test], tau))
    assert np.mean(risks) <= alpha + 0.005


def test_crc_never_escalate_when_no_errors():
    s = np.linspace(0, 1, 100)
    assert crc.choose_tau(s, np.zeros(100, bool), 0.05) == np.inf


def test_crc_escalates_all_when_calibration_too_small():
    assert crc.choose_tau([0.1, 0.9], [True, False], 0.05) == -np.inf


def test_crc_threshold_grows_with_alpha():
    rng = np.random.default_rng(0)
    s, w = rng.random(1000), rng.random(1000) < 0.2
    taus = [crc.choose_tau(s, w, a) for a in (0.01, 0.05, 0.1)]
    assert taus == sorted(taus)


def test_first_escalation_respects_unreached_checkpoints():
    p = np.array([[0.1, 0.8, np.nan], [0.9, np.nan, np.nan], [0.1, 0.2, 0.3]])
    assert crc.first_escalation(p, 0.5).tolist() == [1, 0, -1]


def test_effective_dim_of_rank_two_data():
    x = torch.randn(200, 2) @ torch.randn(2, 64)
    assert features.effective_dim(x, rhos=(0.99,)) == [2.0]


def test_geometric_shapes():
    proj = np.cumsum(np.ones((10, 15)), 0)
    v = features.geometric(proj)
    assert len(v) == len(features.geometric_names(15))
    assert np.isclose(v[-3], np.sqrt(15))      # mean speed of a straight walk with unit steps


def test_grading():
    assert data.grade_math("so \\boxed{\\dfrac{1}{2}}", "\\frac{1}{2}")
    assert data.grade_math("\\boxed{5.0}", "5")
    assert not data.grade_math("no box here", "5")
    assert data.last_boxed("\\boxed{\\frac{a}{b}} and \\boxed{x^{2}}") == "x^{2}"
    assert data.grade_mcq("... so the answer is (C).", "C")
    assert not data.grade_mcq("The answer is (C)", "D")
