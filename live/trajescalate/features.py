"""Trajectory features for a prefix of generated tokens.

The geometric features follow arXiv 2607.01571 (Geometric Signatures of Reasoning): the hidden
states of the generated tokens, projected on a PCA basis fit on training questions, summarised by
mean position, positional dispersion, initial state, final state, mean velocity, mean speed and
speed dispersion. We add effective dimension (computed on the full-width states) and path length.

Logit features are running means over the same prefix: entropy, top-2 margin and the log-prob
of the chosen token.
"""
import numpy as np
import torch

RHOS = (0.90, 0.95, 0.99)


def effective_dim(states, rhos=RHOS):
    """Smallest number of principal directions that explain rho of the variance of the prefix."""
    # squared singular values = eigenvalues of the T x T Gram matrix, which is much cheaper than an
    # SVD of the T x d states and runs on the GPU (an SVD on Kaggle's CPUs took most of the time)
    x = states.float() if states.is_cuda else states.float().cpu()
    x = x - x.mean(0, keepdim=True)
    if x.shape[0] < 2:
        return [1.0 for _ in rhos]
    var = torch.linalg.eigvalsh(x @ x.T).clamp_min(0).flip(0)
    frac = torch.cumsum(var, 0) / var.sum().clamp_min(1e-12)
    return [float((frac < r).sum().item() + 1) for r in rhos]


def geometric(proj):
    """proj: (T, k) numpy array of projected states. Returns a flat feature vector."""
    t = proj.shape[0]
    mean_pos = proj.mean(0)
    disp = proj.std(0)
    first = proj[0]
    last = proj[-1]
    if t > 1:
        steps = np.diff(proj, axis=0)
        speeds = np.linalg.norm(steps, axis=1)
        mean_vel = steps.mean(0)
        mean_speed = speeds.mean()
        speed_sd = speeds.std()
        path_len = speeds.sum()
    else:
        mean_vel = np.zeros_like(first)
        mean_speed = speed_sd = path_len = 0.0
    return np.concatenate([mean_pos, disp, first, last, mean_vel,
                           [mean_speed, speed_sd, path_len]])


def geometric_names(k):
    names = []
    for group in ("mean_pos", "disp", "first", "last", "mean_vel"):
        names += [f"{group}_{i}" for i in range(k)]
    return names + ["mean_speed", "speed_sd", "path_len"]


def logit_summary(ent, margin, logp):
    """Each argument is a 1-D array over the prefix tokens."""
    return np.array([np.mean(ent), np.mean(margin), np.mean(logp), np.min(logp), len(logp)],
                    dtype=np.float64)


LOGIT_NAMES = ["ent_mean", "margin_mean", "logp_mean", "logp_min", "n_tokens"]
EFFDIM_NAMES = [f"effdim_{r}" for r in RHOS]
