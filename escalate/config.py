import os
from dataclasses import dataclass, field


@dataclass
class RunConfig:
    # SMALL_MODEL lets one Kaggle job run the smaller Qwen2.5 models (0.5B, 1.5B) too
    small_model: str = os.environ.get("SMALL_MODEL", "Qwen/Qwen2.5-7B-Instruct")
    large_model: str = "Qwen/Qwen2.5-32B-Instruct-AWQ"   # served with vLLM on Kaggle T4 x2

    # Read the residual stream after this fraction of the blocks (paper 3 uses 75% depth).
    layer_frac: float = 0.75
    pca_dims: int = 15

    # Decisions are made after this many generated tokens. "end" is added by the code.
    checkpoints: tuple = (32, 64, 128, 256)
    max_new_tokens: int = 1024   # 512 truncates many MATH solutions
    batch_size: int = 16

    # Prices per million tokens, used only to compute cost. Fill in from the provider you use.
    small_price_in: float = 0.0
    small_price_out: float = 0.0
    large_price_in: float = 0.0
    large_price_out: float = 0.0

    alphas: tuple = (0.01, 0.05, 0.10)
    seed: int = 0
    out_dir: str = "runs"
    extra: dict = field(default_factory=dict)


SMOKE = RunConfig(
    small_model="Qwen/Qwen2.5-0.5B-Instruct",
    checkpoints=(32, 64, 128, 256),
    max_new_tokens=512,
    batch_size=4,
    out_dir="runs/smoke",
)
