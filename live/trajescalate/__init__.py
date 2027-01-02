"""MidFlight: flag answers a small LLM is about to get wrong, and hand them to a large model,
a reviewer or a fallback, under an error limit you choose."""
from .runtime import Probe, StateRecorder
from .crc import choose_tau

__all__ = ["Probe", "StateRecorder", "choose_tau"]
__version__ = "0.1.0"
