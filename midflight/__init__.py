"""Midflight: an LLM router that switches from your small model to your large model in the
middle of an answer, keeping wrong answers under a limit you choose."""
from .crc import choose_tau
from .fallback import OpenAICompatible
from .router import BUILTIN_PROBES, Result, Router, load_probe
from .runtime import Probe, StateRecorder

__all__ = ["Router", "Result", "Probe", "StateRecorder", "OpenAICompatible", "load_probe",
           "BUILTIN_PROBES", "choose_tau"]
__version__ = "0.2.0"
