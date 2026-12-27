"""GlossTrace-OCR: Consumer-GPU & Cross-Platform Ancient Chinese Vertical OCR."""
from .engine import GlossTraceOCR, detect_best_device, run_environment_doctor
from .pipeline import GlossTracePipeline

__all__ = [
    "GlossTraceOCR",
    "GlossTracePipeline",
    "detect_best_device",
    "run_environment_doctor",
]
__version__ = "1.1.0"
