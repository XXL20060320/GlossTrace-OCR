"""GlossTrace-OCR: Consumer-GPU & Cross-Platform Ancient Chinese Vertical OCR."""

__version__ = "1.1.0"
__all__ = [
    "GlossTraceOCR",
    "GlossTracePipeline",
    "detect_best_device",
    "run_environment_doctor",
    "normalize_ancient_image",
    "clean_display_text",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    if name in ("normalize_ancient_image", "clean_display_text"):
        from . import image_io
        return getattr(image_io, name)
    if name == "GlossTracePipeline":
        from . import pipeline
        return getattr(pipeline, name)

    from . import engine
    return getattr(engine, name)


def __dir__():
    return sorted(set(globals()) | set(__all__))
