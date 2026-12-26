"""spirit_v18 optimization package."""

import os


def fast_training() -> bool:
    """Opt in only in the dedicated Spirit training launcher."""
    return os.getenv("TURBO_PHYSAI_SPIRIT_FAST_TRAIN") == "1"


def torch_compile_disabled() -> bool:
    return os.getenv("TURBO_PHYSAI_DISABLE_TORCH_COMPILE", "0") == "1"
