"""Shared short and long stem horizons for the kinetic-energy rollouts.

Short is the original window, stems 10000..105000. Long stops at stem 416680,
the last multiple of 5 that both the wavenumber-4 and wavenumber-5 evaluation
sets contain. One model step is five saved frames (dt=0.05), so the long
window is 62336 model steps past the short end. Wavenumber 5 frames after
416680 are not part of this horizon.
"""

from __future__ import annotations

from pathlib import Path

HORIZONS = ("short", "long")
STEM_MIN = 10000
SHORT_STEM_MAX = 105000
LONG_STEM_MAX = 416680
MODEL_STRIDE = 5
LONG_LEAD = (LONG_STEM_MAX - SHORT_STEM_MAX) // MODEL_STRIDE
SHORT_FREE_STEPS = 100_000

K4_SHORT_CACHE = Path(
    "/pscratch/sd/d/divyam/hine_runs/paper_1gpu/jacobian_manual_mse/"
    "reference_kinetic_energy.npz"
)
K5_SHORT_CACHE = Path(
    "/pscratch/sd/d/divyam/hine_runs/k5/reference_kinetic_energy.npz"
)
SHORT_CACHES = (K4_SHORT_CACHE, K5_SHORT_CACHE)


def stem_max(horizon: str) -> int:
    if horizon == "short":
        return SHORT_STEM_MAX
    if horizon == "long":
        return LONG_STEM_MAX
    raise ValueError(f"horizon must be short or long, got {horizon}")


def default_free_steps(horizon: str) -> int:
    """Autoregressive steps when the caller does not pass --n-steps."""
    if horizon == "short":
        return SHORT_FREE_STEPS
    if horizon == "long":
        return LONG_LEAD
    raise ValueError(f"horizon must be short or long, got {horizon}")


def resolve_cache(explicit: Path | None, horizon: str, default_short: Path) -> Path:
    """Pick the cache path. An explicit path is kept; long otherwise uses the sibling."""
    if explicit is not None:
        return Path(explicit)
    if horizon == "long":
        return long_cache_path(default_short)
    if horizon == "short":
        return Path(default_short)
    raise ValueError(f"horizon must be short or long, got {horizon}")


def long_cache_path(path: Path) -> Path:
    """Sibling cache for the long window. Does not rename an unrelated file."""
    path = Path(path)
    if path.name == "reference_kinetic_energy.npz":
        return path.with_name("reference_kinetic_energy_long.npz")
    return path.with_name(f"{path.stem}_long{path.suffix}")


def assert_not_short_cache(path: Path) -> None:
    resolved = Path(path).resolve()
    for short in SHORT_CACHES:
        if short.exists() and resolved == short.resolve():
            raise RuntimeError(f"refusing to overwrite the short reference cache {short}")
        if resolved == short:
            raise RuntimeError(f"refusing to overwrite the short reference cache {short}")
