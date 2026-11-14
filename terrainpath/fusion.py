"""Cost fusion: geometry + semantics -> traversal cost; expert cost map; obstacle map."""
from __future__ import annotations

import numpy as np

from .config import RESERVED_PRESET


def fuse_cost(geom_cost: np.ndarray, sem_cost: np.ndarray, w_g: float, w_s: float) -> np.ndarray:
    """``1 + w_g * geom + w_s * sem`` as float32 (>= 1 for inputs in [0, 1])."""
    g = np.asarray(geom_cost)
    s = np.asarray(sem_cost)
    if g.shape != s.shape:
        raise ValueError(f"shape mismatch: geom {g.shape} vs sem {s.shape}")
    for name, w in (("w_g", w_g), ("w_s", w_s)):
        if not np.isfinite(w) or w < 0:
            raise ValueError(f"{name} must be finite and >= 0, got {w!r}")
    if np.isnan(g).any() or np.isnan(s).any():
        raise ValueError("cost inputs contain NaN")
    out = 1.0 + np.float32(w_g) * g.astype(np.float32) + np.float32(w_s) * s.astype(np.float32)
    return out.astype(np.float32, copy=False)


def _check_mask(mask: np.ndarray, shape: tuple, name: str) -> np.ndarray:
    m = np.asarray(mask)
    if m.shape != shape:
        raise ValueError(f"{name} shape {m.shape} != {shape}")
    return m.astype(bool, copy=False)


def expert_cost_map(fused: np.ndarray, blocked_inflated: np.ndarray,
                    keepout: np.ndarray | None = None) -> np.ndarray:
    """Copy of ``fused`` (float32) with ``inf`` on inflated-blocked / keep-out cells."""
    out = np.array(fused, dtype=np.float32, copy=True)
    out[_check_mask(blocked_inflated, out.shape, "blocked_inflated")] = np.inf
    if keepout is not None:
        out[_check_mask(keepout, out.shape, "keepout")] = np.inf
    return out


def obstacle_map(blocked: np.ndarray, keepout: np.ndarray | None = None) -> np.ndarray:
    """Model obstacle input: ``blocked | keepout`` (blocked is NOT inflated)."""
    b = np.asarray(blocked).astype(bool)
    if keepout is None:
        return b.copy()
    return b | _check_mask(keepout, b.shape, "keepout")


def preset_weights(cfg, name: str) -> tuple[float, float]:
    """(w_g, w_s) for a preset; ``"shortest"`` is always (0, 0)."""
    if name == RESERVED_PRESET:
        return (0.0, 0.0)
    try:
        wg, ws = cfg.fusion.preset(name)
    except KeyError:
        avail = list(cfg.fusion.preset_names()) + [RESERVED_PRESET]
        raise KeyError(f"unknown fusion preset {name!r}; available: {avail}") from None
    return (float(wg), float(ws))


def all_presets(cfg) -> list[str]:
    """Configured preset names in config order, then ``"shortest"``."""
    return list(cfg.fusion.preset_names()) + [RESERVED_PRESET]
