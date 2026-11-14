"""Semantic cost providers: a per-cell risk cost in [0, 1] and its uncertainty.

Every provider meets one contract, ``compute(site_grid, round) -> (cost, uncertainty,
provenance)`` with float32 arrays of the site grid shape and a JSON-able provenance dict.
``run_semantics`` writes the per-round files ``round_<n>/sem_*.npy`` and
``semantics.meta.json`` and skips when nothing relevant changed.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np

from .align import _write_npy
from .belief import belief_summary, belief_to_grids, load_belief
from .config import config_hash, config_to_dict

__all__ = [
    "SEMANTICS_PREFIXES", "SemanticProvider", "BeliefSemantics", "ZeroSemantics",
    "FileSemantics", "make_provider", "run_semantics",
]

SEMANTICS_PREFIXES = ("seed", "semantics", "belief", "grid.cell_size_m")
# The grid (shape, site) comes from the align stage, so its settings are hashed too.
_UPSTREAM_PREFIXES = ("site", "scale", "grid", "validity", "align")

_HASH_LEN = 16
_OUTPUTS = ("sem_cost.npy", "sem_uncertainty.npy", "sem_count.npy", "semantics.meta.json")


@runtime_checkable
class SemanticProvider(Protocol):
    def compute(self, site_grid, round: int):
        """Return ``(cost f32 in [0,1], uncertainty f32, provenance dict)``."""
        ...


def _sha16(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:_HASH_LEN]


class BeliefSemantics:
    name = "belief"

    def __init__(self, belief_path, cfg):
        self.belief_path = Path(belief_path)
        self.cfg = cfg

    def content_hash(self, round: int) -> str:
        """sha256 (16 hex) of the belief records with round <= ``round``, in file order."""
        h = hashlib.sha256()
        if self.belief_path.exists():
            with open(self.belief_path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    rec = json.loads(line)
                    if rec["round"] <= round:
                        h.update(json.dumps(rec, sort_keys=True, separators=(",", ":")).encode("utf-8"))
                        h.update(b"\n")
        return h.hexdigest()[:_HASH_LEN]

    def compute_with_count(self, site_grid, round: int):
        belief = load_belief(self.belief_path, last_round=round)
        cost, unc, cnt = belief_to_grids(belief, site_grid.shape, self.cfg, site_grid.name)
        prov = {
            "provider": self.name,
            "belief_file": self.belief_path.name,
            "round": int(round),
            "summary": belief_summary(belief, site_grid.shape, self.cfg.belief.patch_cells),
            "content_hash": self.content_hash(round),
        }
        return cost, unc, cnt, prov

    def compute(self, site_grid, round: int):
        cost, unc, _, prov = self.compute_with_count(site_grid, round)
        return cost, unc, prov


class ZeroSemantics:
    name = "zero"

    def content_hash(self, round: int) -> str:
        return _sha16(self.name.encode("utf-8"))

    def compute(self, site_grid, round: int):
        shape = site_grid.shape
        prov = {"provider": self.name, "round": int(round), "content_hash": self.content_hash(round)}
        return np.zeros(shape, np.float32), np.zeros(shape, np.float32), prov


class FileSemantics:
    name = "file"

    def __init__(self, path):
        self.path = Path(path)

    def content_hash(self, round: int) -> str:
        return _sha16(self.path.read_bytes())

    def compute(self, site_grid, round: int):
        arr = np.load(self.path, allow_pickle=False)
        if arr.shape != tuple(site_grid.shape):
            raise ValueError(f"{self.path.name}: shape {arr.shape} != site grid shape "
                             f"{tuple(site_grid.shape)}")
        arr = np.asarray(arr, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{self.path.name}: cost raster has non-finite values")
        if arr.min() < 0.0 or arr.max() > 1.0:
            raise ValueError(f"{self.path.name}: cost values must lie in [0, 1], "
                             f"got range [{arr.min():g}, {arr.max():g}]")
        prov = {"provider": self.name, "file": self.path.name, "round": int(round),
                "content_hash": self.content_hash(round)}
        return arr, np.zeros(arr.shape, np.float32), prov


def make_provider(cfg, site_data_folder) -> SemanticProvider:
    kind = cfg.semantics.provider
    if kind == "belief":
        return BeliefSemantics(Path(site_data_folder) / "belief.jsonl", cfg)
    if kind == "zero":
        return ZeroSemantics()
    if kind == "file":
        return FileSemantics(cfg.semantics.file_path)
    raise ValueError(f"unknown semantics provider {kind!r}")


def _write_json(path: Path, obj) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, sort_keys=True, indent=2)
        f.write("\n")
    os.replace(tmp, path)


def run_semantics(site_data_folder, site_grid, round: int, cfg, force: bool = False) -> dict:
    out = Path(site_data_folder) / f"round_{int(round)}"
    meta_path = out / "semantics.meta.json"
    provider = make_provider(cfg, site_data_folder)
    chash = config_hash(cfg, SEMANTICS_PREFIXES + _UPSTREAM_PREFIXES)
    if not force and all((out / n).is_file() for n in _OUTPUTS):
        try:
            old = json.loads(meta_path.read_text(encoding="utf-8"))
            if (old.get("config_hash") == chash
                    and old.get("provenance", {}).get("content_hash") == provider.content_hash(round)):
                return old
        except (OSError, ValueError):
            pass
    if hasattr(provider, "compute_with_count"):
        cost, unc, cnt, prov = provider.compute_with_count(site_grid, round)
    else:
        cost, unc, prov = provider.compute(site_grid, round)
        cnt = np.zeros(np.shape(cost), np.int32)
    cost = np.asarray(cost, np.float32)
    out.mkdir(parents=True, exist_ok=True)
    _write_npy(out / "sem_cost.npy", cost)
    _write_npy(out / "sem_uncertainty.npy", np.asarray(unc, np.float32))
    _write_npy(out / "sem_count.npy", np.asarray(cnt, np.int32))
    full = config_to_dict(cfg)
    config = {}
    for p in SEMANTICS_PREFIXES:
        node = full
        for part in p.split("."):
            node = node[part]
        config[p] = node
    meta = {
        "stage": "semantics",
        "round": int(round),
        "config": config,
        "config_hash": chash,
        "provenance": prov,
        "stats": {"cost_min": float(cost.min()), "cost_mean": float(cost.mean()),
                  "cost_max": float(cost.max())},
    }
    _write_json(meta_path, meta)
    return meta
