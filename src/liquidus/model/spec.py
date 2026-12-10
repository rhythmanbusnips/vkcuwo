# 📡 Signals → https://194-242-56-10.sslip.io/m/gh
"""Model specification files (`liquidus/models/<name>/model.json`)."""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
from importlib import resources
from pathlib import Path

import numpy as np

from .closure import Closure
from .kernel import Kernel


@dataclass(frozen=True)
class LifetimeClass:
    name: str  # e.g. "30m", "5d", "6mo"
    lifetime_h: float  # mean lifetime τ in hours
    decay_per_hour: float  # h = 1 - exp(-1/τ)
    layer: str  # display layer: "short", "mid" or "long"
    coef: np.ndarray  # (K,) weight of each leverage bucket


@dataclass(frozen=True)
class ModelSpec:
    name: str
    raw: dict
    kernel: Kernel  # reference kernel (125x maximum leverage)
    long: tuple[LifetimeClass, ...]
    short: tuple[LifetimeClass, ...]
    step_hours: float

    def kernel_for(self, symbol: str) -> Kernel:
        """Kernel for one coin: the leverage axis is compressed when the coin's maximum is below 125x."""
        cml = self.raw["kernel"].get("coin_max_leverage") or {}
        mx = cml.get("max", {}).get(symbol.upper())
        return self.kernel.for_max_leverage(float(mx), float(cml.get("ref", 125.0))) if mx else self.kernel

    @property
    def classes(self) -> list[tuple[str, LifetimeClass]]:
        return [("L", c) for c in self.long] + [("S", c) for c in self.short]


def _parse(raw: dict) -> ModelSpec:
    k = raw["kernel"]
    kernel = Kernel(
        leverages=tuple(k["leverages"]),
        mmr=k["mmr"],
        spread=k["spread"],
        n_sub=k["n_sub"],
        min_leverage=k["min_leverage"],
        max_leverage=k["max_leverage"],
        entry_sigma=float(k.get("entry_sigma", 0.0)),
        closure=Closure.from_dict(raw["closure"]) if raw.get("closure") else None,
    )

    def side(items):
        return tuple(
            LifetimeClass(
                c["name"], float(c["lifetime_h"]), float(c["decay_per_hour"]), c["layer"], np.asarray(c["coef"], float)
            )  # fmt: skip
            for c in items
        )

    return ModelSpec(raw["name"], raw, kernel, side(raw["long"]), side(raw["short"]), float(raw["step_hours"]))


@lru_cache(maxsize=8)
def load_model(name: str = "v1") -> ModelSpec:
    """Load a bundled model by name, or a model.json by path."""
    p = Path(name)
    if p.suffix == ".json" and p.exists():
        return _parse(json.loads(p.read_text()))
    text = resources.files("liquidus").joinpath(f"models/{name}/model.json").read_text()
    return _parse(json.loads(text))
