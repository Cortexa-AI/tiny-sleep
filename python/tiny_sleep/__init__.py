# Copyright 2026 Cortexa AI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Compact 4-stage wrist sleep staging inference."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from tiny_sleep.models import (
    CLASSES,
    MODEL_RECIPES,
    ModelId,
    Recipe,
    pack,
    predict_direct,
    unpack,
)
from tiny_sleep.session import predict_session

__all__ = [
    "CLASSES",
    "MODEL_RECIPES",
    "ModelId",
    "Prediction",
    "Recipe",
    "SleepInput",
    "default_models_dir",
    "load_manifest",
    "load_weights",
    "pack",
    "predict",
    "unpack",
]


@dataclass(frozen=True)
class SleepInput:
    """Aligned 1-minute recording arrays."""

    hr_spot: Sequence[float]
    mad_u8: Sequence[float] | None = None
    spike: Sequence[float] | None = None
    ibi_proxy: Sequence[float] | None = None
    peak_mg: Sequence[float] | None = None

    @classmethod
    def from_mapping(cls, record: Mapping[str, Sequence[float]]) -> "SleepInput":
        hr_spot = record.get("hr_spot", record.get("hrSpot"))
        if hr_spot is None:
            raise ValueError("Input record must include 'hr_spot' (or 'hrSpot')")
        return cls(
            hr_spot=hr_spot,
            mad_u8=record.get("mad_u8", record.get("madU8")),
            spike=record.get("spike"),
            ibi_proxy=record.get("ibi_proxy", record.get("ibiProxy")),
            peak_mg=record.get("peak_mg", record.get("peakMg")),
        )


@dataclass(frozen=True)
class Prediction:
    """Per-minute stage predictions and optional inferred session bounds."""

    model: ModelId
    stages: list[int]
    crop_start: int | None = None
    crop_end: int | None = None

    @property
    def labels(self) -> list[str]:
        return [CLASSES[idx] for idx in self.stages]

    @property
    def counts(self) -> list[int]:
        return [self.stages.count(k) for k in range(4)]


def default_models_dir() -> Path:
    """Locate the repository's models/ directory relative to this package."""
    return Path(__file__).resolve().parents[2] / "models"


def load_manifest(models_dir: Path | str | None = None) -> dict:
    base = Path(models_dir) if models_dir is not None else default_models_dir()
    return json.loads((base / "manifest.json").read_text())


def load_weights(
    model: ModelId | str,
    *,
    models_dir: Path | str | None = None,
    weights_path: Path | str | None = None,
    weights_data: bytes | None = None,
    verify_sha256: bool = True,
) -> list[np.ndarray]:
    """Load and unpack a model binary from bytes, a file path, or models_dir."""
    model_id = ModelId(model)
    if weights_data is not None:
        return unpack(weights_data)
    if weights_path is not None:
        return unpack(Path(weights_path).read_bytes())

    base = Path(models_dir) if models_dir is not None else default_models_dir()
    blob = (base / f"{model_id.value}.bin").read_bytes()
    if verify_sha256:
        manifest_file = base / "manifest.json"
        if manifest_file.exists():
            manifest = json.loads(manifest_file.read_text())
            expected = manifest["models"][model_id.value]["sha256"]
            actual = hashlib.sha256(blob).hexdigest()
            if actual != expected:
                raise ValueError(
                    f"SHA-256 mismatch for {model_id.value}: expected {expected}, got {actual}"
                )
    return unpack(blob)


def _prepare_arrays(record: SleepInput, recipe: Recipe) -> tuple[np.ndarray, ...]:
    hr = np.asarray(record.hr_spot, dtype=float)
    if hr.ndim != 1 or hr.size < recipe.min_minutes or not np.isfinite(hr).all():
        raise ValueError(
            f"Expected finite 1D hr_spot array with at least {recipe.min_minutes} minutes"
        )
    if not recipe.requires_motion:
        return (hr,)

    if record.mad_u8 is None or record.ibi_proxy is None:
        raise ValueError("4-byte models require mad_u8, spike (or peak_mg), and ibi_proxy")
    if record.spike is not None:
        spike = np.asarray(record.spike, dtype=float)
        if not np.isin(spike, (0.0, 1.0)).all():
            raise ValueError("spike must contain binary 0/1 values")
    elif record.peak_mg is not None:
        spike = (np.asarray(record.peak_mg, dtype=float) >= 150.0).astype(float)
    else:
        raise ValueError("4-byte models require binary spike or peak_mg")

    mad = np.asarray(record.mad_u8, dtype=float)
    ibi = np.asarray(record.ibi_proxy, dtype=float)
    data = (hr, mad, spike, ibi)
    for arr in data[1:]:
        if arr.ndim != 1 or arr.size != hr.size or not np.isfinite(arr).all():
            raise ValueError("All input streams must be finite 1D arrays of identical length")
    return data


def predict(
    model: ModelId | str,
    record: SleepInput | Mapping[str, Sequence[float]],
    *,
    models_dir: Path | str | None = None,
    weights_path: Path | str | None = None,
    weights_data: bytes | None = None,
    weights: Sequence[np.ndarray] | None = None,
) -> Prediction:
    """Run deterministic 4-stage sleep staging for one complete night or session."""
    model_id = ModelId(model)
    recipe = MODEL_RECIPES[model_id]
    sleep_input = record if isinstance(record, SleepInput) else SleepInput.from_mapping(record)
    data = _prepare_arrays(sleep_input, recipe)
    loaded = (
        list(weights)
        if weights is not None
        else load_weights(
            model_id,
            models_dir=models_dir,
            weights_path=weights_path,
            weights_data=weights_data,
        )
    )
    if recipe.kind == "session_small":
        stages, crop_start, crop_end = predict_session(data, loaded, recipe)
        return Prediction(
            model=model_id,
            stages=stages.tolist(),
            crop_start=crop_start,
            crop_end=crop_end,
        )
    stages = predict_direct(data, loaded, recipe)
    return Prediction(model=model_id, stages=stages.tolist())
