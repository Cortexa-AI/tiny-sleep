# Copyright 2026 Cortexa AI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Binary unpacking (SLP1/SLQ1), TCN and symbolic forward passes, and decoders."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import struct
from typing import Sequence

import numpy as np
from scipy.special import softmax

from tiny_sleep.signals import features

CLASSES: tuple[str, str, str, str] = ("awake", "core", "deep", "rem")
MAX_TENSOR_ELEMENTS = 1 << 24


class ModelId(str, Enum):
    BC_F = "BC_F"
    BG_T = "BG_T"
    AL_H = "AL_H"
    B_F = "B_F"
    B_T = "B_T"
    M_H = "M_H"


@dataclass(frozen=True)
class Recipe:
    kind: str
    basis: str
    decoder: str
    strength: float = 0.40
    width: int = 12
    seeds: tuple[int, ...] = (42,)
    requires_motion: bool = True
    min_minutes: int = 2


MODEL_RECIPES: dict[ModelId, Recipe] = {
    ModelId.BC_F: Recipe(
        kind="session_small",
        basis="edge",
        decoder="marginal",
        strength=0.40,
        width=12,
        seeds=(42,),
        requires_motion=True,
        min_minutes=202,
    ),
    ModelId.BG_T: Recipe(
        kind="fusion",
        basis="edge",
        decoder="marginal",
        strength=0.40,
        width=12,
        seeds=(42,),
        requires_motion=True,
        min_minutes=2,
    ),
    ModelId.AL_H: Recipe(
        kind="tcn",
        basis="dynamics",
        decoder="vit",
        strength=0.40,
        width=12,
        seeds=(42, 1729),
        requires_motion=False,
        min_minutes=2,
    ),
    ModelId.B_F: Recipe(
        kind="symbolic",
        basis="bands",
        decoder="vit",
        strength=0.40,
        requires_motion=True,
        min_minutes=2,
    ),
    ModelId.B_T: Recipe(
        kind="symbolic",
        basis="bands",
        decoder="vit",
        strength=0.40,
        requires_motion=True,
        min_minutes=2,
    ),
    ModelId.M_H: Recipe(
        kind="symbolic",
        basis="context",
        decoder="vit",
        strength=0.40,
        requires_motion=False,
        min_minutes=2,
    ),
}


def pack(weights: Sequence[np.ndarray], int8: bool = False) -> bytes:
    """Serialize float32/float64 tensors into SLP1 (FP16) or SLQ1 (int8 conv + FP16)."""
    out = bytearray(b"SLQ1" if int8 else b"SLP1")
    for w in weights:
        arr = np.asarray(w, dtype=np.float32)
        quantized = int8 and arr.ndim == 3
        rank_byte = arr.ndim | (128 if quantized else 0)
        out.extend(struct.pack("<B" + "H" * arr.ndim, rank_byte, *arr.shape))
        if quantized:
            scale = (np.max(np.abs(arr), axis=(1, 2), keepdims=True) / 127.0).astype("<f2")
            out.extend(scale.tobytes())
            out.extend(np.clip(np.rint(arr / scale), -127, 127).astype("i1").tobytes())
        else:
            out.extend(arr.astype("<f2").tobytes())
    return bytes(out)


def unpack(blob: bytes | bytearray | memoryview) -> list[np.ndarray]:
    """Safely unpack an SLP1 or SLQ1 weight blob into float32 NumPy arrays."""
    view = memoryview(blob)
    total_bytes = len(view)
    if total_bytes < 4 or bytes(view[:4]) not in (b"SLP1", b"SLQ1"):
        raise ValueError("Invalid weight blob header: expected SLP1 or SLQ1")

    offset = 4
    weights: list[np.ndarray] = []
    while offset < total_bytes:
        tag = view[offset]
        rank = tag & 0x7F
        quantized = (tag & 0x80) != 0
        offset += 1

        if rank == 0:
            raise ValueError("Invalid tensor rank: 0")
        shape_bytes = 2 * rank
        if total_bytes - offset < shape_bytes:
            raise ValueError("Truncated tensor shape header")

        shape = struct.unpack_from("<" + "H" * rank, view, offset)
        offset += shape_bytes

        size = 1
        for dim in shape:
            if dim == 0:
                raise ValueError(f"Invalid zero dimension in shape {shape}")
            size *= dim
            if size > MAX_TENSOR_ELEMENTS:
                raise ValueError(f"Tensor element count {size} exceeds safety limit")

        if quantized:
            channels = shape[0]
            needed = 2 * channels + size
            if total_bytes - offset < needed:
                raise ValueError("Truncated quantized tensor payload")
            scale = np.frombuffer(view, "<f2", channels, offset).astype(np.float32)
            offset += 2 * channels
            raw = np.frombuffer(view, "i1", size, offset).reshape(shape)
            offset += size
            reshape_scale = (channels,) + (1,) * (rank - 1)
            weights.append((raw * scale.reshape(reshape_scale)).astype(np.float32))
        else:
            needed = 2 * size
            if total_bytes - offset < needed:
                raise ValueError("Truncated FP16 tensor payload")
            arr = np.frombuffer(view, "<f2", size, offset).reshape(shape).astype(np.float32)
            offset += needed
            weights.append(arr)

    return weights


def standardize(x: np.ndarray, norm: np.ndarray) -> np.ndarray:
    a = np.clip((x - norm[0]) * norm[1], -4.0, 4.0)
    a[np.isnan(x)] = 0.0
    return a


def hr_part(x: np.ndarray) -> np.ndarray:
    return x[:, np.r_[0:15, 29:52, 77:116]].copy(order="C")


def tcn_logits(x: np.ndarray, weights: Sequence[np.ndarray], offset: int = 0) -> np.ndarray:
    norm, stem, bias, *blocks = weights[offset : offset + 11]
    h = np.tanh(standardize(x, norm) @ stem[:, :, 0].T + bias)
    for d, w, b in zip((1, 4, 12), blocks[0:6:2], blocks[1:6:2]):
        padded = np.pad(h, ((2 * d, 2 * d), (0, 0)))
        conv = sum(padded[j * d : j * d + len(h)] @ w[:, :, j].T for j in range(5)) + b
        h = h + np.tanh(conv)
    return h @ blocks[6][:, :, 0].T + blocks[7]


def fusion_logits(x: np.ndarray, weights: Sequence[np.ndarray], offset: int = 0) -> np.ndarray:
    joint = tcn_logits(x, weights, offset=offset).copy()
    hr = tcn_logits(hr_part(x), weights, offset=offset + 11)
    sleep = 0.5 * (joint[:, 1:] + hr[:, 1:])
    joint[:, 1:] = np.log(softmax(sleep, axis=1)) + np.log(
        np.exp(joint[:, 1:]).sum(axis=1, keepdims=True)
    )
    return joint


def symbolic_logits(x: np.ndarray, weights: Sequence[np.ndarray]) -> np.ndarray:
    w = weights[0]
    return np.column_stack((x @ w[:-1] + w[-1], np.zeros(len(x), dtype=np.float32)))


def decode_viterbi(logits: np.ndarray, prior: np.ndarray, strength: float = 0.40) -> np.ndarray:
    init = strength * prior[0]
    trans = strength * prior[1:5]
    n = len(logits)
    path = np.empty(n, dtype=int)
    back = np.empty((n, 4), dtype=int)
    value = init + logits[0]
    cols = np.arange(4)
    for i in range(1, n):
        scores = value[:, None] + trans
        back[i] = scores.argmax(axis=0)
        value = scores[back[i], cols] + logits[i]
    path[-1] = int(value.argmax())
    for i in range(n - 1, 0, -1):
        path[i - 1] = back[i, path[i]]
    return path


def decode_marginal(logits: np.ndarray, prior: np.ndarray, strength: float = 0.40) -> np.ndarray:
    init = strength * prior[0]
    trans = strength * prior[1:5]
    probs = softmax(logits, axis=1)
    step = np.exp(trans)
    n = len(logits)
    forward = np.empty((n, 4), dtype=np.float64)
    forward[0] = np.exp(init) * probs[0]
    for t in range(1, n):
        v = probs[t] * (forward[t - 1] @ step)
        forward[t] = v / v.sum()
    back = np.ones(4, dtype=np.float64)
    for t in range(n - 1, 0, -1):
        v = step @ (probs[t] * back)
        back = v / v.sum()
        forward[t - 1] *= back
    return forward.argmax(axis=1)


def decode(logits: np.ndarray, prior: np.ndarray, recipe: Recipe) -> np.ndarray:
    if recipe.decoder == "marginal":
        return decode_marginal(logits, prior, recipe.strength)
    if recipe.decoder == "vit":
        return decode_viterbi(logits, prior, recipe.strength)
    raise ValueError(f"Unsupported decoder: {recipe.decoder}")


def logits_for(x: np.ndarray, weights: Sequence[np.ndarray], recipe: Recipe) -> np.ndarray:
    if recipe.kind == "fusion":
        return fusion_logits(x, weights, offset=0)
    if recipe.kind == "tcn":
        return np.mean(
            [tcn_logits(x, weights, offset=i * 11) for i in range(len(recipe.seeds))],
            axis=0,
        )
    if recipe.kind == "symbolic":
        return symbolic_logits(x, weights)
    raise ValueError(f"Unsupported model kind: {recipe.kind}")


def predict_direct(
    data: tuple[np.ndarray, ...],
    weights: Sequence[np.ndarray],
    recipe: Recipe,
) -> np.ndarray:
    x = features(data, recipe.basis)
    return decode(logits_for(x, weights, recipe), weights[-1], recipe)
