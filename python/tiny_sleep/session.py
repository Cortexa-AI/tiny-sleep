# Copyright 2026 Cortexa AI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Full-night sleep session boundary estimation and internal staging (BC_F)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.special import expit, softmax

from tiny_sleep.models import Recipe, decode_marginal, fusion_logits, tcn_logits
from tiny_sleep.signals import features, mean, shift


def edge_design(x: np.ndarray, extended: bool = False) -> np.ndarray:
    """Build start and end boundary features from the 77-column bands matrix."""
    width = min(len(x) // 2, 100)
    t = np.arange(width)
    rows = []
    for end in (0, 1):
        a = x[::-1] if end else x
        logt = np.log1p(t)
        cols = [logt, np.sqrt(t), np.exp(-t / 10.0), np.full(width, float(end)), end * logt]
        for j in (6, 7, 16, 19, 23, 55, 60):
            v = a[:, j]
            cols += [v[t], mean(v, 13)[t], shift(mean(v, 9), -4)[t], shift(mean(v, 9), 4)[t]]
        if extended:
            moving = np.maximum(np.clip((a[:, 15] - 0.25) * 2.0, 0.0, 1.0), a[:, 18])
            hr = a[:, 7] - np.median(a[:, 7])
            for v in (hr, moving, a[:, 9], a[:, 11]):
                cols += [
                    mean(v, 31)[t],
                    np.cumsum(v[t]) / (t + 1),
                    shift(mean(v, 17), 12)[t] - mean(v, 17)[t],
                ]
            cols += [mean(moving, 11)[t] * hr[t], end * hr[t], end * mean(moving, 15)[t]]
        rows.append(np.column_stack(cols))
    return np.asarray(rows)


def terminal_score(x: np.ndarray, joint: np.ndarray, hr: np.ndarray) -> np.ndarray:
    """Score terminal wake evidence with automatic cardiac fallback when motion is missing."""
    a = x[:, [7, 9, 6, 16, 17, 19, 20]]
    valid = x[:, 21] > 0
    score = np.where(valid, a @ joint[:-1] + joint[-1], a[:, :3] @ hr[:-1] + hr[-1])
    return np.clip(score[::-1][: min(100, len(a) // 2)], -2.0, 2.0)


def predict_session(
    data: tuple[np.ndarray, ...],
    weights: Sequence[np.ndarray],
    recipe: Recipe,
) -> tuple[np.ndarray, int, int]:
    """Estimate sleep session boundaries on a full night and stage the cropped interval."""
    x0 = features(data, "bands")
    gate = weights[0]
    prob = expit(edge_design(x0, len(gate) > 34) @ gate[:-1] + gate[-1])
    width = prob.shape[1]

    aux_offset = 24
    full = tcn_logits(features(data, "cadence"), weights, offset=aux_offset)
    wake = np.clip(softmax(full, axis=1)[:, 0], 0.01, 0.99)
    prob = 0.5 * (prob + np.stack((wake[:width], wake[::-1][:width])))

    cost = np.cumsum(1.0 - 2.0 * prob, axis=1)
    crop_start = int(np.pad(cost[0], (1, 0)).argmin())

    score = terminal_score(x0, weights[-2], weights[-1])
    coverage = mean(x0[::-1, 21], 15)[:width]
    likelihood = (1.0 - coverage) * (score - 0.15) + coverage * (4.0 * prob[1] - 2.0)
    crop_end = len(data[0]) - int(np.argmax(np.r_[0.0, np.cumsum(likelihood)]))

    path = np.zeros(len(data[0]), dtype=int)
    if crop_end - crop_start >= 2:
        cropped = tuple(v[crop_start:crop_end] for v in data)
        x_crop = features(cropped, recipe.basis)
        logits = fusion_logits(x_crop, weights, offset=1)
        logits[[0, -1], 0] = -np.inf
        path[crop_start:crop_end] = decode_marginal(logits, weights[23], recipe.strength)

    return path, crop_start, crop_end
