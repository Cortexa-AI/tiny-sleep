# Copyright 2026 Cortexa AI, Inc.
# Licensed under the Apache License, Version 2.0.

"""Offline per-minute feature extraction for compact wrist sleep staging."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d as gauss
from scipy.ndimage import uniform_filter1d as mean


def interpolate(x: np.ndarray, good: np.ndarray, default: float) -> np.ndarray:
    t = np.arange(len(x))
    return np.interp(t, t[good], x[good]) if good.any() else np.full(len(x), float(default))


def z(x: np.ndarray, floor: float = 0.01) -> np.ndarray:
    return np.clip((x - x.mean()) / max(floor, float(x.std())), -4.0, 4.0)


def rank(x: np.ndarray) -> np.ndarray:
    a = np.sort(x)
    return (np.searchsorted(a, x) + np.searchsorted(a, x, "right")) / len(a) - 1.0


def sd(x: np.ndarray, w: int) -> np.ndarray:
    return np.sqrt(np.maximum(mean(x * x, w) - mean(x, w) ** 2, 0.0))


def bands(x: np.ndarray, out: list[np.ndarray]) -> None:
    """Difference-of-Gaussians spectral bands and log local band power."""
    sm = {p: gauss(x, p * 0.132505) for p in (3, 15, 45, 60, 120)}
    for lo, hi, width in ((3, 15, 11), (15, 45, 31), (60, 120, 61)):
        b = sm[lo] - sm[hi]
        out.append(z(b, 0.02))
        out.append(z(np.log(0.01 + mean(b * b, width)), 0.1))


def distance(active: np.ndarray) -> np.ndarray:
    t = np.arange(len(active))
    return np.log1p(np.minimum(60, t - np.maximum.accumulate(np.where(active, t, -60))))


def shift(x: np.ndarray, n: int) -> np.ndarray:
    return x[np.clip(np.arange(len(x)) + n, 0, len(x) - 1)]


def features(data: tuple[np.ndarray, ...], basis: str) -> np.ndarray:
    """Compute a float32 feature matrix (minutes, features) for one recording."""
    raw = np.asarray(data[0], dtype=float)
    n = len(raw)
    t = np.arange(n, dtype=float)
    left = n - 1 - t
    pressure = np.exp(-t / 150.0)
    good = (raw >= 30) & (raw < 250)
    hr = interpolate(raw, good, 60.0)
    p20, med, p80 = np.percentile(hr, [20, 50, 80])
    h = np.clip((hr - med) / max(float(p80 - p20), 2.0), -2.5, 3.5)
    h5, h13, h61 = (mean(h, w) for w in (5, 13, 61))
    v5, v13 = (np.log(0.65 + sd(hr, w)) for w in (5, 13))
    diff = np.abs(np.diff(hr, prepend=hr[0]))
    dv = np.log(0.8 + mean(diff, 11))

    out: list[np.ndarray] = [
        t / n,
        t / 480.0,
        pressure,
        np.exp(-t / 10.0),
        np.exp(-left / 8.0),
        h,
        h5,
        h13,
        h5 - h61,
        rank(h13),
        v5,
        v13,
        rank(v13),
        z(dv, 0.1),
        good.astype(float),
    ]

    has_motion = len(data) > 1
    if has_motion:
        m = np.asarray(data[1], dtype=float)
        spike = np.asarray(data[2], dtype=float)
        ib = np.asarray(data[3], dtype=float)
        ok = m < 255
        raw_m0 = float(np.median(m[ok])) if ok.any() else 12.0
        m0 = raw_m0 if raw_m0 > 0.0 else 12.0
        m = np.where(ok, m, m0)
        act = np.log(np.maximum(m, 1e-6) / m0)
        burst = (act > 0.7) | (spike > 0)
        a5, a17 = mean(act, 5), mean(act, 17)
        bi = ib < 255
        b = np.log(4.0 + interpolate(ib, bi, 15.0))
        b5, b13, b61 = (mean(b, w) for w in (5, 13, 61))
        out += [
            act,
            a5,
            a17,
            spike,
            mean(spike, 5),
            mean(spike, 17),
            ok.astype(float),
            z(b),
            z(b5, 0.1),
            z(b13, 0.1),
            b5 - b61,
            rank(b13),
            sd(b, 9),
            bi.astype(float),
        ]

    g = gauss(h, 2.0)
    d = np.gradient(g)
    out += [
        d,
        np.gradient(d),
        np.gradient(h13),
        np.log1p(diff),
        z(v5, 0.1),
        z(v13, 0.1),
        rank(dv),
        v5 - mean(v5, 61),
        h13 - mean(h, 121),
        dv - mean(dv, 61),
        pressure * h5,
        pressure * z(v13, 0.1),
        np.exp(-t / 45.0),
        np.exp(-left / 25.0),
        h5 * h5,
        z(v13, 0.1) * h5,
        h - mean(h, 5),
    ]
    bands(h, out)

    if has_motion:
        out += [
            np.gradient(act),
            np.gradient(a5),
            distance(burst),
            distance(burst[::-1])[::-1],
            np.log1p(np.exp(b) / (1.0 + m)),
            z(mean(np.exp(b) / (1.0 + m), 9)),
            b5 - b13,
            z(sd(b, 9), 0.05),
            rank(sd(b, 13)),
            z(mean(np.abs(np.gradient(b)), 11), 0.02),
            a5 * h5,
            a5 * z(b5, 0.1),
            pressure * a5,
            pressure * z(b13, 0.1),
            z(b13, 0.1) * z(v13, 0.1),
            h5 * z(b5, 0.1),
            np.minimum(act, 0.4),
            mean(np.minimum(act, 0.4), 9),
            np.log(1.0 + mean(burst.astype(float), 7) * 7.0),
        ]
        bands(b, out)

    if basis in ("context", "cadence", "edge", "dynamics"):
        out += context(t, left, h, hr, v5, v13, dv, diff)
        if has_motion:
            out += motion_context(act, spike, b, ok, bi, h)

    if basis in ("cadence", "edge", "dynamics"):
        clock = {0, 1, 2, 3, 4}
        cardiac = set(range(5, 15))
        if has_motion:
            cardiac.update(range(29, 52))
            cardiac.update(range(77, 116))
            clock.update((41, 42, 77, 78, 79, 80))
        else:
            cardiac.update(range(15, len(out)))
            clock.update((27, 28, 38, 39, 40, 41))
        hr_support = np.minimum(1.0, mean(good.astype(float), 15) / 0.8)
        motion_support = (
            np.minimum(1.0, mean((ok & bi).astype(float), 15) / 0.8) if has_motion else hr_support
        )
        coarse_cols = {
            5, 6, 7, 8, 9, 29, 30, 31, 37, 39, 44, 46, 48, 50,
            90, 91, 92, 95, 104, 105, 106, 107,
        }
        coarse_support = (
            np.minimum(1.0, mean(good.astype(float), 21) / 0.15)
            if basis in ("cadence", "edge")
            else None
        )
        for j, col in enumerate(out):
            if j in clock:
                continue
            if coarse_support is not None and j in coarse_cols:
                support = coarse_support
            elif j in cardiac:
                support = hr_support
            else:
                support = motion_support
            out[j] = np.where(support < 0.65, np.nan, col)

    if basis == "edge":
        if not has_motion:
            raise ValueError("Basis 'edge' requires 4-byte motion and IBI inputs")
        a = np.clip((act - 0.25) * 2.0, 0.0, 1.0)
        moving = np.maximum(a, spike)
        hslow = mean(h, 25)
        for d_vec in (t, left):
            decay = np.exp(-d_vec / 40.0)
            out += [
                decay * hslow,
                decay * mean(moving, 15),
                decay * rank(hslow),
                decay * mean(h, 5),
                decay * z(v13, 0.1),
            ]
        out += [
            mean(h, 11) - shift(mean(h, 31), 24),
            mean(h, 11) - shift(mean(h, 31), -24),
            shift(mean(moving, 13), 6),
            shift(mean(moving, 13), -6),
        ]

    if basis == "dynamics":
        hr_support = np.minimum(1.0, mean(good.astype(float), 15) / 0.8)
        out.extend(np.where(hr_support < 0.65, np.nan, col) for col in fast_dynamics(h))

    if basis not in ("bands", "context", "cadence", "edge", "dynamics"):
        raise ValueError(f"Unsupported feature basis: {basis}")

    return np.column_stack(out).astype(np.float32)


def context(
    t: np.ndarray,
    left: np.ndarray,
    h: np.ndarray,
    hr: np.ndarray,
    v5: np.ndarray,
    v13: np.ndarray,
    dv: np.ndarray,
    diff: np.ndarray,
) -> list[np.ndarray]:
    h7 = gauss(h, 2.5)
    rapid = np.abs(h - gauss(h, 1.25))
    rv = np.log(0.025 + mean(rapid, 11))
    local = mean(h, 41)
    out = [
        np.exp(-t / 2.0),
        np.exp(-left / 2.0),
        np.exp(-(((t - 40.0) / 35.0) ** 2)),
        np.exp(-(((t - 90.0) / 30.0) ** 2)),
        z(gauss(v5, 3.0), 0.1),
        z(mean(v13, 31), 0.1),
        z(rv, 0.1),
        rv - mean(rv, 45),
        z(np.log(0.5 + sd(hr, 7)), 0.1),
        z(mean(np.sqrt(diff), 5), 0.1),
        z(mean(np.minimum(diff, 6.0), 17), 0.1),
        z(mean(rapid, 5)),
        z(mean(rapid, 21)),
        z(gauss(h, 1.2) - local),
        z(local - mean(h, 101)),
        z(h7 - gauss(h, 8.0)),
        z((h7 - local) ** 2),
        z(mean((h7 - local) ** 2, 21)),
        z(h7 - mean(h, 151)),
        z(np.log(0.01 + sd(h, 11)) - np.log(0.01 + sd(h, 41)), 0.15),
        z(np.log(0.01 + sd(h, 5)) - np.log(0.01 + sd(h, 19)), 0.15),
        z(mean(np.maximum(h - h7, 0.0), 13)),
        z(mean(np.maximum(h7 - h, 0.0), 13)),
        z(v13 - dv, 0.1),
        z(v5 - dv, 0.1),
        z(np.log(0.1 + sd(h, 25))),
        z(mean((diff > 6.0).astype(float), 11)),
    ]
    for series in (h7, z(v13, 0.1), z(dv, 0.1)):
        for lag in (8, 24):
            out += [series - shift(series, -lag), series - shift(series, lag)]
    return out


def motion_context(
    act: np.ndarray,
    spike: np.ndarray,
    b: np.ndarray,
    ok: np.ndarray,
    bi: np.ndarray,
    h: np.ndarray,
) -> list[np.ndarray]:
    q = np.clip(act, -0.5, 0.35)
    a = np.clip((act - 0.26) * 2.0, 0.0, 1.0)
    strong = np.maximum(spike, a)
    flat = z(mean(q, 9), 0.04)
    quiet_ibi = mean(np.where(strong > 0.5, 0.0, b), 9) / np.maximum(
        0.125, 1.0 - mean((strong > 0.5).astype(float), 9)
    )
    out = [
        q,
        z(q, 0.05),
        flat,
        z(mean(q, 21), 0.04),
        z(sd(q, 9), 0.025),
        z(sd(q, 21), 0.025),
        z(mean(np.abs(np.gradient(q)), 9), 0.02),
        a,
        strong,
        distance(strong > 0.2),
        distance((strong > 0.2)[::-1])[::-1],
        mean(strong, 3),
        mean(strong, 11),
        mean(strong, 33),
        mean(bi.astype(float), 9),
        mean(ok.astype(float), 9),
        z(mean(np.abs(b - mean(b, 5)), 11), 0.025),
        z(quiet_ibi, 0.1),
        z(mean(b, 3), 0.1),
        z(mean(b, 21) - mean(b, 81), 0.1),
        z(mean(b, 5) - mean(b, 21), 0.05),
        z(mean((b - mean(b, 21)) * (h - mean(h, 21)), 11), 0.02),
    ]
    for series in (mean(strong, 7), flat, z(mean(b, 9), 0.1)):
        for lag in (6, 20):
            out += [series - shift(series, -lag), series - shift(series, lag)]
    return out


def fast_dynamics(h: np.ndarray) -> list[np.ndarray]:
    a = h - gauss(h, 3.0)
    prev, nxt = shift(a, -1), shift(a, 1)
    d = a - prev
    energy = np.abs(a * a - prev * nxt)
    fast = gauss(h, 0.5) - gauss(h, 2.0)
    mid = gauss(h, 2.0) - gauss(h, 6.0)
    cols: list[np.ndarray] = []
    for width in (9, 21):
        power = mean(a * a, width)
        cols += [
            z(np.log(0.01 + mean(energy, width))),
            z(mean(a * prev, width) / (0.01 + power)),
            z(mean((d * (nxt - a) < 0.0).astype(float), width)),
            z(np.log(0.01 + mean(fast**2, width)) - np.log(0.01 + mean(mid**2, width))),
            z(mean(a**3, width) / (0.02 + power) ** 1.5),
            z(mean(a**4, width) / (0.02 + power) ** 2),
        ]
    return cols
