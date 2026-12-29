// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

package ai.cortexa.tinysleep

import kotlin.math.ceil
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

internal object TinySleepFilters {
    fun reflectIndex(idx: Int, n: Int): Int {
        if (n <= 1) return 0
        val period = 2 * n
        var r = idx % period
        if (r < 0) r += period
        return if (r < n) r else period - 1 - r
    }

    fun uniformFilter1d(x: DoubleArray, size: Int): DoubleArray {
        val n = x.size
        if (n == 0 || size <= 1) return x.copyOf()
        val left = size / 2
        val right = size - 1 - left
        val padded = DoubleArray(n + left + right) { k ->
            x[reflectIndex(k - left, n)]
        }
        val out = DoubleArray(n)
        val denom = size.toDouble()
        var runningSum = 0.0
        for (k in 0 until size) {
            runningSum += padded[k]
        }
        out[0] = runningSum / denom
        for (i in 1 until n) {
            runningSum += padded[i + size - 1] - padded[i - 1]
            out[i] = runningSum / denom
        }
        return out
    }

    fun gaussianFilter1d(x: DoubleArray, sigma: Double, truncate: Double = 4.0): DoubleArray {
        val n = x.size
        if (n == 0 || sigma <= 0.0) return x.copyOf()
        val radius = (truncate * sigma + 0.5).toInt()
        if (radius <= 0) return x.copyOf()

        val kernelSize = 2 * radius + 1
        val kernel = DoubleArray(kernelSize)
        val invTwoSigma2 = -0.5 / (sigma * sigma)
        var kernelSum = 0.0
        for (k in -radius..radius) {
            val w = exp(invTwoSigma2 * k * k)
            kernel[k + radius] = w
            kernelSum += w
        }
        val invKernelSum = 1.0 / kernelSum
        for (k in 0 until kernelSize) {
            kernel[k] *= invKernelSum
        }

        val padded = DoubleArray(n + 2 * radius) { k ->
            x[reflectIndex(k - radius, n)]
        }
        val out = DoubleArray(n)
        for (i in 0 until n) {
            var sum = 0.0
            for (k in 0 until kernelSize) {
                sum += padded[i + k] * kernel[k]
            }
            out[i] = sum
        }
        return out
    }

    fun gradient(x: DoubleArray): DoubleArray {
        val n = x.size
        if (n == 0) return DoubleArray(0)
        if (n == 1) return DoubleArray(1)
        val out = DoubleArray(n)
        out[0] = x[1] - x[0]
        for (i in 1 until n - 1) {
            out[i] = (x[i + 1] - x[i - 1]) * 0.5
        }
        out[n - 1] = x[n - 1] - x[n - 2]
        return out
    }

    fun percentile(x: DoubleArray, q: Double): Double {
        val n = x.size
        require(n > 0) { "Cannot compute percentile of empty array" }
        val sorted = x.copyOf()
        sorted.sort()
        return percentileSorted(sorted, q)
    }

    fun percentileSorted(sorted: DoubleArray, q: Double): Double {
        val n = sorted.size
        if (n == 1) return sorted[0]
        val pos = (q / 100.0) * (n - 1)
        val lo = floor(pos).toInt().coerceIn(0, n - 1)
        val hi = ceil(pos).toInt().coerceIn(0, n - 1)
        val frac = pos - lo
        return sorted[lo] + frac * (sorted[hi] - sorted[lo])
    }

    fun median(x: DoubleArray): Double = percentile(x, 50.0)

    fun rank(x: DoubleArray): DoubleArray {
        val n = x.size
        if (n == 0) return DoubleArray(0)
        val sorted = x.copyOf()
        sorted.sort()
        val invN = 1.0 / n.toDouble()
        return DoubleArray(n) { i ->
            val v = x[i]
            val left = searchSortedLeft(sorted, v)
            val right = searchSortedRight(sorted, v)
            (left + right).toDouble() * invN - 1.0
        }
    }

    fun zScore(x: DoubleArray, floor: Double = 0.01): DoubleArray {
        val n = x.size
        if (n == 0) return DoubleArray(0)
        var sum = 0.0
        for (v in x) sum += v
        val mu = sum / n.toDouble()
        var varSum = 0.0
        for (v in x) {
            val d = v - mu
            varSum += d * d
        }
        val denom = max(floor, sqrt(varSum / n.toDouble()))
        val invDenom = 1.0 / denom
        return DoubleArray(n) { i ->
            ((x[i] - mu) * invDenom).coerceIn(-4.0, 4.0)
        }
    }

    fun rollingStd(x: DoubleArray, w: Int): DoubleArray {
        val n = x.size
        val sq = DoubleArray(n) { x[it] * x[it] }
        val m2 = uniformFilter1d(sq, w)
        val m1 = uniformFilter1d(x, w)
        return DoubleArray(n) { i ->
            sqrt(max(m2[i] - m1[i] * m1[i], 0.0))
        }
    }

    fun distance(active: BooleanArray): DoubleArray {
        val n = active.size
        val out = DoubleArray(n)
        var lastActive = -60
        for (i in 0 until n) {
            if (active[i]) lastActive = i
            out[i] = ln1p(min(60, i - lastActive).toDouble())
        }
        return out
    }

    fun distanceReverse(active: BooleanArray): DoubleArray {
        val n = active.size
        val reversed = BooleanArray(n) { active[n - 1 - it] }
        val dist = distance(reversed)
        return DoubleArray(n) { dist[n - 1 - it] }
    }

    fun shift(x: DoubleArray, delta: Int): DoubleArray {
        val n = x.size
        if (n == 0) return DoubleArray(0)
        val maxIdx = n - 1
        return DoubleArray(n) { i -> x[(i + delta).coerceIn(0, maxIdx)] }
    }

    fun interpolate(x: DoubleArray, good: BooleanArray, defaultValue: Double): DoubleArray {
        val n = x.size
        var goodCount = 0
        for (g in good) if (g) goodCount++
        if (goodCount == 0) return DoubleArray(n) { defaultValue }

        val goodIdx = IntArray(goodCount)
        var pos = 0
        for (i in 0 until n) {
            if (good[i]) goodIdx[pos++] = i
        }

        val out = DoubleArray(n)
        val first = goodIdx[0]
        val firstVal = x[first]
        for (i in 0..first) out[i] = firstVal

        for (k in 0 until goodCount - 1) {
            val i0 = goodIdx[k]
            val i1 = goodIdx[k + 1]
            val v0 = x[i0]
            val dv = x[i1] - v0
            val span = (i1 - i0).toDouble()
            for (i in i0 until i1) {
                out[i] = v0 + ((i - i0).toDouble() / span) * dv
            }
        }

        val last = goodIdx[goodCount - 1]
        val lastVal = x[last]
        for (i in last until n) out[i] = lastVal
        return out
    }

    fun bands(x: DoubleArray, out: MutableList<DoubleArray>) {
        val sm3 = gaussianFilter1d(x, 3.0 * 0.132505)
        val sm15 = gaussianFilter1d(x, 15.0 * 0.132505)
        val sm45 = gaussianFilter1d(x, 45.0 * 0.132505)
        val sm60 = gaussianFilter1d(x, 60.0 * 0.132505)
        val sm120 = gaussianFilter1d(x, 120.0 * 0.132505)

        appendBand(sm3, sm15, 11, out)
        appendBand(sm15, sm45, 31, out)
        appendBand(sm60, sm120, 61, out)
    }

    private fun appendBand(
        lo: DoubleArray,
        hi: DoubleArray,
        width: Int,
        out: MutableList<DoubleArray>
    ) {
        val n = lo.size
        val band = DoubleArray(n) { lo[it] - hi[it] }
        val bandSq = DoubleArray(n) { band[it] * band[it] }
        val power = uniformFilter1d(bandSq, width)
        val logPower = DoubleArray(n) { ln(0.01 + power[it]) }
        out.add(zScore(band, 0.02))
        out.add(zScore(logPower, 0.1))
    }

    private fun searchSortedLeft(sorted: DoubleArray, target: Double): Int {
        var lo = 0
        var hi = sorted.size
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (sorted[mid] < target) lo = mid + 1 else hi = mid
        }
        return lo
    }

    private fun searchSortedRight(sorted: DoubleArray, target: Double): Int {
        var lo = 0
        var hi = sorted.size
        while (lo < hi) {
            val mid = (lo + hi) ushr 1
            if (sorted[mid] <= target) lo = mid + 1 else hi = mid
        }
        return lo
    }
}
