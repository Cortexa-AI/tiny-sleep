// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

package ai.cortexa.tinysleep

import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sqrt

internal enum class TinySleepBasis {
    BANDS,
    CONTEXT,
    CADENCE,
    EDGE,
    DYNAMICS
}

internal data class FeatureMatrix(val rows: Int, val cols: Int, val data: FloatArray)

internal object TinySleepSignals {
    private val FOUR_BYTE_CLOCK_COLS = setOf(0, 1, 2, 3, 4, 41, 42, 77, 78, 79, 80)
    private val HR_ONLY_CLOCK_COLS = setOf(0, 1, 2, 3, 4, 27, 28, 38, 39, 40, 41)
    private val COARSE_HR_COLS = setOf(
        5, 6, 7, 8, 9, 29, 30, 31, 37, 39, 44, 46, 48, 50,
        90, 91, 92, 95, 104, 105, 106, 107
    )

    private data class HeartRateSignals(
        val n: Int,
        val t: DoubleArray,
        val left: DoubleArray,
        val pressure: DoubleArray,
        val goodFloat: DoubleArray,
        val hr: DoubleArray,
        val h: DoubleArray,
        val h5: DoubleArray,
        val h13: DoubleArray,
        val h61: DoubleArray,
        val v5: DoubleArray,
        val v13: DoubleArray,
        val diff: DoubleArray,
        val dv: DoubleArray,
        val zV13: DoubleArray,
        val zDv: DoubleArray
    )

    private data class MotionSignals(
        val n: Int,
        val mFilled: DoubleArray,
        val ok: BooleanArray,
        val bi: BooleanArray,
        val act: DoubleArray,
        val spike: DoubleArray,
        val burst: BooleanArray,
        val a5: DoubleArray,
        val a17: DoubleArray,
        val b: DoubleArray,
        val b5: DoubleArray,
        val b13: DoubleArray,
        val b61: DoubleArray,
        val zB5: DoubleArray,
        val zB13: DoubleArray
    )

    fun features(input: SleepInput, basis: TinySleepBasis): FeatureMatrix {
        val hr = computeHeartRateSignals(input.hrSpot)
        val motion = computeMotionSignals(input, hr.n)
        val out = ArrayList<DoubleArray>(170)

        baseHeartRateColumns(hr, out)
        if (motion != null) baseMotionColumns(motion, out)
        extendedHeartRateColumns(hr, out)
        if (motion != null) extendedMotionColumns(hr, motion, out)

        if (basis != TinySleepBasis.BANDS) {
            appendContext(hr, out)
            if (motion != null) appendMotionContext(hr, motion, out)

            if (basis != TinySleepBasis.CONTEXT) {
                val hrSupport = applySupportMasking(hr, motion, basis, out)

                if (basis == TinySleepBasis.EDGE) {
                    val nonNullMotion = requireNotNull(motion) {
                        "TinySleepBasis.EDGE requires motion and IBI signals"
                    }
                    edgeColumns(hr, nonNullMotion, out)
                }
                if (basis == TinySleepBasis.DYNAMICS) {
                    for (col in fastDynamics(hr.h)) {
                        out.add(
                            DoubleArray(hr.n) { i ->
                                if (hrSupport[i] < 0.65) Double.NaN else col[i]
                            }
                        )
                    }
                }
            }
        }

        val numCols = out.size
        val packed = FloatArray(hr.n * numCols)
        for (c in 0 until numCols) {
            val col = out[c]
            for (r in 0 until hr.n) {
                packed[r * numCols + c] = col[r].toFloat()
            }
        }
        return FeatureMatrix(rows = hr.n, cols = numCols, data = packed)
    }

    private fun computeHeartRateSignals(raw: DoubleArray): HeartRateSignals {
        val n = raw.size
        val t = DoubleArray(n) { it.toDouble() }
        val left = DoubleArray(n) { (n - 1 - it).toDouble() }
        val pressure = DoubleArray(n) { exp(-t[it] / 150.0) }
        val good = BooleanArray(n) { raw[it] >= 30.0 && raw[it] < 250.0 }
        val goodFloat = DoubleArray(n) { if (good[it]) 1.0 else 0.0 }
        val hr = TinySleepFilters.interpolate(raw, good, 60.0)

        val hrSorted = hr.copyOf()
        hrSorted.sort()
        val p20 = TinySleepFilters.percentileSorted(hrSorted, 20.0)
        val med = TinySleepFilters.percentileSorted(hrSorted, 50.0)
        val p80 = TinySleepFilters.percentileSorted(hrSorted, 80.0)
        val hrScale = max(p80 - p20, 2.0)
        val h = DoubleArray(n) { ((hr[it] - med) / hrScale).coerceIn(-2.5, 3.5) }

        val h5 = TinySleepFilters.uniformFilter1d(h, 5)
        val h13 = TinySleepFilters.uniformFilter1d(h, 13)
        val h61 = TinySleepFilters.uniformFilter1d(h, 61)
        val sdHr5 = TinySleepFilters.rollingStd(hr, 5)
        val sdHr13 = TinySleepFilters.rollingStd(hr, 13)
        val v5 = DoubleArray(n) { ln(0.65 + sdHr5[it]) }
        val v13 = DoubleArray(n) { ln(0.65 + sdHr13[it]) }
        val diff = DoubleArray(n) { i -> if (i == 0) 0.0 else abs(hr[i] - hr[i - 1]) }
        val diffMean11 = TinySleepFilters.uniformFilter1d(diff, 11)
        val dv = DoubleArray(n) { ln(0.8 + diffMean11[it]) }
        val zV13 = TinySleepFilters.zScore(v13, 0.1)
        val zDv = TinySleepFilters.zScore(dv, 0.1)

        return HeartRateSignals(
            n = n,
            t = t,
            left = left,
            pressure = pressure,
            goodFloat = goodFloat,
            hr = hr,
            h = h,
            h5 = h5,
            h13 = h13,
            h61 = h61,
            v5 = v5,
            v13 = v13,
            diff = diff,
            dv = dv,
            zV13 = zV13,
            zDv = zDv
        )
    }

    private fun computeMotionSignals(input: SleepInput, n: Int): MotionSignals? {
        if (!input.hasMotionAndIbi) return null
        val rawM = requireNotNull(input.madU8)
        val spike = requireNotNull(input.spike)
        val rawIb = requireNotNull(input.ibiProxy)

        val ok = BooleanArray(n) { rawM[it] < 255.0 }
        val okValues = DoubleArray(ok.count { it })
        var okPos = 0
        for (i in 0 until n) {
            if (ok[i]) okValues[okPos++] = rawM[i]
        }
        val rawM0 = if (okValues.isNotEmpty()) TinySleepFilters.median(okValues) else 12.0
        val m0 = if (rawM0 > 0.0) rawM0 else 12.0
        val mFilled = DoubleArray(n) { i -> if (ok[i]) rawM[i] else m0 }
        val act = DoubleArray(n) { i -> ln(max(mFilled[i], 1e-6) / m0) }
        val burst = BooleanArray(n) { i -> act[i] > 0.7 || spike[i] > 0.0 }
        val a5 = TinySleepFilters.uniformFilter1d(act, 5)
        val a17 = TinySleepFilters.uniformFilter1d(act, 17)
        val bi = BooleanArray(n) { rawIb[it] < 255.0 }
        val ibInterp = TinySleepFilters.interpolate(rawIb, bi, 15.0)
        val b = DoubleArray(n) { ln(4.0 + ibInterp[it]) }
        val b5 = TinySleepFilters.uniformFilter1d(b, 5)
        val b13 = TinySleepFilters.uniformFilter1d(b, 13)
        val b61 = TinySleepFilters.uniformFilter1d(b, 61)
        val zB5 = TinySleepFilters.zScore(b5, 0.1)
        val zB13 = TinySleepFilters.zScore(b13, 0.1)

        return MotionSignals(
            n = n,
            mFilled = mFilled,
            ok = ok,
            bi = bi,
            act = act,
            spike = spike,
            burst = burst,
            a5 = a5,
            a17 = a17,
            b = b,
            b5 = b5,
            b13 = b13,
            b61 = b61,
            zB5 = zB5,
            zB13 = zB13
        )
    }

    private fun baseHeartRateColumns(hr: HeartRateSignals, out: MutableList<DoubleArray>) {
        val n = hr.n
        out.add(DoubleArray(n) { hr.t[it] / n.toDouble() })
        out.add(DoubleArray(n) { hr.t[it] / 480.0 })
        out.add(hr.pressure)
        out.add(DoubleArray(n) { exp(-hr.t[it] / 10.0) })
        out.add(DoubleArray(n) { exp(-hr.left[it] / 8.0) })
        out.add(hr.h)
        out.add(hr.h5)
        out.add(hr.h13)
        out.add(DoubleArray(n) { hr.h5[it] - hr.h61[it] })
        out.add(TinySleepFilters.rank(hr.h13))
        out.add(hr.v5)
        out.add(hr.v13)
        out.add(TinySleepFilters.rank(hr.v13))
        out.add(hr.zDv)
        out.add(hr.goodFloat)
    }

    private fun baseMotionColumns(motion: MotionSignals, out: MutableList<DoubleArray>) {
        val n = motion.n
        out.add(motion.act)
        out.add(motion.a5)
        out.add(motion.a17)
        out.add(motion.spike)
        out.add(TinySleepFilters.uniformFilter1d(motion.spike, 5))
        out.add(TinySleepFilters.uniformFilter1d(motion.spike, 17))
        out.add(DoubleArray(n) { if (motion.ok[it]) 1.0 else 0.0 })
        out.add(TinySleepFilters.zScore(motion.b))
        out.add(motion.zB5)
        out.add(motion.zB13)
        out.add(DoubleArray(n) { motion.b5[it] - motion.b61[it] })
        out.add(TinySleepFilters.rank(motion.b13))
        out.add(TinySleepFilters.rollingStd(motion.b, 9))
        out.add(DoubleArray(n) { if (motion.bi[it]) 1.0 else 0.0 })
    }

    private fun extendedHeartRateColumns(hr: HeartRateSignals, out: MutableList<DoubleArray>) {
        val n = hr.n
        val g = TinySleepFilters.gaussianFilter1d(hr.h, 2.0)
        val d = TinySleepFilters.gradient(g)
        val v5Mean61 = TinySleepFilters.uniformFilter1d(hr.v5, 61)
        val hMean121 = TinySleepFilters.uniformFilter1d(hr.h, 121)
        val dvMean61 = TinySleepFilters.uniformFilter1d(hr.dv, 61)

        out.add(d)
        out.add(TinySleepFilters.gradient(d))
        out.add(TinySleepFilters.gradient(hr.h13))
        out.add(DoubleArray(n) { ln1p(hr.diff[it]) })
        out.add(TinySleepFilters.zScore(hr.v5, 0.1))
        out.add(hr.zV13)
        out.add(TinySleepFilters.rank(hr.dv))
        out.add(DoubleArray(n) { hr.v5[it] - v5Mean61[it] })
        out.add(DoubleArray(n) { hr.h13[it] - hMean121[it] })
        out.add(DoubleArray(n) { hr.dv[it] - dvMean61[it] })
        out.add(DoubleArray(n) { hr.pressure[it] * hr.h5[it] })
        out.add(DoubleArray(n) { hr.pressure[it] * hr.zV13[it] })
        out.add(DoubleArray(n) { exp(-hr.t[it] / 45.0) })
        out.add(DoubleArray(n) { exp(-hr.left[it] / 25.0) })
        out.add(DoubleArray(n) { hr.h5[it] * hr.h5[it] })
        out.add(DoubleArray(n) { hr.zV13[it] * hr.h5[it] })
        out.add(DoubleArray(n) { hr.h[it] - hr.h5[it] })
        TinySleepFilters.bands(hr.h, out)
    }

    private fun extendedMotionColumns(
        hr: HeartRateSignals,
        motion: MotionSignals,
        out: MutableList<DoubleArray>
    ) {
        val n = motion.n
        val expBOverM = DoubleArray(n) { exp(motion.b[it]) / (1.0 + motion.mFilled[it]) }
        val gradB = TinySleepFilters.gradient(motion.b)
        val absGradB = DoubleArray(n) { abs(gradB[it]) }
        val actCap = DoubleArray(n) { min(motion.act[it], 0.4) }
        val burstFloat = DoubleArray(n) { if (motion.burst[it]) 1.0 else 0.0 }
        val burstDensity = TinySleepFilters.uniformFilter1d(burstFloat, 7)

        out.add(TinySleepFilters.gradient(motion.act))
        out.add(TinySleepFilters.gradient(motion.a5))
        out.add(TinySleepFilters.distance(motion.burst))
        out.add(TinySleepFilters.distanceReverse(motion.burst))
        out.add(DoubleArray(n) { ln1p(expBOverM[it]) })
        out.add(TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(expBOverM, 9)))
        out.add(DoubleArray(n) { motion.b5[it] - motion.b13[it] })
        out.add(TinySleepFilters.zScore(TinySleepFilters.rollingStd(motion.b, 9), 0.05))
        out.add(TinySleepFilters.rank(TinySleepFilters.rollingStd(motion.b, 13)))
        out.add(
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(absGradB, 11), 0.02)
        )
        out.add(DoubleArray(n) { motion.a5[it] * hr.h5[it] })
        out.add(DoubleArray(n) { motion.a5[it] * motion.zB5[it] })
        out.add(DoubleArray(n) { hr.pressure[it] * motion.a5[it] })
        out.add(DoubleArray(n) { hr.pressure[it] * motion.zB13[it] })
        out.add(DoubleArray(n) { motion.zB13[it] * hr.zV13[it] })
        out.add(DoubleArray(n) { hr.h5[it] * motion.zB5[it] })
        out.add(actCap)
        out.add(TinySleepFilters.uniformFilter1d(actCap, 9))
        out.add(DoubleArray(n) { ln(1.0 + burstDensity[it] * 7.0) })
        TinySleepFilters.bands(motion.b, out)
    }

    private fun applySupportMasking(
        hr: HeartRateSignals,
        motion: MotionSignals?,
        basis: TinySleepBasis,
        out: MutableList<DoubleArray>
    ): DoubleArray {
        val n = hr.n
        val hasMotion = motion != null
        val hrMean15 = TinySleepFilters.uniformFilter1d(hr.goodFloat, 15)
        val hrSupport = DoubleArray(n) { min(1.0, hrMean15[it] / 0.8) }
        val motionSupport = if (motion != null) {
            val okBi = DoubleArray(n) { if (motion.ok[it] && motion.bi[it]) 1.0 else 0.0 }
            val okBiMean15 = TinySleepFilters.uniformFilter1d(okBi, 15)
            DoubleArray(n) { min(1.0, okBiMean15[it] / 0.8) }
        } else {
            hrSupport
        }
        val coarseHrSupport = if (
            basis == TinySleepBasis.CADENCE || basis == TinySleepBasis.EDGE
        ) {
            val hrMean21 = TinySleepFilters.uniformFilter1d(hr.goodFloat, 21)
            DoubleArray(n) { min(1.0, hrMean21[it] / 0.15) }
        } else {
            null
        }

        val clock = if (hasMotion) FOUR_BYTE_CLOCK_COLS else HR_ONLY_CLOCK_COLS
        for (j in out.indices) {
            if (j in clock) continue
            val isCardiac = if (hasMotion) {
                j in 5..14 || j in 29..51 || j in 77..115
            } else {
                true
            }
            val support = if (coarseHrSupport != null && j in COARSE_HR_COLS) {
                coarseHrSupport
            } else if (isCardiac) {
                hrSupport
            } else {
                motionSupport
            }
            val col = out[j]
            out[j] = DoubleArray(n) { i ->
                if (support[i] < 0.65) Double.NaN else col[i]
            }
        }
        return hrSupport
    }

    private fun edgeColumns(
        hr: HeartRateSignals,
        motion: MotionSignals,
        out: MutableList<DoubleArray>
    ) {
        val n = hr.n
        val moving = DoubleArray(n) { i ->
            val a = ((motion.act[i] - 0.25) * 2.0).coerceIn(0.0, 1.0)
            max(a, motion.spike[i])
        }
        val hSlow = TinySleepFilters.uniformFilter1d(hr.h, 25)
        val rankHSlow = TinySleepFilters.rank(hSlow)
        val mov15 = TinySleepFilters.uniformFilter1d(moving, 15)
        for (dist in arrayOf(hr.t, hr.left)) {
            val decay = DoubleArray(n) { exp(-dist[it] / 40.0) }
            out.add(DoubleArray(n) { decay[it] * hSlow[it] })
            out.add(DoubleArray(n) { decay[it] * mov15[it] })
            out.add(DoubleArray(n) { decay[it] * rankHSlow[it] })
            out.add(DoubleArray(n) { decay[it] * hr.h5[it] })
            out.add(DoubleArray(n) { decay[it] * hr.zV13[it] })
        }
        val h11 = TinySleepFilters.uniformFilter1d(hr.h, 11)
        val h31 = TinySleepFilters.uniformFilter1d(hr.h, 31)
        val h31Fwd = TinySleepFilters.shift(h31, 24)
        val h31Back = TinySleepFilters.shift(h31, -24)
        val mov13 = TinySleepFilters.uniformFilter1d(moving, 13)
        out.add(DoubleArray(n) { h11[it] - h31Fwd[it] })
        out.add(DoubleArray(n) { h11[it] - h31Back[it] })
        out.add(TinySleepFilters.shift(mov13, 6))
        out.add(TinySleepFilters.shift(mov13, -6))
    }

    private fun appendContext(signals: HeartRateSignals, out: MutableList<DoubleArray>) {
        val n = signals.n
        val t = signals.t
        val left = signals.left
        val h = signals.h
        val hr = signals.hr
        val v5 = signals.v5
        val v13 = signals.v13
        val zV13 = signals.zV13
        val dv = signals.dv
        val zDv = signals.zDv
        val diff = signals.diff
        val h7 = TinySleepFilters.gaussianFilter1d(h, 2.5)
        val g125 = TinySleepFilters.gaussianFilter1d(h, 1.25)
        val rapid = DoubleArray(n) { abs(h[it] - g125[it]) }
        val rapid11 = TinySleepFilters.uniformFilter1d(rapid, 11)
        val rv = DoubleArray(n) { ln(0.025 + rapid11[it]) }
        val rvMean45 = TinySleepFilters.uniformFilter1d(rv, 45)
        val local = TinySleepFilters.uniformFilter1d(h, 41)
        val g12 = TinySleepFilters.gaussianFilter1d(h, 1.2)
        val hMean101 = TinySleepFilters.uniformFilter1d(h, 101)
        val g8 = TinySleepFilters.gaussianFilter1d(h, 8.0)
        val h7MinusLocalSq = DoubleArray(n) {
            val delta = h7[it] - local[it]
            delta * delta
        }
        val hMean151 = TinySleepFilters.uniformFilter1d(h, 151)
        val sdH11 = TinySleepFilters.rollingStd(h, 11)
        val sdH41 = TinySleepFilters.rollingStd(h, 41)
        val sdH5 = TinySleepFilters.rollingStd(h, 5)
        val sdH19 = TinySleepFilters.rollingStd(h, 19)
        val sdH25 = TinySleepFilters.rollingStd(h, 25)
        val sdHr7 = TinySleepFilters.rollingStd(hr, 7)

        out.add(DoubleArray(n) { exp(-t[it] / 2.0) })
        out.add(DoubleArray(n) { exp(-left[it] / 2.0) })
        out.add(
            DoubleArray(n) {
                val u = (t[it] - 40.0) / 35.0
                exp(-(u * u))
            }
        )
        out.add(
            DoubleArray(n) {
                val u = (t[it] - 90.0) / 30.0
                exp(-(u * u))
            }
        )
        out.add(TinySleepFilters.zScore(TinySleepFilters.gaussianFilter1d(v5, 3.0), 0.1))
        out.add(TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(v13, 31), 0.1))
        out.add(TinySleepFilters.zScore(rv, 0.1))
        out.add(DoubleArray(n) { rv[it] - rvMean45[it] })
        out.add(TinySleepFilters.zScore(DoubleArray(n) { ln(0.5 + sdHr7[it]) }, 0.1))
        out.add(
            TinySleepFilters.zScore(
                TinySleepFilters.uniformFilter1d(DoubleArray(n) { sqrt(diff[it]) }, 5),
                0.1
            )
        )
        out.add(
            TinySleepFilters.zScore(
                TinySleepFilters.uniformFilter1d(DoubleArray(n) { min(diff[it], 6.0) }, 17),
                0.1
            )
        )
        out.add(TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(rapid, 5)))
        out.add(TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(rapid, 21)))
        out.add(TinySleepFilters.zScore(DoubleArray(n) { g12[it] - local[it] }))
        out.add(TinySleepFilters.zScore(DoubleArray(n) { local[it] - hMean101[it] }))
        out.add(TinySleepFilters.zScore(DoubleArray(n) { h7[it] - g8[it] }))
        out.add(TinySleepFilters.zScore(h7MinusLocalSq))
        out.add(TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(h7MinusLocalSq, 21)))
        out.add(TinySleepFilters.zScore(DoubleArray(n) { h7[it] - hMean151[it] }))
        out.add(
            TinySleepFilters.zScore(
                DoubleArray(n) { ln(0.01 + sdH11[it]) - ln(0.01 + sdH41[it]) },
                0.15
            )
        )
        out.add(
            TinySleepFilters.zScore(
                DoubleArray(n) { ln(0.01 + sdH5[it]) - ln(0.01 + sdH19[it]) },
                0.15
            )
        )
        out.add(
            TinySleepFilters.zScore(
                TinySleepFilters.uniformFilter1d(DoubleArray(n) { max(h[it] - h7[it], 0.0) }, 13)
            )
        )
        out.add(
            TinySleepFilters.zScore(
                TinySleepFilters.uniformFilter1d(DoubleArray(n) { max(h7[it] - h[it], 0.0) }, 13)
            )
        )
        out.add(TinySleepFilters.zScore(DoubleArray(n) { v13[it] - dv[it] }, 0.1))
        out.add(TinySleepFilters.zScore(DoubleArray(n) { v5[it] - dv[it] }, 0.1))
        out.add(TinySleepFilters.zScore(DoubleArray(n) { ln(0.1 + sdH25[it]) }))
        out.add(
            TinySleepFilters.zScore(
                TinySleepFilters.uniformFilter1d(
                    DoubleArray(n) { if (diff[it] > 6.0) 1.0 else 0.0 },
                    11
                )
            )
        )

        for (x in arrayOf(h7, zV13, zDv)) {
            for (lag in intArrayOf(8, 24)) {
                val back = TinySleepFilters.shift(x, -lag)
                val fwd = TinySleepFilters.shift(x, lag)
                out.add(DoubleArray(n) { x[it] - back[it] })
                out.add(DoubleArray(n) { x[it] - fwd[it] })
            }
        }
    }

    private fun appendMotionContext(
        hr: HeartRateSignals,
        motion: MotionSignals,
        out: MutableList<DoubleArray>
    ) {
        val n = motion.n
        val act = motion.act
        val spike = motion.spike
        val b = motion.b
        val ok = motion.ok
        val bi = motion.bi
        val h = hr.h
        val q = DoubleArray(n) { act[it].coerceIn(-0.5, 0.35) }
        val a = DoubleArray(n) { ((act[it] - 0.26) * 2.0).coerceIn(0.0, 1.0) }
        val strong = DoubleArray(n) { max(spike[it], a[it]) }
        val flat = TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(q, 9), 0.04)
        val quietBNum = TinySleepFilters.uniformFilter1d(
            DoubleArray(n) { if (strong[it] > 0.5) 0.0 else b[it] },
            9
        )
        val strongGt05 = TinySleepFilters.uniformFilter1d(
            DoubleArray(n) { if (strong[it] > 0.5) 1.0 else 0.0 },
            9
        )
        val quietIbi = DoubleArray(n) {
            quietBNum[it] / max(0.125, 1.0 - strongGt05[it])
        }
        val gradQ = TinySleepFilters.gradient(q)
        val absGradQ = DoubleArray(n) { abs(gradQ[it]) }
        val strongActive = BooleanArray(n) { strong[it] > 0.2 }
        val bMean5 = TinySleepFilters.uniformFilter1d(b, 5)
        val bMean21 = TinySleepFilters.uniformFilter1d(b, 21)
        val bMean81 = TinySleepFilters.uniformFilter1d(b, 81)
        val hMean21 = TinySleepFilters.uniformFilter1d(h, 21)

        out.add(q)
        out.add(TinySleepFilters.zScore(q, 0.05))
        out.add(flat)
        out.add(TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(q, 21), 0.04))
        out.add(TinySleepFilters.zScore(TinySleepFilters.rollingStd(q, 9), 0.025))
        out.add(TinySleepFilters.zScore(TinySleepFilters.rollingStd(q, 21), 0.025))
        out.add(TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(absGradQ, 9), 0.02))
        out.add(a)
        out.add(strong)
        out.add(TinySleepFilters.distance(strongActive))
        out.add(TinySleepFilters.distanceReverse(strongActive))
        out.add(TinySleepFilters.uniformFilter1d(strong, 3))
        out.add(TinySleepFilters.uniformFilter1d(strong, 11))
        out.add(TinySleepFilters.uniformFilter1d(strong, 33))
        out.add(
            TinySleepFilters.uniformFilter1d(DoubleArray(n) { if (bi[it]) 1.0 else 0.0 }, 9)
        )
        out.add(
            TinySleepFilters.uniformFilter1d(DoubleArray(n) { if (ok[it]) 1.0 else 0.0 }, 9)
        )
        out.add(
            TinySleepFilters.zScore(
                TinySleepFilters.uniformFilter1d(DoubleArray(n) { abs(b[it] - bMean5[it]) }, 11),
                0.025
            )
        )
        out.add(TinySleepFilters.zScore(quietIbi, 0.1))
        out.add(TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(b, 3), 0.1))
        out.add(TinySleepFilters.zScore(DoubleArray(n) { bMean21[it] - bMean81[it] }, 0.1))
        out.add(TinySleepFilters.zScore(DoubleArray(n) { bMean5[it] - bMean21[it] }, 0.05))
        out.add(
            TinySleepFilters.zScore(
                TinySleepFilters.uniformFilter1d(
                    DoubleArray(n) { (b[it] - bMean21[it]) * (h[it] - hMean21[it]) },
                    11
                ),
                0.02
            )
        )

        val strong7 = TinySleepFilters.uniformFilter1d(strong, 7)
        val zBMean9 = TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(b, 9), 0.1)
        for (x in arrayOf(strong7, flat, zBMean9)) {
            for (lag in intArrayOf(6, 20)) {
                val back = TinySleepFilters.shift(x, -lag)
                val fwd = TinySleepFilters.shift(x, lag)
                out.add(DoubleArray(n) { x[it] - back[it] })
                out.add(DoubleArray(n) { x[it] - fwd[it] })
            }
        }
    }

    private fun fastDynamics(h: DoubleArray): List<DoubleArray> {
        val n = h.size
        val g3 = TinySleepFilters.gaussianFilter1d(h, 3.0)
        val a = DoubleArray(n) { h[it] - g3[it] }
        val prev = TinySleepFilters.shift(a, -1)
        val nxt = TinySleepFilters.shift(a, 1)
        val energy = DoubleArray(n) { abs(a[it] * a[it] - prev[it] * nxt[it]) }
        val g05 = TinySleepFilters.gaussianFilter1d(h, 0.5)
        val g2 = TinySleepFilters.gaussianFilter1d(h, 2.0)
        val g6 = TinySleepFilters.gaussianFilter1d(h, 6.0)
        val fastSq = DoubleArray(n) {
            val v = g05[it] - g2[it]
            v * v
        }
        val midSq = DoubleArray(n) {
            val v = g2[it] - g6[it]
            v * v
        }
        val a2 = DoubleArray(n) { a[it] * a[it] }
        val a3 = DoubleArray(n) { a2[it] * a[it] }
        val a4 = DoubleArray(n) { a2[it] * a2[it] }
        val aPrev = DoubleArray(n) { a[it] * prev[it] }
        val reversal = DoubleArray(n) { i ->
            val d = a[i] - prev[i]
            if (d * (nxt[i] - a[i]) < 0.0) 1.0 else 0.0
        }

        val cols = ArrayList<DoubleArray>(12)
        for (width in intArrayOf(9, 21)) {
            val power = TinySleepFilters.uniformFilter1d(a2, width)
            val meanEnergy = TinySleepFilters.uniformFilter1d(energy, width)
            val meanAPrev = TinySleepFilters.uniformFilter1d(aPrev, width)
            val meanRev = TinySleepFilters.uniformFilter1d(reversal, width)
            val meanFastSq = TinySleepFilters.uniformFilter1d(fastSq, width)
            val meanMidSq = TinySleepFilters.uniformFilter1d(midSq, width)
            val meanA3 = TinySleepFilters.uniformFilter1d(a3, width)
            val meanA4 = TinySleepFilters.uniformFilter1d(a4, width)

            cols.add(TinySleepFilters.zScore(DoubleArray(n) { ln(0.01 + meanEnergy[it]) }))
            cols.add(
                TinySleepFilters.zScore(DoubleArray(n) { meanAPrev[it] / (0.01 + power[it]) })
            )
            cols.add(TinySleepFilters.zScore(meanRev))
            cols.add(
                TinySleepFilters.zScore(
                    DoubleArray(n) { ln(0.01 + meanFastSq[it]) - ln(0.01 + meanMidSq[it]) }
                )
            )
            cols.add(
                TinySleepFilters.zScore(
                    DoubleArray(n) { meanA3[it] / (0.02 + power[it]).pow(1.5) }
                )
            )
            cols.add(
                TinySleepFilters.zScore(
                    DoubleArray(n) {
                        val denom = 0.02 + power[it]
                        meanA4[it] / (denom * denom)
                    }
                )
            )
        }
        return cols
    }
}
