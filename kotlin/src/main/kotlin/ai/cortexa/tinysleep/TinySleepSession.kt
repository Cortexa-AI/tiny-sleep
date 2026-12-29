// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

package ai.cortexa.tinysleep

import kotlin.math.exp
import kotlin.math.ln1p
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

internal object TinySleepSession {
    private val EDGE_FEATURE_COLS = intArrayOf(6, 7, 16, 19, 23, 55, 60)
    private val TERMINAL_COLS = intArrayOf(7, 9, 6, 16, 17, 19, 20)
    private const val STAGER_OFFSET = 1
    private const val STAGER_PRIOR_INDEX = 23
    private const val AUX_OFFSET = 24
    private const val PRIOR_STRENGTH = 0.4

    fun edgeDesign(x0: FeatureMatrix, extended: Boolean): Array<Array<DoubleArray>> {
        val n = x0.rows
        val cols = x0.cols
        val data = x0.data
        val width = min(n / 2, 100)
        val outCols = if (extended) 48 else 33

        return Array(2) { end ->
            val design = Array(width) { DoubleArray(outCols) }
            for (i in 0 until width) {
                val ti = i.toDouble()
                val logT = ln1p(ti)
                design[i][0] = logT
                design[i][1] = sqrt(ti)
                design[i][2] = exp(-ti / 10.0)
                design[i][3] = end.toDouble()
                design[i][4] = end.toDouble() * logT
            }

            var colOffset = 5
            for (j in EDGE_FEATURE_COLS) {
                val v = extractColumn(data, n, cols, j, reverse = end == 1)
                val m13 = TinySleepFilters.uniformFilter1d(v, 13)
                val m9 = TinySleepFilters.uniformFilter1d(v, 9)
                val back4 = TinySleepFilters.shift(m9, -4)
                val fwd4 = TinySleepFilters.shift(m9, 4)
                for (i in 0 until width) {
                    design[i][colOffset] = v[i]
                    design[i][colOffset + 1] = m13[i]
                    design[i][colOffset + 2] = back4[i]
                    design[i][colOffset + 3] = fwd4[i]
                }
                colOffset += 4
            }

            if (extended) {
                val c15 = extractColumn(data, n, cols, 15, reverse = end == 1)
                val c18 = extractColumn(data, n, cols, 18, reverse = end == 1)
                val moving = DoubleArray(n) { i ->
                    max(((c15[i] - 0.25) * 2.0).coerceIn(0.0, 1.0), c18[i])
                }
                val c7 = extractColumn(data, n, cols, 7, reverse = end == 1)
                val med7 = TinySleepFilters.median(c7)
                val hr = DoubleArray(n) { c7[it] - med7 }
                val c9 = extractColumn(data, n, cols, 9, reverse = end == 1)
                val c11 = extractColumn(data, n, cols, 11, reverse = end == 1)

                for (v in arrayOf(hr, moving, c9, c11)) {
                    val m31 = TinySleepFilters.uniformFilter1d(v, 31)
                    val m17 = TinySleepFilters.uniformFilter1d(v, 17)
                    val m17Fwd12 = TinySleepFilters.shift(m17, 12)
                    var cum = 0.0
                    for (i in 0 until width) {
                        cum += v[i]
                        design[i][colOffset] = m31[i]
                        design[i][colOffset + 1] = cum / (i + 1).toDouble()
                        design[i][colOffset + 2] = m17Fwd12[i] - m17[i]
                    }
                    colOffset += 3
                }
                val mov11 = TinySleepFilters.uniformFilter1d(moving, 11)
                val mov15 = TinySleepFilters.uniformFilter1d(moving, 15)
                for (i in 0 until width) {
                    design[i][colOffset] = mov11[i] * hr[i]
                    design[i][colOffset + 1] = end.toDouble() * hr[i]
                    design[i][colOffset + 2] = end.toDouble() * mov15[i]
                }
            }
            design
        }
    }

    fun terminalScore(
        x0: FeatureMatrix,
        jointWeight: SleepTensor,
        hrWeight: SleepTensor
    ): DoubleArray {
        val n = x0.rows
        val cols = x0.cols
        val data = x0.data
        val jw = jointWeight.values
        val hw = hrWeight.values
        val width = min(100, n / 2)

        return DoubleArray(width) { i ->
            val base = (n - 1 - i) * cols
            val valid = data[base + 21] > 0f
            val raw = if (valid) {
                var acc = jw[7].toDouble()
                for (k in 0 until 7) {
                    acc += data[base + TERMINAL_COLS[k]].toDouble() * jw[k].toDouble()
                }
                acc
            } else {
                var acc = hw[3].toDouble()
                for (k in 0 until 3) {
                    acc += data[base + TERMINAL_COLS[k]].toDouble() * hw[k].toDouble()
                }
                acc
            }
            raw.coerceIn(-2.0, 2.0)
        }
    }

    fun predictSession(
        input: SleepInput,
        weights: List<SleepTensor>
    ): SleepPrediction {
        val n = input.minuteCount
        val x0 = TinySleepSignals.features(input, TinySleepBasis.BANDS)
        val gate = weights[0].values
        val extended = gate.size > 34
        val design = edgeDesign(x0, extended = extended)
        val width = design[0].size
        val gateBias = gate[gate.size - 1].toDouble()

        val prob = Array(2) { end ->
            DoubleArray(width) { i ->
                val row = design[end][i]
                var z = gateBias
                for (c in row.indices) {
                    z += row[c] * gate[c].toDouble()
                }
                expit(z)
            }
        }

        val xAux = TinySleepSignals.features(input, TinySleepBasis.CADENCE)
        val fullLogits = TinySleepInference.tcnLogits(xAux, weights, offset = AUX_OFFSET)
        val rowProbs = DoubleArray(TinySleepInference.NUM_CLASSES)
        val wake = DoubleArray(n) { t ->
            TinySleepInference.softmax4(
                logits = fullLogits,
                srcOffset = t * TinySleepInference.NUM_CLASSES,
                dest = rowProbs
            )
            rowProbs[0].coerceIn(0.01, 0.99)
        }

        for (i in 0 until width) {
            prob[0][i] = 0.5 * (prob[0][i] + wake[i])
            prob[1][i] = 0.5 * (prob[1][i] + wake[n - 1 - i])
        }

        var bestStartIdx = 0
        var bestStartCost = 0.0
        var runningCost = 0.0
        for (i in 0 until width) {
            runningCost += 1.0 - 2.0 * prob[0][i]
            if (runningCost < bestStartCost) {
                bestStartCost = runningCost
                bestStartIdx = i + 1
            }
        }
        val cropStart = bestStartIdx

        val score = terminalScore(x0, weights[weights.size - 2], weights[weights.size - 1])
        val revValid = extractColumn(x0.data, n, x0.cols, 21, reverse = true)
        val covFull = TinySleepFilters.uniformFilter1d(revValid, 15)

        var bestTailIdx = 0
        var bestTailLike = 0.0
        var runningLike = 0.0
        for (i in 0 until width) {
            val cov = covFull[i]
            val like = (1.0 - cov) * (score[i] - 0.15) + cov * (4.0 * prob[1][i] - 2.0)
            runningLike += like
            if (runningLike > bestTailLike) {
                bestTailLike = runningLike
                bestTailIdx = i + 1
            }
        }
        val cropEnd = n - bestTailIdx

        val path = IntArray(n)
        if (cropEnd - cropStart >= 2) {
            val croppedInput = input.slice(cropStart, cropEnd)
            val xCropped = TinySleepSignals.features(croppedInput, TinySleepBasis.EDGE)
            val logits = TinySleepInference.fusionLogits(
                xCropped,
                weights,
                offset = STAGER_OFFSET
            )
            logits[0] = Float.NEGATIVE_INFINITY
            logits[(xCropped.rows - 1) * TinySleepStager.NUM_CLASSES] = Float.NEGATIVE_INFINITY

            val decoded = TinySleepInference.decodeMarginal(
                logits = logits,
                rows = xCropped.rows,
                prior = weights[STAGER_PRIOR_INDEX],
                strength = PRIOR_STRENGTH
            )
            decoded.copyInto(path, destinationOffset = cropStart)
        }

        return SleepPrediction(
            model = SleepModelId.BC_F,
            stageIndices = path,
            cropStart = cropStart,
            cropEnd = cropEnd
        )
    }

    private fun extractColumn(
        data: FloatArray,
        rows: Int,
        cols: Int,
        colIdx: Int,
        reverse: Boolean
    ): DoubleArray = DoubleArray(rows) { r ->
        val srcRow = if (reverse) rows - 1 - r else r
        data[srcRow * cols + colIdx].toDouble()
    }

    private fun expit(z: Double): Double = if (z >= 0.0) {
        1.0 / (1.0 + exp(-z))
    } else {
        val e = exp(z)
        e / (1.0 + e)
    }
}
