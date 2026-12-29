// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

package ai.cortexa.tinysleep

import java.nio.file.Files
import java.nio.file.Path
import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max
import kotlin.math.tanh

internal object TinySleepInference {
    const val NUM_CLASSES = 4
    const val PRIOR_STRENGTH = 0.4
    private val TCN_DILATIONS = intArrayOf(1, 4, 12)
    private const val TCN_KERNEL_SIZE = 5
    const val TCN_TENSOR_COUNT = 11

    private val HR_PART_INDICES: IntArray = buildList {
        for (i in 0 until 15) add(i)
        for (i in 29 until 52) add(i)
        for (i in 77 until 116) add(i)
    }.toIntArray()

    fun symbolicLogits(x: FeatureMatrix, weight: SleepTensor): FloatArray {
        val rows = x.rows
        val cols = x.cols
        require(weight.shape.contentEquals(intArrayOf(cols + 1, 3))) {
            "Expected symbolic weight shape [${cols + 1}, 3], got ${weight.shape.contentToString()}"
        }
        val xVals = x.data
        val wVals = weight.values
        val biasBase = cols * 3
        val logits = FloatArray(rows * NUM_CLASSES)
        for (r in 0 until rows) {
            val xBase = r * cols
            val outBase = r * NUM_CLASSES
            for (cls in 0 until 3) {
                var acc = wVals[biasBase + cls]
                for (c in 0 until cols) {
                    acc += xVals[xBase + c] * wVals[c * 3 + cls]
                }
                logits[outBase + cls] = acc
            }
            logits[outBase + 3] = 0f
        }
        return logits
    }

    fun standardize(x: FeatureMatrix, norm: SleepTensor): FloatArray {
        val rows = x.rows
        val cols = x.cols
        val data = x.data
        val normVals = norm.values
        val out = FloatArray(rows * cols)
        for (r in 0 until rows) {
            val rowBase = r * cols
            for (c in 0 until cols) {
                val v = data[rowBase + c]
                out[rowBase + c] = if (v.isNaN()) {
                    0f
                } else {
                    ((v - normVals[c]) * normVals[cols + c]).coerceIn(-4f, 4f)
                }
            }
        }
        return out
    }

    fun tcnLogits(x: FeatureMatrix, weights: List<SleepTensor>, offset: Int): FloatArray {
        val n = x.rows
        val inCols = x.cols
        val norm = weights[offset]
        val stemW = weights[offset + 1]
        val stemB = weights[offset + 2]
        val width = stemW.shape[0]
        val stdX = standardize(x, norm)

        var h = FloatArray(n * width)
        val stemVals = stemW.values
        val stemBias = stemB.values
        for (t in 0 until n) {
            val xBase = t * inCols
            val hBase = t * width
            for (o in 0 until width) {
                var acc = stemBias[o]
                val wBase = o * inCols
                for (c in 0 until inCols) {
                    acc += stdX[xBase + c] * stemVals[wBase + c]
                }
                h[hBase + o] = tanh(acc)
            }
        }

        var nextH = FloatArray(n * width)
        for (blockIdx in TCN_DILATIONS.indices) {
            val dilation = TCN_DILATIONS[blockIdx]
            val convW = weights[offset + 3 + blockIdx * 2].values
            val convB = weights[offset + 4 + blockIdx * 2].values

            for (t in 0 until n) {
                val outBase = t * width
                for (o in 0 until width) {
                    var acc = convB[o]
                    for (k in 0 until TCN_KERNEL_SIZE) {
                        val srcT = t + (k - 2) * dilation
                        if (srcT !in 0 until n) continue
                        val srcBase = srcT * width
                        val oBase = o * width * TCN_KERNEL_SIZE + k
                        var sum = 0f
                        for (c in 0 until width) {
                            sum += h[srcBase + c] * convW[oBase + c * TCN_KERNEL_SIZE]
                        }
                        acc += sum
                    }
                    nextH[outBase + o] = h[outBase + o] + tanh(acc)
                }
            }
            val tmp = h
            h = nextH
            nextH = tmp
        }

        val headW = weights[offset + 9].values
        val headB = weights[offset + 10].values
        val logits = FloatArray(n * NUM_CLASSES)
        for (t in 0 until n) {
            val hBase = t * width
            val lBase = t * NUM_CLASSES
            for (k in 0 until NUM_CLASSES) {
                var acc = headB[k]
                val wBase = k * width
                for (c in 0 until width) {
                    acc += h[hBase + c] * headW[wBase + c]
                }
                logits[lBase + k] = acc
            }
        }
        return logits
    }

    fun hrPart(x: FeatureMatrix): FeatureMatrix {
        val rows = x.rows
        val srcCols = x.cols
        val dstCols = HR_PART_INDICES.size
        val src = x.data
        val dst = FloatArray(rows * dstCols)
        for (r in 0 until rows) {
            val srcBase = r * srcCols
            val dstBase = r * dstCols
            for (c in 0 until dstCols) {
                dst[dstBase + c] = src[srcBase + HR_PART_INDICES[c]]
            }
        }
        return FeatureMatrix(rows = rows, cols = dstCols, data = dst)
    }

    fun fusionLogits(x: FeatureMatrix, weights: List<SleepTensor>, offset: Int): FloatArray {
        val joint = tcnLogits(x, weights, offset = offset)
        val hr = tcnLogits(hrPart(x), weights, offset = offset + TCN_TENSOR_COUNT)
        val n = x.rows
        for (t in 0 until n) {
            val base = t * NUM_CLASSES
            val j1 = joint[base + 1].toDouble()
            val j2 = joint[base + 2].toDouble()
            val j3 = joint[base + 3].toDouble()
            val s1 = 0.5 * (j1 + hr[base + 1].toDouble())
            val s2 = 0.5 * (j2 + hr[base + 2].toDouble())
            val s3 = 0.5 * (j3 + hr[base + 3].toDouble())

            val sMax = max(s1, max(s2, s3))
            val logZSleep = sMax + ln(exp(s1 - sMax) + exp(s2 - sMax) + exp(s3 - sMax))
            val jMax = max(j1, max(j2, j3))
            val logZJoint = jMax + ln(exp(j1 - jMax) + exp(j2 - jMax) + exp(j3 - jMax))
            val shift = logZJoint - logZSleep

            joint[base + 1] = (s1 + shift).toFloat()
            joint[base + 2] = (s2 + shift).toFloat()
            joint[base + 3] = (s3 + shift).toFloat()
        }
        return joint
    }

    fun decodeViterbi(
        logits: FloatArray,
        rows: Int,
        prior: SleepTensor,
        strength: Double = PRIOR_STRENGTH
    ): IntArray {
        val priorVals = prior.values
        val init = DoubleArray(NUM_CLASSES) { k -> strength * priorVals[k].toDouble() }
        val trans = DoubleArray(NUM_CLASSES * NUM_CLASSES) { idx ->
            strength * priorVals[NUM_CLASSES + idx].toDouble()
        }

        val value = DoubleArray(NUM_CLASSES) { k -> init[k] + logits[k].toDouble() }
        val nextValue = DoubleArray(NUM_CLASSES)
        val back = IntArray(rows * NUM_CLASSES)

        for (t in 1 until rows) {
            val lBase = t * NUM_CLASSES
            for (cur in 0 until NUM_CLASSES) {
                var bestPrev = 0
                var bestScore = value[0] + trans[cur]
                for (prev in 1 until NUM_CLASSES) {
                    val score = value[prev] + trans[prev * NUM_CLASSES + cur]
                    if (score > bestScore) {
                        bestScore = score
                        bestPrev = prev
                    }
                }
                back[lBase + cur] = bestPrev
                nextValue[cur] = bestScore + logits[lBase + cur].toDouble()
            }
            for (k in 0 until NUM_CLASSES) value[k] = nextValue[k]
        }

        val path = IntArray(rows)
        var bestLast = 0
        for (k in 1 until NUM_CLASSES) {
            if (value[k] > value[bestLast]) bestLast = k
        }
        path[rows - 1] = bestLast
        for (t in rows - 1 downTo 1) {
            path[t - 1] = back[t * NUM_CLASSES + path[t]]
        }
        return path
    }

    fun decodeMarginal(
        logits: FloatArray,
        rows: Int,
        prior: SleepTensor,
        strength: Double = PRIOR_STRENGTH
    ): IntArray {
        val priorVals = prior.values
        val expInit = DoubleArray(NUM_CLASSES) { k -> exp(strength * priorVals[k].toDouble()) }
        val step = DoubleArray(NUM_CLASSES * NUM_CLASSES) { idx ->
            exp(strength * priorVals[NUM_CLASSES + idx].toDouble())
        }

        val probs = DoubleArray(rows * NUM_CLASSES)
        for (t in 0 until rows) {
            val base = t * NUM_CLASSES
            softmax4(logits, srcOffset = base, dest = probs, destOffset = base)
        }

        val forward = DoubleArray(rows * NUM_CLASSES)
        for (k in 0 until NUM_CLASSES) {
            forward[k] = expInit[k] * probs[k]
        }
        for (t in 1 until rows) {
            val prevBase = (t - 1) * NUM_CLASSES
            val curBase = t * NUM_CLASSES
            var norm = 0.0
            for (k in 0 until NUM_CLASSES) {
                var sum = 0.0
                for (j in 0 until NUM_CLASSES) {
                    sum += forward[prevBase + j] * step[j * NUM_CLASSES + k]
                }
                val v = probs[curBase + k] * sum
                forward[curBase + k] = v
                norm += v
            }
            val invNorm = 1.0 / norm
            for (k in 0 until NUM_CLASSES) {
                forward[curBase + k] *= invNorm
            }
        }

        val back = DoubleArray(NUM_CLASSES) { 1.0 }
        val nextBack = DoubleArray(NUM_CLASSES)
        val pBack = DoubleArray(NUM_CLASSES)
        for (t in rows - 1 downTo 1) {
            val curBase = t * NUM_CLASSES
            val prevBase = (t - 1) * NUM_CLASSES
            for (k in 0 until NUM_CLASSES) {
                pBack[k] = probs[curBase + k] * back[k]
            }
            var norm = 0.0
            for (j in 0 until NUM_CLASSES) {
                var sum = 0.0
                val rowBase = j * NUM_CLASSES
                for (k in 0 until NUM_CLASSES) {
                    sum += step[rowBase + k] * pBack[k]
                }
                nextBack[j] = sum
                norm += sum
            }
            val invNorm = 1.0 / norm
            for (j in 0 until NUM_CLASSES) {
                val b = nextBack[j] * invNorm
                back[j] = b
                forward[prevBase + j] *= b
            }
        }

        return IntArray(rows) { t ->
            val base = t * NUM_CLASSES
            var best = 0
            for (k in 1 until NUM_CLASSES) {
                if (forward[base + k] > forward[base + best]) best = k
            }
            best
        }
    }

    fun softmax4(logits: FloatArray, srcOffset: Int, dest: DoubleArray, destOffset: Int = 0) {
        var maxL = Double.NEGATIVE_INFINITY
        for (k in 0 until NUM_CLASSES) {
            val v = logits[srcOffset + k].toDouble()
            if (v > maxL) maxL = v
        }
        var sumExp = 0.0
        for (k in 0 until NUM_CLASSES) {
            val e = exp(logits[srcOffset + k].toDouble() - maxL)
            dest[destOffset + k] = e
            sumExp += e
        }
        val invSum = 1.0 / sumExp
        for (k in 0 until NUM_CLASSES) {
            dest[destOffset + k] *= invSum
        }
    }
}

object TinySleepStager {
    const val NUM_CLASSES = TinySleepInference.NUM_CLASSES

    fun predict(model: SleepModelId, input: SleepInput, weightsPath: Path): SleepPrediction =
        predict(model, input, Files.readAllBytes(weightsPath))

    fun predict(model: SleepModelId, input: SleepInput, weightsData: ByteArray): SleepPrediction =
        predict(model, input, SleepBlobUnpacker.unpack(weightsData))

    fun predict(model: SleepModelId, input: SleepInput, weights: List<SleepTensor>): SleepPrediction {
        input.validate(model)
        return when (model) {
            SleepModelId.BC_F -> {
                require(weights.size == 38) {
                    "BC_F expects 38 tensors, got ${weights.size}"
                }
                TinySleepSession.predictSession(input, weights)
            }

            SleepModelId.BG_T -> {
                require(weights.size == 23) {
                    "BG_T expects 23 tensors, got ${weights.size}"
                }
                val x = TinySleepSignals.features(input, TinySleepBasis.EDGE)
                val logits = TinySleepInference.fusionLogits(x, weights, offset = 0)
                val stages = TinySleepInference.decodeMarginal(
                    logits = logits,
                    rows = x.rows,
                    prior = weights[22],
                    strength = TinySleepInference.PRIOR_STRENGTH
                )
                SleepPrediction(model = model, stageIndices = stages)
            }

            SleepModelId.AL_H -> {
                require(weights.size == 23) {
                    "AL_H expects 23 tensors, got ${weights.size}"
                }
                val hrOnly = SleepInput(hrSpot = input.hrSpot)
                val x = TinySleepSignals.features(hrOnly, TinySleepBasis.DYNAMICS)
                val logits0 = TinySleepInference.tcnLogits(x, weights, offset = 0)
                val logits1 = TinySleepInference.tcnLogits(
                    x,
                    weights,
                    offset = TinySleepInference.TCN_TENSOR_COUNT
                )
                val avgLogits = FloatArray(logits0.size) { i -> 0.5f * (logits0[i] + logits1[i]) }
                val stages = TinySleepInference.decodeViterbi(
                    logits = avgLogits,
                    rows = x.rows,
                    prior = weights[22],
                    strength = TinySleepInference.PRIOR_STRENGTH
                )
                SleepPrediction(model = model, stageIndices = stages)
            }

            SleepModelId.B_F, SleepModelId.B_T -> {
                require(weights.size == 2) {
                    "${model.id} expects 2 tensors, got ${weights.size}"
                }
                val x = TinySleepSignals.features(input, TinySleepBasis.BANDS)
                val logits = TinySleepInference.symbolicLogits(x, weights[0])
                val stages = TinySleepInference.decodeViterbi(
                    logits = logits,
                    rows = x.rows,
                    prior = weights[1],
                    strength = TinySleepInference.PRIOR_STRENGTH
                )
                SleepPrediction(model = model, stageIndices = stages)
            }

            SleepModelId.M_H -> {
                require(weights.size == 2) {
                    "M_H expects 2 tensors, got ${weights.size}"
                }
                val hrOnly = SleepInput(hrSpot = input.hrSpot)
                val x = TinySleepSignals.features(hrOnly, TinySleepBasis.CONTEXT)
                val logits = TinySleepInference.symbolicLogits(x, weights[0])
                val stages = TinySleepInference.decodeViterbi(
                    logits = logits,
                    rows = x.rows,
                    prior = weights[1],
                    strength = TinySleepInference.PRIOR_STRENGTH
                )
                SleepPrediction(model = model, stageIndices = stages)
            }
        }
    }
}
