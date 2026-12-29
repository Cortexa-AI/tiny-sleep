// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

package ai.cortexa.tinysleep

enum class SleepStage(val index: Int, val label: String) {
    AWAKE(0, "awake"),
    CORE(1, "core"),
    DEEP(2, "deep"),
    REM(3, "rem");

    companion object {
        fun fromIndex(index: Int): SleepStage = when (index) {
            0 -> AWAKE
            1 -> CORE
            2 -> DEEP
            3 -> REM
            else -> error("Invalid sleep stage index: $index")
        }
    }
}

enum class SleepModelId(
    val id: String,
    val requiresMotion: Boolean,
    val minMinutes: Int
) {
    BC_F("BC_F", requiresMotion = true, minMinutes = 202),
    BG_T("BG_T", requiresMotion = true, minMinutes = 2),
    AL_H("AL_H", requiresMotion = false, minMinutes = 2),
    B_F("B_F", requiresMotion = true, minMinutes = 2),
    B_T("B_T", requiresMotion = true, minMinutes = 2),
    M_H("M_H", requiresMotion = false, minMinutes = 2);

    val fileName: String get() = "$id.bin"

    companion object {
        fun fromId(id: String): SleepModelId =
            entries.firstOrNull { it.id == id } ?: error("Unknown model id: $id")
    }
}

data class SleepInput(
    val hrSpot: DoubleArray,
    val madU8: DoubleArray? = null,
    val spike: DoubleArray? = null,
    val ibiProxy: DoubleArray? = null
) {
    val minuteCount: Int get() = hrSpot.size

    val hasMotionAndIbi: Boolean
        get() = madU8 != null && spike != null && ibiProxy != null

    init {
        if (madU8 != null) {
            require(madU8.size == hrSpot.size) {
                "madU8 length ${madU8.size} != hrSpot length ${hrSpot.size}"
            }
        }
        if (spike != null) {
            require(spike.size == hrSpot.size) {
                "spike length ${spike.size} != hrSpot length ${hrSpot.size}"
            }
        }
        if (ibiProxy != null) {
            require(ibiProxy.size == hrSpot.size) {
                "ibiProxy length ${ibiProxy.size} != hrSpot length ${hrSpot.size}"
            }
        }
    }

    fun validate(model: SleepModelId) {
        require(minuteCount >= model.minMinutes) {
            "${model.id} requires at least ${model.minMinutes} minutes, got $minuteCount"
        }
        require(hrSpot.all { it.isFinite() }) { "hrSpot must contain only finite values" }
        madU8?.let { arr ->
            require(arr.all { it.isFinite() }) { "madU8 must contain only finite values" }
        }
        spike?.let { arr ->
            require(arr.all { it == 0.0 || it == 1.0 }) { "spike must contain binary 0/1 values" }
        }
        ibiProxy?.let { arr ->
            require(arr.all { it.isFinite() }) { "ibiProxy must contain only finite values" }
        }
        if (model.requiresMotion) {
            require(hasMotionAndIbi) {
                "${model.id} requires madU8, spike, and ibiProxy"
            }
        }
    }

    fun slice(startInclusive: Int, endExclusive: Int): SleepInput = SleepInput(
        hrSpot = hrSpot.copyOfRange(startInclusive, endExclusive),
        madU8 = madU8?.copyOfRange(startInclusive, endExclusive),
        spike = spike?.copyOfRange(startInclusive, endExclusive),
        ibiProxy = ibiProxy?.copyOfRange(startInclusive, endExclusive)
    )

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is SleepInput) return false
        return hrSpot.contentEquals(other.hrSpot) &&
            nullableContentEquals(madU8, other.madU8) &&
            nullableContentEquals(spike, other.spike) &&
            nullableContentEquals(ibiProxy, other.ibiProxy)
    }

    override fun hashCode(): Int {
        var result = hrSpot.contentHashCode()
        result = 31 * result + (madU8?.contentHashCode() ?: 0)
        result = 31 * result + (spike?.contentHashCode() ?: 0)
        result = 31 * result + (ibiProxy?.contentHashCode() ?: 0)
        return result
    }

    companion object {
        fun fromIntArrays(
            hrSpot: IntArray,
            madU8: IntArray? = null,
            spike: IntArray? = null,
            ibiProxy: IntArray? = null
        ): SleepInput = SleepInput(
            hrSpot = DoubleArray(hrSpot.size) { hrSpot[it].toDouble() },
            madU8 = madU8?.let { arr -> DoubleArray(arr.size) { arr[it].toDouble() } },
            spike = spike?.let { arr -> DoubleArray(arr.size) { arr[it].toDouble() } },
            ibiProxy = ibiProxy?.let { arr -> DoubleArray(arr.size) { arr[it].toDouble() } }
        )

        private fun nullableContentEquals(a: DoubleArray?, b: DoubleArray?): Boolean = when {
            a === b -> true
            a == null || b == null -> false
            else -> a.contentEquals(b)
        }
    }
}

data class SleepPrediction(
    val model: SleepModelId,
    val stageIndices: IntArray,
    val cropStart: Int? = null,
    val cropEnd: Int? = null
) {
    val stages: List<SleepStage>
        get() = stageIndices.map(SleepStage::fromIndex)

    val counts: IntArray
        get() {
            val res = IntArray(4)
            for (idx in stageIndices) {
                if (idx in 0..3) res[idx]++
            }
            return res
        }

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is SleepPrediction) return false
        return model == other.model &&
            stageIndices.contentEquals(other.stageIndices) &&
            cropStart == other.cropStart &&
            cropEnd == other.cropEnd
    }

    override fun hashCode(): Int {
        var result = model.hashCode()
        result = 31 * result + stageIndices.contentHashCode()
        result = 31 * result + (cropStart ?: 0)
        result = 31 * result + (cropEnd ?: 0)
        return result
    }
}

data class SleepTensor(val shape: IntArray, val values: FloatArray) {
    val rank: Int get() = shape.size
    val size: Int get() = values.size

    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is SleepTensor) return false
        return shape.contentEquals(other.shape) && values.contentEquals(other.values)
    }

    override fun hashCode(): Int = 31 * shape.contentHashCode() + values.contentHashCode()
}

object SleepBlobUnpacker {
    private const val MAGIC_SLP1 = 0x31504C53 // "SLP1" little-endian
    private const val MAGIC_SLQ1 = 0x31514C53 // "SLQ1" little-endian

    fun unpack(blob: ByteArray): List<SleepTensor> {
        require(blob.size >= 4) { "Weight blob too short: ${blob.size}" }
        val magic = (blob[0].toInt() and 0xFF) or
            ((blob[1].toInt() and 0xFF) shl 8) or
            ((blob[2].toInt() and 0xFF) shl 16) or
            ((blob[3].toInt() and 0xFF) shl 24)
        require(magic == MAGIC_SLP1 || magic == MAGIC_SLQ1) {
            "Unsupported weight blob magic: 0x${magic.toString(16)}"
        }

        val tensors = ArrayList<SleepTensor>()
        var offset = 4
        while (offset < blob.size) {
            val header = blob[offset++].toInt() and 0xFF
            val rank = header and 0x7F
            val quantized = (header and 0x80) != 0
            require(rank > 0) { "Tensor rank must be > 0, got $rank" }
            val shapeHeaderBytes = 2L * rank.toLong()
            val remainingForHeader = blob.size.toLong() - offset.toLong()
            require(remainingForHeader >= shapeHeaderBytes) { "Truncated tensor shape header" }

            val shape = IntArray(rank)
            var elementCount = 1L
            for (d in 0 until rank) {
                val dim = readUInt16Le(blob, offset)
                offset += 2
                require(dim > 0) { "Tensor dimension $d must be > 0, got $dim" }
                shape[d] = dim
                val dimLong = dim.toLong()
                require(elementCount <= Int.MAX_VALUE.toLong() / dimLong) {
                    "Tensor element count overflows Int bounds"
                }
                elementCount *= dimLong
            }

            val remainingBytes = blob.size.toLong() - offset.toLong()
            val requiredBytes = if (quantized) {
                val scaleBytes = 2L * shape[0].toLong()
                require(elementCount <= Long.MAX_VALUE - scaleBytes) {
                    "Quantized tensor payload size overflows Long bounds"
                }
                scaleBytes + elementCount
            } else {
                require(elementCount <= Long.MAX_VALUE / 2L) {
                    "FP16 tensor payload size overflows Long bounds"
                }
                2L * elementCount
            }
            require(remainingBytes >= requiredBytes) {
                if (quantized) "Truncated quantized tensor payload" else "Truncated fp16 tensor payload"
            }

            val size = elementCount.toInt()
            val values = FloatArray(size)
            if (quantized) {
                val outChannels = shape[0]
                val scales = FloatArray(outChannels) { ch ->
                    halfBitsToFloat(readUInt16Le(blob, offset + ch * 2))
                }
                offset += 2 * outChannels

                val stride = size / outChannels
                for (ch in 0 until outChannels) {
                    val scale = scales[ch]
                    val base = ch * stride
                    for (k in 0 until stride) {
                        val idx = base + k
                        values[idx] = blob[offset + idx].toInt().toFloat() * scale
                    }
                }
                offset += size
            } else {
                for (k in 0 until size) {
                    values[k] = halfBitsToFloat(readUInt16Le(blob, offset + k * 2))
                }
                offset += 2 * size
            }
            tensors.add(SleepTensor(shape = shape, values = values))
        }
        return tensors
    }

    internal fun halfBitsToFloat(bits: Int): Float {
        val sign = (bits ushr 15) and 0x1
        val exp = (bits ushr 10) and 0x1F
        val mant = bits and 0x3FF

        if (exp == 0) {
            if (mant == 0) {
                return Float.fromBits(sign shl 31)
            }
            var normalized = mant
            var e = -14
            while ((normalized and 0x400) == 0) {
                normalized = normalized shl 1
                e -= 1
            }
            normalized = normalized and 0x3FF
            val floatExp = e + 127
            return Float.fromBits((sign shl 31) or (floatExp shl 23) or (normalized shl 13))
        }
        if (exp == 0x1F) {
            return if (mant == 0) {
                Float.fromBits((sign shl 31) or 0x7F800000)
            } else {
                Float.fromBits((sign shl 31) or 0x7FC00000 or (mant shl 13))
            }
        }
        val floatExp = exp + 112
        return Float.fromBits((sign shl 31) or (floatExp shl 23) or (mant shl 13))
    }

    private fun readUInt16Le(bytes: ByteArray, offset: Int): Int =
        (bytes[offset].toInt() and 0xFF) or ((bytes[offset + 1].toInt() and 0xFF) shl 8)
}
