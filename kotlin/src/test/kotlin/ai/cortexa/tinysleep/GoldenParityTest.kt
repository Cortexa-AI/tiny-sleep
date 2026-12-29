// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

package ai.cortexa.tinysleep

import java.nio.file.Files
import java.nio.file.Path
import java.security.MessageDigest
import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class GoldenParityTest {
    private val repoRoot: Path = Path.of("..").toAbsolutePath().normalize()
    private val modelsDir: Path = repoRoot.resolve("models")
    private val goldenPath: Path = repoRoot.resolve("fixtures/golden_replay.json")

    @Suppress("UNCHECKED_CAST")
    private fun loadGolden(): Map<String, Any?> =
        MinimalJsonParser(Files.readString(goldenPath)).parse() as Map<String, Any?>

    @Test
    @Suppress("UNCHECKED_CAST")
    fun unpackParityAllSixModels() {
        val golden = loadGolden()
        val expectedDigests = golden["modelSha256"] as Map<String, Any?>
        val unpackChecks = golden["unpackChecks"] as Map<String, Any?>

        for (model in SleepModelId.entries) {
            val blob = Files.readAllBytes(modelsDir.resolve(model.fileName))
            assertEquals(model.id, expectedDigests[model.id], sha256Hex(blob))

            val tensors = SleepBlobUnpacker.unpack(blob)
            val check = unpackChecks[model.id] as Map<String, Any?>
            assertEquals(model.id, (check["tensorCount"] as Number).toInt(), tensors.size)
            assertEquals(
                model.id,
                (check["totalValues"] as Number).toInt(),
                tensors.sumOf { it.size }
            )

            val expectedShapes = check["shapes"] as List<List<Number>>
            assertEquals(model.id, expectedShapes.size, tensors.size)
            val expectedSums = check["tensorSums"] as List<Number>
            val expectedFirsts = check["firstValues"] as List<Number>
            val expectedLasts = check["lastValues"] as List<Number>

            for (i in tensors.indices) {
                val shape = expectedShapes[i].map { it.toInt() }.toIntArray()
                assertArrayEquals("${model.id} tensor $i shape", shape, tensors[i].shape)

                var sum = 0.0
                for (v in tensors[i].values) sum += v.toDouble()
                assertEquals(
                    "${model.id} tensor $i sum",
                    expectedSums[i].toDouble(),
                    sum,
                    1e-3
                )
                assertEquals(
                    "${model.id} tensor $i first",
                    expectedFirsts[i].toDouble(),
                    tensors[i].values.first().toDouble(),
                    1e-4
                )
                assertEquals(
                    "${model.id} tensor $i last",
                    expectedLasts[i].toDouble(),
                    tensors[i].values.last().toDouble(),
                    1e-4
                )
            }
        }
    }

    @Test
    @Suppress("UNCHECKED_CAST")
    fun goldenReplayExactParityAllSixModels() {
        val golden = loadGolden()
        val weightsByModel = SleepModelId.entries.associateWith { model ->
            SleepBlobUnpacker.unpack(Files.readAllBytes(modelsDir.resolve(model.fileName)))
        }
        val cases = golden["cases"] as List<Map<String, Any?>>
        val seenModels = mutableSetOf<SleepModelId>()

        for (testCase in cases) {
            val caseId = testCase["id"] as String
            val model = SleepModelId.fromId(testCase["model"] as String)
            seenModels.add(model)

            val input = SleepInput.fromIntArrays(
                hrSpot = toIntArray(testCase["hrSpot"]),
                madU8 = testCase["madU8"]?.let(::toIntArray),
                spike = testCase["spike"]?.let(::toIntArray),
                ibiProxy = testCase["ibiProxy"]?.let(::toIntArray)
            )
            val weights = weightsByModel.getValue(model)
            val prediction = TinySleepStager.predict(model, input, weights)

            val expectedStages = toIntArray(testCase["expectedStages"])
            val expectedCounts = toIntArray(testCase["expectedCounts"])
            assertArrayEquals("Stage mismatch on $caseId", expectedStages, prediction.stageIndices)
            assertArrayEquals("Count mismatch on $caseId", expectedCounts, prediction.counts)

            val expectedStart = (testCase["expectedCropStart"] as? Number)?.toInt()
            val expectedEnd = (testCase["expectedCropEnd"] as? Number)?.toInt()
            if (expectedStart != null && expectedEnd != null) {
                assertEquals("Crop start mismatch on $caseId", expectedStart, prediction.cropStart)
                assertEquals("Crop end mismatch on $caseId", expectedEnd, prediction.cropEnd)
            }
        }
        assertEquals(SleepModelId.entries.toSet(), seenModels)
    }

    @Test
    fun unpackerRejectsMalformedBlobs() {
        assertFailsIllegalArgument { SleepBlobUnpacker.unpack("BAD!".toByteArray()) }
        assertFailsIllegalArgument {
            SleepBlobUnpacker.unpack(byteArrayOf(0x53, 0x4C, 0x50, 0x31, 0x00))
        }
        assertFailsIllegalArgument {
            SleepBlobUnpacker.unpack(byteArrayOf(0x53, 0x4C, 0x50, 0x31, 0x01, 0x00, 0x00))
        }
        assertFailsIllegalArgument {
            SleepBlobUnpacker.unpack(byteArrayOf(0x53, 0x4C, 0x50, 0x31, 0x01, 0x04, 0x00, 0x00))
        }
    }

    private fun assertFailsIllegalArgument(block: () -> Unit) {
        var threw = false
        try {
            block()
        } catch (_: IllegalArgumentException) {
            threw = true
        }
        assertTrue("Expected IllegalArgumentException", threw)
    }

    @Suppress("UNCHECKED_CAST")
    private fun toIntArray(raw: Any?): IntArray {
        val list = raw as List<Number>
        return IntArray(list.size) { list[it].toInt() }
    }

    private fun sha256Hex(bytes: ByteArray): String =
        MessageDigest.getInstance("SHA-256")
            .digest(bytes)
            .joinToString("") { "%02x".format(it) }
}

private class MinimalJsonParser(private val src: String) {
    private var pos = 0

    fun parse(): Any? {
        skipWs()
        return parseValue()
    }

    private fun parseValue(): Any? {
        skipWs()
        return when (val ch = src[pos]) {
            '{' -> parseObject()
            '[' -> parseArray()
            '"' -> parseString()
            't' -> { pos += 4; true }
            'f' -> { pos += 5; false }
            'n' -> { pos += 4; null }
            else -> if (ch == '-' || ch in '0'..'9') parseNumber() else error("Unexpected '$ch' at $pos")
        }
    }

    private fun parseObject(): Map<String, Any?> {
        pos++ // '{'
        val map = LinkedHashMap<String, Any?>()
        skipWs()
        if (src[pos] == '}') {
            pos++
            return map
        }
        while (true) {
            skipWs()
            val key = parseString()
            skipWs()
            require(src[pos++] == ':')
            map[key] = parseValue()
            skipWs()
            when (val sep = src[pos++]) {
                ',' -> continue
                '}' -> return map
                else -> error("Expected ',' or '}', got '$sep' at $pos")
            }
        }
    }

    private fun parseArray(): List<Any?> {
        pos++ // '['
        val list = ArrayList<Any?>()
        skipWs()
        if (src[pos] == ']') {
            pos++
            return list
        }
        while (true) {
            list.add(parseValue())
            skipWs()
            when (val sep = src[pos++]) {
                ',' -> continue
                ']' -> return list
                else -> error("Expected ',' or ']', got '$sep' at $pos")
            }
        }
    }

    private fun parseString(): String {
        pos++ // '"'
        val sb = StringBuilder()
        while (true) {
            val ch = src[pos++]
            if (ch == '"') return sb.toString()
            if (ch == '\\') {
                when (val esc = src[pos++]) {
                    '"', '\\', '/' -> sb.append(esc)
                    'n' -> sb.append('\n')
                    'r' -> sb.append('\r')
                    't' -> sb.append('\t')
                    else -> sb.append(esc)
                }
            } else {
                sb.append(ch)
            }
        }
    }

    private fun parseNumber(): Number {
        val start = pos
        var isFloat = false
        if (src[pos] == '-') pos++
        while (pos < src.length) {
            val ch = src[pos]
            if (ch in '0'..'9') {
                pos++
            } else if (ch == '.' || ch == 'e' || ch == 'E' || ch == '+' || ch == '-') {
                if ((ch == '+' || ch == '-') && src[pos - 1] != 'e' && src[pos - 1] != 'E') break
                isFloat = true
                pos++
            } else {
                break
            }
        }
        val token = src.substring(start, pos)
        return if (isFloat) token.toDouble() else token.toLong()
    }

    private fun skipWs() {
        while (pos < src.length && src[pos] <= ' ') pos++
    }
}
