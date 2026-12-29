// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

import Foundation

enum TinySleepSession {
    private static let gateFeatureIndices = [6, 7, 16, 19, 23, 55, 60]
    private static let terminalFeatureIndices = [7, 9, 6, 16, 17, 19, 20]
    private static let auxWeightOffset = 24
    private static let mainPriorIndex = 23

    static func edgeDesign(
        matrix: TinySleepFeatureMatrix,
        extended: Bool
    ) -> [[[Double]]] {
        let width = min(matrix.rows / 2, 100)
        guard width > 0 else { return [[], []] }
        return [0, 1].map { endIdx in
            buildEndEdgeDesign(
                matrix: matrix,
                width: width,
                endIdx: endIdx,
                extended: extended
            )
        }
    }

    static func terminalScore(
        matrix: TinySleepFeatureMatrix,
        joint: [Float],
        heartRate: [Float]
    ) -> [Double] {
        let rows = matrix.rows
        let width = min(100, rows / 2)
        guard width > 0 else { return [] }
        let cols = matrix.cols
        var scores = [Double](repeating: 0, count: width)
        for offset in 0 ..< width {
            let row = rows - 1 - offset
            let base = row * cols
            let isValidMotion = matrix.values[base + 21] > 0
            let rawScore: Double
            if isValidMotion {
                var acc = Double(joint[7])
                for (featPos, colIdx) in terminalFeatureIndices.enumerated() {
                    acc += Double(matrix.values[base + colIdx]) * Double(joint[featPos])
                }
                rawScore = acc
            } else {
                var acc = Double(heartRate[3])
                for featPos in 0 ..< 3 {
                    let colIdx = terminalFeatureIndices[featPos]
                    acc += Double(matrix.values[base + colIdx]) * Double(heartRate[featPos])
                }
                rawScore = acc
            }
            scores[offset] = TinySleepFilters.clip(rawScore, low: -2.0, high: 2.0)
        }
        return scores
    }

    static func predictSession(
        input: SleepInput,
        weights: [SleepTensor]
    ) -> SleepPrediction {
        let count = input.count
        let bandsMatrix = TinySleepSignals.features(input: input, basis: .bands)
        let gate = weights[0].values
        let designs = edgeDesign(matrix: bandsMatrix, extended: gate.count > 34)
        let width = designs[0].count
        guard width > 0 else {
            return SleepPrediction(
                model: .bcFull4B,
                stageIndices: [Int](repeating: 0, count: count),
                cropStart: 0,
                cropEnd: count
            )
        }
        var prob = scoreEdgeGate(designs: designs, gate: gate)
        blendAuxiliaryWake(input: input, weights: weights, width: width, prob: &prob)
        let cropStart = findStartCut(startProb: prob[0])
        let cropEnd = findEndCut(
            bandsMatrix: bandsMatrix,
            endProb: prob[1],
            joint: weights[weights.count - 2].values,
            heartRate: weights[weights.count - 1].values
        )
        return stageCroppedSession(
            input: input,
            weights: weights,
            cropStart: cropStart,
            cropEnd: cropEnd
        )
    }
}

private extension TinySleepSession {
    static func scoreEdgeGate(designs: [[[Double]]], gate: [Float]) -> [[Double]] {
        let bias = Double(gate[gate.count - 1])
        return designs.map { endDesign in
            endDesign.map { row in
                var acc = bias
                for idx in 0 ..< row.count {
                    acc += row[idx] * Double(gate[idx])
                }
                return sigmoid(acc)
            }
        }
    }

    static func stageCroppedSession(
        input: SleepInput,
        weights: [SleepTensor],
        cropStart: Int,
        cropEnd: Int
    ) -> SleepPrediction {
        var path = [Int](repeating: 0, count: input.count)
        guard cropEnd - cropStart >= 2 else {
            return SleepPrediction(
                model: .bcFull4B,
                stageIndices: path,
                cropStart: cropStart,
                cropEnd: cropEnd
            )
        }
        let croppedInput = input.sliced(cropStart ..< cropEnd)
        let edgeMatrix = TinySleepSignals.features(input: croppedInput, basis: .edge)
        var logits = TinySleepStager.fusionLogits(matrix: edgeMatrix, weights: weights, offset: 1)
        let cropLen = cropEnd - cropStart
        logits[0] = -Float.infinity
        logits[(cropLen - 1) * TinySleepStager.classCount] = -Float.infinity
        let decoded = TinySleepStager.decodeMarginal(
            logits: logits,
            rows: cropLen,
            prior: weights[mainPriorIndex].values,
            strength: TinySleepStager.transitionStrength
        )
        for idx in 0 ..< cropLen {
            path[cropStart + idx] = decoded[idx]
        }
        return SleepPrediction(
            model: .bcFull4B,
            stageIndices: path,
            cropStart: cropStart,
            cropEnd: cropEnd
        )
    }

    static func blendAuxiliaryWake(
        input: SleepInput,
        weights: [SleepTensor],
        width: Int,
        prob: inout [[Double]]
    ) {
        let cadenceMatrix = TinySleepSignals.features(input: input, basis: .cadence)
        let auxLogits = TinySleepStager.tcnLogits(
            matrix: cadenceMatrix,
            weights: weights,
            offset: auxWeightOffset
        )
        let count = input.count
        var probs = [Double](repeating: 0, count: count * 4)
        var wake = [Double](repeating: 0, count: count)
        for row in 0 ..< count {
            TinySleepStager.softmax4(logits: auxLogits, offset: row * 4, into: &probs)
            wake[row] = TinySleepFilters.clip(probs[row * 4], low: 0.01, high: 0.99)
        }
        for idx in 0 ..< width {
            prob[0][idx] = 0.5 * (prob[0][idx] + wake[idx])
            prob[1][idx] = 0.5 * (prob[1][idx] + wake[count - 1 - idx])
        }
    }

    static func findStartCut(startProb: [Double]) -> Int {
        var bestIdx = 0
        var bestCost = 0.0
        var runningCost = 0.0
        for idx in 0 ..< startProb.count {
            runningCost += 1.0 - 2.0 * startProb[idx]
            if runningCost < bestCost {
                bestCost = runningCost
                bestIdx = idx + 1
            }
        }
        return bestIdx
    }

    static func findEndCut(
        bandsMatrix: TinySleepFeatureMatrix,
        endProb: [Double],
        joint: [Float],
        heartRate: [Float]
    ) -> Int {
        let width = endProb.count
        let score = terminalScore(matrix: bandsMatrix, joint: joint, heartRate: heartRate)
        let revOk = bandsMatrix.columnAsDoubles(21, reversed: true)
        let coverage = TinySleepFilters.uniformFilter1d(revOk, size: 15)
        var bestTail = 0
        var bestSum = 0.0
        var runningSum = 0.0
        for idx in 0 ..< width {
            let cov = coverage[idx]
            let likelihood = (1.0 - cov) * (score[idx] - 0.15) + cov * (4.0 * endProb[idx] - 2.0)
            runningSum += likelihood
            if runningSum > bestSum {
                bestSum = runningSum
                bestTail = idx + 1
            }
        }
        return bandsMatrix.rows - bestTail
    }

    static func buildEndEdgeDesign(
        matrix: TinySleepFeatureMatrix,
        width: Int,
        endIdx: Int,
        extended: Bool
    ) -> [[Double]] {
        let reversed = endIdx == 1
        var columns: [[Double]] = []
        columns.reserveCapacity(extended ? 48 : 33)
        let timeVals = (0 ..< width).map(Double.init)
        let logTime = timeVals.map(log1p)
        columns.append(logTime)
        columns.append(timeVals.map(sqrt))
        columns.append(timeVals.map { exp(-$0 / 10.0) })
        columns.append([Double](repeating: Double(endIdx), count: width))
        columns.append(logTime.map { Double(endIdx) * $0 })

        for colIdx in gateFeatureIndices {
            let series = matrix.columnAsDoubles(colIdx, reversed: reversed)
            let mean13 = TinySleepFilters.uniformFilter1d(series, size: 13)
            let mean9 = TinySleepFilters.uniformFilter1d(series, size: 9)
            let prev9 = TinySleepFilters.shift(mean9, by: -4)
            let next9 = TinySleepFilters.shift(mean9, by: 4)
            columns.append(Array(series.prefix(width)))
            columns.append(Array(mean13.prefix(width)))
            columns.append(Array(prev9.prefix(width)))
            columns.append(Array(next9.prefix(width)))
        }
        if extended {
            columns.append(contentsOf: extendedEdgeColumns(
                matrix: matrix,
                width: width,
                endIdx: endIdx,
                reversed: reversed
            ))
        }
        let colCount = columns.count
        var rows = [[Double]](repeating: [Double](repeating: 0, count: colCount), count: width)
        for rowIdx in 0 ..< width {
            for colIdx in 0 ..< colCount {
                rows[rowIdx][colIdx] = columns[colIdx][rowIdx]
            }
        }
        return rows
    }

    static func extendedEdgeColumns(
        matrix: TinySleepFeatureMatrix,
        width: Int,
        endIdx: Int,
        reversed: Bool
    ) -> [[Double]] {
        let actCol = matrix.columnAsDoubles(15, reversed: reversed)
        let spikeCol = matrix.columnAsDoubles(18, reversed: reversed)
        let moving = zip(actCol, spikeCol).map {
            max(TinySleepFilters.clip(($0 - 0.25) * 2.0, low: 0.0, high: 1.0), $1)
        }
        let hrCol = matrix.columnAsDoubles(7, reversed: reversed)
        let hrMedian = TinySleepFilters.median(hrCol)
        let hrCentered = hrCol.map { $0 - hrMedian }
        let sources = [
            hrCentered,
            moving,
            matrix.columnAsDoubles(9, reversed: reversed),
            matrix.columnAsDoubles(11, reversed: reversed)
        ]
        var columns: [[Double]] = []
        for series in sources {
            let mean31 = TinySleepFilters.uniformFilter1d(series, size: 31)
            let mean17 = TinySleepFilters.uniformFilter1d(series, size: 17)
            let shifted17 = TinySleepFilters.shift(mean17, by: 12)
            var cumAvg = [Double](repeating: 0, count: width)
            var running = 0.0
            for idx in 0 ..< width {
                running += series[idx]
                cumAvg[idx] = running / Double(idx + 1)
            }
            columns.append(Array(mean31.prefix(width)))
            columns.append(cumAvg)
            columns.append((0 ..< width).map { shifted17[$0] - mean17[$0] })
        }
        let mov11 = TinySleepFilters.uniformFilter1d(moving, size: 11)
        let mov15 = TinySleepFilters.uniformFilter1d(moving, size: 15)
        columns.append((0 ..< width).map { mov11[$0] * hrCentered[$0] })
        columns.append((0 ..< width).map { Double(endIdx) * hrCentered[$0] })
        columns.append((0 ..< width).map { Double(endIdx) * mov15[$0] })
        return columns
    }

    static func sigmoid(_ value: Double) -> Double {
        if value >= 0 {
            return 1.0 / (1.0 + exp(-value))
        }
        let expVal = exp(value)
        return expVal / (1.0 + expVal)
    }
}
