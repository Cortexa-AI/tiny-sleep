// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

import Foundation

public enum TinySleepStager {
    static let transitionStrength = 0.4
    static let classCount = 4

    private static let heartRatePartRanges: [Range<Int>] = [0 ..< 15, 29 ..< 52, 77 ..< 116]

    public static func predict(
        model: SleepModelId,
        input: SleepInput,
        weightsURL: URL
    ) throws -> SleepPrediction {
        let data = try Data(contentsOf: weightsURL)
        return try predict(model: model, input: input, weightsData: data)
    }

    public static func predict(
        model: SleepModelId,
        input: SleepInput,
        weightsData: Data
    ) throws -> SleepPrediction {
        let weights = try SleepBlobUnpacker.unpack(weightsData)
        return try predict(model: model, input: input, weights: weights)
    }

    public static func predict(
        model: SleepModelId,
        input: SleepInput,
        weights: [SleepTensor]
    ) throws -> SleepPrediction {
        try input.validate(for: model)
        let count = input.count
        switch model {
        case .bcFull4B:
            guard weights.count == 38 else {
                throw SleepUnpackError.unexpectedWeights(expectedTensors: 38, actualTensors: weights.count)
            }
            return TinySleepSession.predictSession(input: input, weights: weights)

        case .bgSession4B:
            guard weights.count == 23 else {
                throw SleepUnpackError.unexpectedWeights(expectedTensors: 23, actualTensors: weights.count)
            }
            let matrix = TinySleepSignals.features(input: input, basis: .edge)
            let logits = fusionLogits(matrix: matrix, weights: weights, offset: 0)
            let stages = decodeMarginal(
                logits: logits,
                rows: count,
                prior: weights[22].values,
                strength: transitionStrength
            )
            return SleepPrediction(model: model, stageIndices: stages)

        case .alHeartRate1m:
            guard weights.count == 23 else {
                throw SleepUnpackError.unexpectedWeights(expectedTensors: 23, actualTensors: weights.count)
            }
            let hrInput = SleepInput(hrSpot: input.hrSpot)
            let matrix = TinySleepSignals.features(input: hrInput, basis: .dynamics)
            let firstLogits = tcnLogits(matrix: matrix, weights: weights, offset: 0)
            let secondLogits = tcnLogits(matrix: matrix, weights: weights, offset: 11)
            var averaged = [Float](repeating: 0, count: firstLogits.count)
            for idx in 0 ..< firstLogits.count {
                averaged[idx] = 0.5 * (firstLogits[idx] + secondLogits[idx])
            }
            let stages = decodeViterbi(
                logits: averaged,
                rows: count,
                prior: weights[22].values,
                strength: transitionStrength
            )
            return SleepPrediction(model: model, stageIndices: stages)

        case .bFull4BSymbolic, .bSession4BSymbolic:
            guard weights.count == 2 else {
                throw SleepUnpackError.unexpectedWeights(expectedTensors: 2, actualTensors: weights.count)
            }
            let matrix = TinySleepSignals.features(input: input, basis: .bands)
            let logits = symbolicLogits(matrix: matrix, weight: weights[0])
            let stages = decodeViterbi(
                logits: logits,
                rows: count,
                prior: weights[1].values,
                strength: transitionStrength
            )
            return SleepPrediction(model: model, stageIndices: stages)

        case .mHeartRate1mSymbolic:
            guard weights.count == 2 else {
                throw SleepUnpackError.unexpectedWeights(expectedTensors: 2, actualTensors: weights.count)
            }
            let hrInput = SleepInput(hrSpot: input.hrSpot)
            let matrix = TinySleepSignals.features(input: hrInput, basis: .context)
            let logits = symbolicLogits(matrix: matrix, weight: weights[0])
            let stages = decodeViterbi(
                logits: logits,
                rows: count,
                prior: weights[1].values,
                strength: transitionStrength
            )
            return SleepPrediction(model: model, stageIndices: stages)
        }
    }

    static func symbolicLogits(
        matrix: TinySleepFeatureMatrix,
        weight: SleepTensor
    ) -> [Float] {
        let rows = matrix.rows
        let cols = matrix.cols
        precondition(
            weight.shape == [cols + 1, 3] && weight.values.count == (cols + 1) * 3,
            "Invalid symbolic weight shape: \(weight.shape) for \(cols) features"
        )
        var logits = [Float](repeating: 0, count: rows * classCount)
        let biasBase = cols * 3
        matrix.values.withUnsafeBufferPointer { xBuf in
            weight.values.withUnsafeBufferPointer { wBuf in
                logits.withUnsafeMutableBufferPointer { outBuf in
                    for row in 0 ..< rows {
                        let xBase = row * cols
                        let outBase = row * classCount
                        for cls in 0 ..< 3 {
                            var acc = wBuf[biasBase + cls]
                            for col in 0 ..< cols {
                                acc += xBuf[xBase + col] * wBuf[col * 3 + cls]
                            }
                            outBuf[outBase + cls] = acc
                        }
                        outBuf[outBase + 3] = 0
                    }
                }
            }
        }
        return logits
    }

    static func standardize(matrix: TinySleepFeatureMatrix, norm: [Float]) -> [Float] {
        let rows = matrix.rows
        let cols = matrix.cols
        precondition(
            matrix.values.count == rows * cols && norm.count == cols * 2,
            "Invalid feature matrix or norm shape: rows=\(rows) cols=\(cols)"
        )
        var output = [Float](repeating: 0, count: rows * cols)
        matrix.values.withUnsafeBufferPointer { srcBuf in
            norm.withUnsafeBufferPointer { normBuf in
                output.withUnsafeMutableBufferPointer { dstBuf in
                    for row in 0 ..< rows {
                        let base = row * cols
                        for col in 0 ..< cols {
                            let val = srcBuf[base + col]
                            if val.isNaN {
                                dstBuf[base + col] = 0
                            } else {
                                let scaled = (val - normBuf[col]) * normBuf[cols + col]
                                dstBuf[base + col] = min(max(scaled, -4.0), 4.0)
                            }
                        }
                    }
                }
            }
        }
        return output
    }

    static func hrPart(matrix: TinySleepFeatureMatrix) -> TinySleepFeatureMatrix {
        let outCols = 77
        let rows = matrix.rows
        let inCols = matrix.cols
        precondition(
            inCols >= 116 && matrix.values.count == rows * inCols,
            "Invalid joint feature matrix for HR slice: rows=\(rows) cols=\(inCols)"
        )
        var values = [Float](repeating: 0, count: rows * outCols)
        matrix.values.withUnsafeBufferPointer { srcBuf in
            values.withUnsafeMutableBufferPointer { dstBuf in
                for row in 0 ..< rows {
                    let srcBase = row * inCols
                    var dstIdx = row * outCols
                    for range in heartRatePartRanges {
                        for col in range {
                            dstBuf[dstIdx] = srcBuf[srcBase + col]
                            dstIdx += 1
                        }
                    }
                }
            }
        }
        return TinySleepFeatureMatrix(rows: rows, cols: outCols, values: values)
    }

    static func fusionLogits(
        matrix: TinySleepFeatureMatrix,
        weights: [SleepTensor],
        offset: Int
    ) -> [Float] {
        var joint = tcnLogits(matrix: matrix, weights: weights, offset: offset)
        let hrOnly = tcnLogits(matrix: hrPart(matrix: matrix), weights: weights, offset: offset + 11)
        let rows = matrix.rows
        for row in 0 ..< rows {
            let base = row * classCount
            let sleep1 = Double(0.5 * (joint[base + 1] + hrOnly[base + 1]))
            let sleep2 = Double(0.5 * (joint[base + 2] + hrOnly[base + 2]))
            let sleep3 = Double(0.5 * (joint[base + 3] + hrOnly[base + 3]))
            let sleepLse = logSumExp3(sleep1, sleep2, sleep3)
            let jointLse = logSumExp3(
                Double(joint[base + 1]),
                Double(joint[base + 2]),
                Double(joint[base + 3])
            )
            let shiftVal = jointLse - sleepLse
            joint[base + 1] = Float(sleep1 + shiftVal)
            joint[base + 2] = Float(sleep2 + shiftVal)
            joint[base + 3] = Float(sleep3 + shiftVal)
        }
        return joint
    }

    static func tcnLogits(
        matrix: TinySleepFeatureMatrix,
        weights: [SleepTensor],
        offset: Int
    ) -> [Float] {
        precondition(offset >= 0 && offset + 11 <= weights.count, "Insufficient TCN weight tensors")
        let rows = matrix.rows
        let cols = matrix.cols
        let stemWeight = weights[offset + 1]
        let stemBias = weights[offset + 2].values
        precondition(!stemWeight.shape.isEmpty, "Empty TCN stem weight shape")
        let width = stemWeight.shape[0]
        precondition(stemWeight.values.count == width * cols && stemBias.count == width, "Invalid TCN stem shape")
        let standardized = standardize(matrix: matrix, norm: weights[offset].values)

        var hidden = applyStem(
            standardized: standardized,
            layer: LinearLayerWeights(
                rows: rows, inCols: cols, outCols: width, weight: stemWeight.values, bias: stemBias
            )
        )
        for (blockIdx, dilation) in [1, 4, 12].enumerated() {
            let convWeight = weights[offset + 3 + blockIdx * 2].values
            let convBias = weights[offset + 4 + blockIdx * 2].values
            precondition(convWeight.count == width * width * 5 && convBias.count == width, "Invalid TCN conv shape")
            applyDilatedResidualBlock(
                hidden: &hidden,
                layer: ConvLayerWeights(
                    rows: rows, width: width, dilation: dilation, weight: convWeight, bias: convBias
                )
            )
        }
        let headWeight = weights[offset + 9].values
        let headBias = weights[offset + 10].values
        precondition(headWeight.count == classCount * width && headBias.count == classCount, "Invalid TCN head shape")
        return applyHead(
            hidden: hidden,
            layer: LinearLayerWeights(
                rows: rows, inCols: width, outCols: classCount, weight: headWeight, bias: headBias
            )
        )
    }
}

private extension TinySleepStager {
    struct LinearLayerWeights {
        let rows: Int
        let inCols: Int
        let outCols: Int
        let weight: [Float]
        let bias: [Float]
    }

    struct ConvLayerWeights {
        let rows: Int
        let width: Int
        let dilation: Int
        let weight: [Float]
        let bias: [Float]
    }

    static func applyStem(
        standardized: [Float],
        layer: LinearLayerWeights
    ) -> [Float] {
        let rows = layer.rows
        let cols = layer.inCols
        let width = layer.outCols
        var hidden = [Float](repeating: 0, count: rows * width)
        standardized.withUnsafeBufferPointer { inBuf in
            layer.weight.withUnsafeBufferPointer { weightBuf in
                layer.bias.withUnsafeBufferPointer { biasBuf in
                    hidden.withUnsafeMutableBufferPointer { outBuf in
                        for row in 0 ..< rows {
                            let inBase = row * cols
                            let outBase = row * width
                            for outCh in 0 ..< width {
                                var acc = biasBuf[outCh]
                                let wBase = outCh * cols
                                for col in 0 ..< cols {
                                    acc += inBuf[inBase + col] * weightBuf[wBase + col]
                                }
                                outBuf[outBase + outCh] = tanhf(acc)
                            }
                        }
                    }
                }
            }
        }
        return hidden
    }

    static func applyDilatedResidualBlock(
        hidden: inout [Float],
        layer: ConvLayerWeights
    ) {
        let rows = layer.rows
        let width = layer.width
        let dilation = layer.dilation
        var residual = [Float](repeating: 0, count: rows * width)
        hidden.withUnsafeBufferPointer { inBuf in
            layer.weight.withUnsafeBufferPointer { weightBuf in
                layer.bias.withUnsafeBufferPointer { biasBuf in
                    residual.withUnsafeMutableBufferPointer { resBuf in
                        for row in 0 ..< rows {
                            let outBase = row * width
                            for outCh in 0 ..< width {
                                var acc = biasBuf[outCh]
                                let outWeightBase = outCh * width * 5
                                for tap in 0 ..< 5 {
                                    let srcRow = row + (tap - 2) * dilation
                                    if srcRow >= 0, srcRow < rows {
                                        let srcBase = srcRow * width
                                        for inCh in 0 ..< width {
                                            acc += inBuf[srcBase + inCh] * weightBuf[outWeightBase + inCh * 5 + tap]
                                        }
                                    }
                                }
                                resBuf[outBase + outCh] = tanhf(acc)
                            }
                        }
                    }
                }
            }
        }
        for idx in 0 ..< hidden.count {
            hidden[idx] += residual[idx]
        }
    }

    static func applyHead(
        hidden: [Float],
        layer: LinearLayerWeights
    ) -> [Float] {
        let rows = layer.rows
        let width = layer.inCols
        let outCols = layer.outCols
        var logits = [Float](repeating: 0, count: rows * outCols)
        hidden.withUnsafeBufferPointer { inBuf in
            layer.weight.withUnsafeBufferPointer { weightBuf in
                layer.bias.withUnsafeBufferPointer { biasBuf in
                    logits.withUnsafeMutableBufferPointer { outBuf in
                        for row in 0 ..< rows {
                            let inBase = row * width
                            let outBase = row * outCols
                            for cls in 0 ..< outCols {
                                var acc = biasBuf[cls]
                                let wBase = cls * width
                                for chIdx in 0 ..< width {
                                    acc += inBuf[inBase + chIdx] * weightBuf[wBase + chIdx]
                                }
                                outBuf[outBase + cls] = acc
                            }
                        }
                    }
                }
            }
        }
        return logits
    }

    static func logSumExp3(_ first: Double, _ second: Double, _ third: Double) -> Double {
        let peak = max(first, max(second, third))
        return peak + log(exp(first - peak) + exp(second - peak) + exp(third - peak))
    }
}
