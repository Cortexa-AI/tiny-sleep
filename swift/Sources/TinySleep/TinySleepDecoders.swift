// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

import Foundation

extension TinySleepStager {
    static func decodeViterbi(
        logits: [Float],
        rows: Int,
        prior: [Float],
        strength: Double
    ) -> [Int] {
        guard rows > 0 else { return [] }
        var trans = [Double](repeating: 0, count: 16)
        for idx in 0 ..< 16 {
            trans[idx] = strength * Double(prior[4 + idx])
        }
        var value = [Double](repeating: 0, count: 4)
        for cls in 0 ..< 4 {
            value[cls] = strength * Double(prior[cls]) + Double(logits[cls])
        }
        var back = [Int](repeating: 0, count: rows * 4)
        var nextValue = [Double](repeating: 0, count: 4)
        for row in 1 ..< rows {
            let rowBase = row * 4
            for nextCls in 0 ..< 4 {
                var bestPrev = 0
                var bestScore = value[0] + trans[nextCls]
                for prevCls in 1 ..< 4 {
                    let score = value[prevCls] + trans[prevCls * 4 + nextCls]
                    if score > bestScore {
                        bestScore = score
                        bestPrev = prevCls
                    }
                }
                back[rowBase + nextCls] = bestPrev
                nextValue[nextCls] = bestScore + Double(logits[rowBase + nextCls])
            }
            value = nextValue
        }
        var path = [Int](repeating: 0, count: rows)
        path[rows - 1] = argmax4(value)
        if rows > 1 {
            for row in stride(from: rows - 1, through: 1, by: -1) {
                path[row - 1] = back[row * 4 + path[row]]
            }
        }
        return path
    }

    static func decodeMarginal(
        logits: [Float],
        rows: Int,
        prior: [Float],
        strength: Double
    ) -> [Int] {
        guard rows > 0 else { return [] }
        var probs = [Double](repeating: 0, count: rows * 4)
        for row in 0 ..< rows {
            softmax4(logits: logits, offset: row * 4, into: &probs)
        }
        var step = [Double](repeating: 0, count: 16)
        for idx in 0 ..< 16 {
            step[idx] = exp(strength * Double(prior[4 + idx]))
        }
        var forward = [Double](repeating: 0, count: rows * 4)
        for cls in 0 ..< 4 {
            forward[cls] = exp(strength * Double(prior[cls])) * probs[cls]
        }
        forwardPass(probs: probs, step: step, rows: rows, forward: &forward)
        backwardPass(probs: probs, step: step, rows: rows, forward: &forward)
        var path = [Int](repeating: 0, count: rows)
        for row in 0 ..< rows {
            let base = row * 4
            var best = 0
            var bestVal = forward[base]
            for cls in 1 ..< 4 where forward[base + cls] > bestVal {
                bestVal = forward[base + cls]
                best = cls
            }
            path[row] = best
        }
        return path
    }

    static func softmax4(logits: [Float], offset: Int, into dest: inout [Double]) {
        let log0 = Double(logits[offset])
        let log1 = Double(logits[offset + 1])
        let log2 = Double(logits[offset + 2])
        let log3 = Double(logits[offset + 3])
        let maxVal = max(max(log0, log1), max(log2, log3))
        let exp0 = exp(log0 - maxVal)
        let exp1 = exp(log1 - maxVal)
        let exp2 = exp(log2 - maxVal)
        let exp3 = exp(log3 - maxVal)
        let inv = 1.0 / (exp0 + exp1 + exp2 + exp3)
        dest[offset] = exp0 * inv
        dest[offset + 1] = exp1 * inv
        dest[offset + 2] = exp2 * inv
        dest[offset + 3] = exp3 * inv
    }

    private static func forwardPass(
        probs: [Double],
        step: [Double],
        rows: Int,
        forward: inout [Double]
    ) {
        for row in 1 ..< rows {
            let prevBase = (row - 1) * 4
            let curBase = row * 4
            var total = 0.0
            for nextCls in 0 ..< 4 {
                var sum = 0.0
                for prevCls in 0 ..< 4 {
                    sum += forward[prevBase + prevCls] * step[prevCls * 4 + nextCls]
                }
                let val = probs[curBase + nextCls] * sum
                forward[curBase + nextCls] = val
                total += val
            }
            let inv = 1.0 / total
            for cls in 0 ..< 4 {
                forward[curBase + cls] *= inv
            }
        }
    }

    private static func backwardPass(
        probs: [Double],
        step: [Double],
        rows: Int,
        forward: inout [Double]
    ) {
        guard rows > 1 else { return }
        var back = [Double](repeating: 1.0, count: 4)
        var nextBack = [Double](repeating: 0.0, count: 4)
        for row in stride(from: rows - 1, through: 1, by: -1) {
            let curBase = row * 4
            let prevBase = (row - 1) * 4
            var total = 0.0
            for prevCls in 0 ..< 4 {
                var sum = 0.0
                for nextCls in 0 ..< 4 {
                    sum += step[prevCls * 4 + nextCls] * (probs[curBase + nextCls] * back[nextCls])
                }
                nextBack[prevCls] = sum
                total += sum
            }
            let inv = 1.0 / total
            for cls in 0 ..< 4 {
                let normVal = nextBack[cls] * inv
                back[cls] = normVal
                forward[prevBase + cls] *= normVal
            }
        }
    }

    private static func argmax4(_ values: [Double]) -> Int {
        var best = 0
        var bestVal = values[0]
        for idx in 1 ..< 4 where values[idx] > bestVal {
            bestVal = values[idx]
            best = idx
        }
        return best
    }
}
