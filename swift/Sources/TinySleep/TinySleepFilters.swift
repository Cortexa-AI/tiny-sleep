// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

import Foundation

enum TinySleepFilters {
    static func reflectIndex(_ index: Int, count: Int) -> Int {
        guard count > 1 else { return 0 }
        let period = 2 * count
        var mod = index % period
        if mod < 0 {
            mod += period
        }
        return mod < count ? mod : (period - 1 - mod)
    }

    static func uniformFilter1d(_ values: [Double], size: Int) -> [Double] {
        let count = values.count
        guard count > 0, size > 1 else { return values }
        let left = size / 2
        let paddedCount = count + size - 1
        var padded = [Double](repeating: 0, count: paddedCount)
        for idx in 0 ..< paddedCount {
            padded[idx] = values[reflectIndex(idx - left, count: count)]
        }
        var sum = 0.0
        for idx in 0 ..< size {
            sum += padded[idx]
        }
        let denom = Double(size)
        var result = [Double](repeating: 0, count: count)
        result[0] = sum / denom
        for idx in 1 ..< count {
            sum += padded[idx + size - 1] - padded[idx - 1]
            result[idx] = sum / denom
        }
        return result
    }

    static func gaussianFilter1d(
        _ values: [Double],
        sigma: Double,
        truncate: Double = 4.0
    ) -> [Double] {
        let count = values.count
        let radius = Int(truncate * sigma + 0.5)
        guard count > 0, radius > 0 else { return values }
        let kernelLen = 2 * radius + 1
        var kernel = [Double](repeating: 0, count: kernelLen)
        let invTwoSigmaSq = -0.5 / (sigma * sigma)
        var kernelSum = 0.0
        for idx in 0 ..< kernelLen {
            let delta = Double(idx - radius)
            let weight = exp(invTwoSigmaSq * delta * delta)
            kernel[idx] = weight
            kernelSum += weight
        }
        for idx in 0 ..< kernelLen {
            kernel[idx] /= kernelSum
        }
        let paddedCount = count + 2 * radius
        var padded = [Double](repeating: 0, count: paddedCount)
        for idx in 0 ..< paddedCount {
            padded[idx] = values[reflectIndex(idx - radius, count: count)]
        }
        var result = [Double](repeating: 0, count: count)
        padded.withUnsafeBufferPointer { padBuf in
            kernel.withUnsafeBufferPointer { kerBuf in
                for pos in 0 ..< count {
                    var acc = 0.0
                    for offset in 0 ..< kernelLen {
                        acc += padBuf[pos + offset] * kerBuf[offset]
                    }
                    result[pos] = acc
                }
            }
        }
        return result
    }

    static func gradient(_ values: [Double]) -> [Double] {
        let count = values.count
        guard count > 1 else { return [Double](repeating: 0, count: count) }
        var result = [Double](repeating: 0, count: count)
        result[0] = values[1] - values[0]
        if count > 2 {
            for idx in 1 ..< (count - 1) {
                result[idx] = 0.5 * (values[idx + 1] - values[idx - 1])
            }
        }
        result[count - 1] = values[count - 1] - values[count - 2]
        return result
    }

    static func percentile(_ values: [Double], percent: Double) -> Double {
        guard !values.isEmpty else { return 0 }
        let sorted = values.sorted()
        let pos = (percent / 100.0) * Double(sorted.count - 1)
        let lower = Int(floor(pos))
        let upper = min(lower + 1, sorted.count - 1)
        let frac = pos - Double(lower)
        return sorted[lower] + frac * (sorted[upper] - sorted[lower])
    }

    static func median(_ values: [Double]) -> Double {
        percentile(values, percent: 50.0)
    }

    static func rank(_ values: [Double]) -> [Double] {
        let count = values.count
        guard count > 0 else { return [] }
        let sorted = values.sorted()
        let denom = Double(count)
        return values.map { target in
            let lower = lowerBound(in: sorted, value: target)
            let upper = upperBound(in: sorted, value: target)
            return Double(lower + upper) / denom - 1.0
        }
    }

    static func zScore(_ values: [Double], floor: Double = 0.01) -> [Double] {
        let count = values.count
        guard count > 0 else { return [] }
        var sum = 0.0
        for val in values {
            sum += val
        }
        let mean = sum / Double(count)
        var varSum = 0.0
        for val in values {
            let diff = val - mean
            varSum += diff * diff
        }
        let denom = max(floor, sqrt(varSum / Double(count)))
        return values.map { clip(($0 - mean) / denom, low: -4.0, high: 4.0) }
    }

    static func rollingStd(_ values: [Double], window: Int) -> [Double] {
        let meanVal = uniformFilter1d(values, size: window)
        let squares = values.map { $0 * $0 }
        let meanSq = uniformFilter1d(squares, size: window)
        return zip(meanSq, meanVal).map { sqAvg, avg in
            sqrt(max(sqAvg - avg * avg, 0.0))
        }
    }

    static func distance(_ active: [Bool]) -> [Double] {
        let count = active.count
        var result = [Double](repeating: 0, count: count)
        var lastActive = -60
        for idx in 0 ..< count {
            if active[idx] {
                lastActive = idx
            }
            let gap = min(60, idx - lastActive)
            result[idx] = log1p(Double(gap))
        }
        return result
    }

    static func shift(_ values: [Double], by delta: Int) -> [Double] {
        let count = values.count
        guard count > 0 else { return [] }
        let maxIdx = count - 1
        var result = [Double](repeating: 0, count: count)
        for idx in 0 ..< count {
            let clamped = min(max(idx + delta, 0), maxIdx)
            result[idx] = values[clamped]
        }
        return result
    }

    static func interpolate(_ values: [Double], good: [Bool], defaultValue: Double) -> [Double] {
        let count = values.count
        var goodIndices: [Int] = []
        goodIndices.reserveCapacity(count)
        for idx in 0 ..< count where good[idx] {
            goodIndices.append(idx)
        }
        guard let firstGood = goodIndices.first, let lastGood = goodIndices.last else {
            return [Double](repeating: defaultValue, count: count)
        }
        var result = [Double](repeating: 0, count: count)
        let firstVal = values[firstGood]
        for idx in 0 ... firstGood {
            result[idx] = firstVal
        }
        let lastVal = values[lastGood]
        for idx in lastGood ..< count {
            result[idx] = lastVal
        }
        if goodIndices.count > 1 {
            for seg in 0 ..< (goodIndices.count - 1) {
                let startIdx = goodIndices[seg]
                let endIdx = goodIndices[seg + 1]
                let startVal = values[startIdx]
                let deltaVal = values[endIdx] - startVal
                let invSpan = 1.0 / Double(endIdx - startIdx)
                for idx in startIdx ..< endIdx {
                    result[idx] = startVal + deltaVal * Double(idx - startIdx) * invSpan
                }
            }
        }
        return result
    }

    private struct BandSpec {
        let lowPass: [Double]
        let highPass: [Double]
        let width: Int
    }

    static func bands(_ values: [Double]) -> [[Double]] {
        let sm3 = gaussianFilter1d(values, sigma: 3.0 * 0.132505)
        let sm15 = gaussianFilter1d(values, sigma: 15.0 * 0.132505)
        let sm45 = gaussianFilter1d(values, sigma: 45.0 * 0.132505)
        let sm60 = gaussianFilter1d(values, sigma: 60.0 * 0.132505)
        let sm120 = gaussianFilter1d(values, sigma: 120.0 * 0.132505)
        let specs = [
            BandSpec(lowPass: sm3, highPass: sm15, width: 11),
            BandSpec(lowPass: sm15, highPass: sm45, width: 31),
            BandSpec(lowPass: sm60, highPass: sm120, width: 61)
        ]
        var columns: [[Double]] = []
        columns.reserveCapacity(6)
        for spec in specs {
            let band = subtract(spec.lowPass, spec.highPass)
            let power = uniformFilter1d(multiply(band, band), size: spec.width)
            columns.append(zScore(band, floor: 0.02))
            columns.append(zScore(power.map { log(0.01 + $0) }, floor: 0.1))
        }
        return columns
    }

    static func clip(_ value: Double, low: Double, high: Double) -> Double {
        min(max(value, low), high)
    }

    static func subtract(_ lhs: [Double], _ rhs: [Double]) -> [Double] {
        zip(lhs, rhs).map(-)
    }

    static func multiply(_ lhs: [Double], _ rhs: [Double]) -> [Double] {
        zip(lhs, rhs).map(*)
    }
}

private extension TinySleepFilters {
    static func lowerBound(in sorted: [Double], value: Double) -> Int {
        var low = 0
        var high = sorted.count
        while low < high {
            let mid = (low + high) >> 1
            if sorted[mid] < value {
                low = mid + 1
            } else {
                high = mid
            }
        }
        return low
    }

    static func upperBound(in sorted: [Double], value: Double) -> Int {
        var low = 0
        var high = sorted.count
        while low < high {
            let mid = (low + high) >> 1
            if sorted[mid] <= value {
                low = mid + 1
            } else {
                high = mid
            }
        }
        return low
    }
}
