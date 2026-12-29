// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

import Foundation

enum TinySleepBasis {
    case bands
    case context
    case cadence
    case edge
    case dynamics
}

struct TinySleepFeatureMatrix: Sendable {
    let rows: Int
    let cols: Int
    let values: [Float]

    func columnAsDoubles(_ colIndex: Int, reversed: Bool = false) -> [Double] {
        var result = [Double](repeating: 0, count: rows)
        for row in 0 ..< rows {
            let srcRow = reversed ? (rows - 1 - row) : row
            result[row] = Double(values[srcRow * cols + colIndex])
        }
        return result
    }
}

enum TinySleepSignals {
    struct HeartRateSignals {
        let count: Int
        let time: [Double]
        let left: [Double]
        let pressure: [Double]
        let good: [Bool]
        let goodFloat: [Double]
        let hrInterp: [Double]
        let normHr: [Double]
        let hrMean5: [Double]
        let hrMean13: [Double]
        let hrMean61: [Double]
        let var5: [Double]
        let var13: [Double]
        let diff: [Double]
        let diffVar: [Double]
        let zVar13: [Double]
        let zDiffVar: [Double]
    }

    struct MotionSignals {
        let madFilled: [Double]
        let okMask: [Bool]
        let okFloat: [Double]
        let act: [Double]
        let burst: [Bool]
        let actMean5: [Double]
        let actMean17: [Double]
        let spike: [Double]
        let ibiValid: [Bool]
        let ibiValidFloat: [Double]
        let logIbi: [Double]
        let ibiMean5: [Double]
        let ibiMean13: [Double]
        let ibiMean61: [Double]
    }

    private static let coarseHeartRateColumns: Set<Int> = [
        5, 6, 7, 8, 9, 29, 30, 31, 37, 39, 44, 46, 48, 50,
        90, 91, 92, 95, 104, 105, 106, 107
    ]

    static func features(input: SleepInput, basis: TinySleepBasis) -> TinySleepFeatureMatrix {
        let count = input.count
        guard count > 0 else {
            return TinySleepFeatureMatrix(rows: 0, cols: 0, values: [])
        }
        let hrSig = computeHeartRateSignals(rawHr: input.hrSpot)
        let motionSig = computeMotionSignals(input: input)

        var columns: [[Double]] = []
        columns.reserveCapacity(164)
        columns.append(contentsOf: baseHeartRateColumns(hrSig))
        if let motionSig {
            columns.append(contentsOf: baseMotionColumns(motionSig))
        }
        columns.append(contentsOf: extendedHeartRateColumns(hrSig))
        if let motionSig {
            columns.append(contentsOf: extendedMotionColumns(hrSig: hrSig, motionSig: motionSig))
        }
        if basis == .context || basis == .cadence || basis == .edge || basis == .dynamics {
            columns.append(contentsOf: heartRateContextColumns(hrSig))
            if let motionSig {
                columns.append(contentsOf: motionContextColumns(hrSig: hrSig, motionSig: motionSig))
            }
        }
        if basis == .cadence || basis == .edge || basis == .dynamics {
            applySupportMasking(
                columns: &columns,
                hrSig: hrSig,
                motionSig: motionSig,
                basis: basis
            )
        }
        if basis == .edge, let motionSig {
            columns.append(contentsOf: edgeColumns(hrSig: hrSig, motionSig: motionSig))
        }
        if basis == .dynamics {
            let hrSupport = computeSupport(hrSig.goodFloat, window: 15, divisor: 0.8)
            for col in fastDynamicsColumns(normHr: hrSig.normHr) {
                columns.append(maskColumn(col, support: hrSupport))
            }
        }
        return packRowMajor(columns: columns, rows: count)
    }
}

private extension TinySleepSignals {
    static func computeHeartRateSignals(rawHr: [Double]) -> HeartRateSignals {
        let count = rawHr.count
        let time = (0 ..< count).map(Double.init)
        let left = time.map { Double(count - 1) - $0 }
        let pressure = time.map { exp(-$0 / 150.0) }
        let good = rawHr.map { $0 >= 30.0 && $0 < 250.0 }
        let goodFloat = good.map { $0 ? 1.0 : 0.0 }
        let hrInterp = TinySleepFilters.interpolate(rawHr, good: good, defaultValue: 60.0)
        let p20 = TinySleepFilters.percentile(hrInterp, percent: 20.0)
        let med = TinySleepFilters.percentile(hrInterp, percent: 50.0)
        let p80 = TinySleepFilters.percentile(hrInterp, percent: 80.0)
        let scale = max(p80 - p20, 2.0)
        let normHr = hrInterp.map { TinySleepFilters.clip(($0 - med) / scale, low: -2.5, high: 3.5) }
        let hrMean5 = TinySleepFilters.uniformFilter1d(normHr, size: 5)
        let hrMean13 = TinySleepFilters.uniformFilter1d(normHr, size: 13)
        let hrMean61 = TinySleepFilters.uniformFilter1d(normHr, size: 61)
        let var5 = TinySleepFilters.rollingStd(hrInterp, window: 5).map { log(0.65 + $0) }
        let var13 = TinySleepFilters.rollingStd(hrInterp, window: 13).map { log(0.65 + $0) }
        var diff = [Double](repeating: 0, count: count)
        for idx in 1 ..< count {
            diff[idx] = abs(hrInterp[idx] - hrInterp[idx - 1])
        }
        let diffVar = TinySleepFilters.uniformFilter1d(diff, size: 11).map { log(0.8 + $0) }
        return HeartRateSignals(
            count: count, time: time, left: left, pressure: pressure,
            good: good, goodFloat: goodFloat, hrInterp: hrInterp, normHr: normHr,
            hrMean5: hrMean5, hrMean13: hrMean13, hrMean61: hrMean61,
            var5: var5, var13: var13, diff: diff, diffVar: diffVar,
            zVar13: TinySleepFilters.zScore(var13, floor: 0.1),
            zDiffVar: TinySleepFilters.zScore(diffVar, floor: 0.1)
        )
    }

    static func computeMotionSignals(input: SleepInput) -> MotionSignals? {
        guard let madRaw = input.madU8,
              let spike = input.spike,
              let ibiRaw = input.ibiProxy else { return nil }
        let okMask = madRaw.map { $0 < 255.0 }
        let okFloat = okMask.map { $0 ? 1.0 : 0.0 }
        var validMad: [Double] = []
        validMad.reserveCapacity(madRaw.count)
        for idx in 0 ..< madRaw.count where okMask[idx] {
            validMad.append(madRaw[idx])
        }
        let rawMedian = validMad.isEmpty ? 12.0 : TinySleepFilters.median(validMad)
        let madBaseline = rawMedian > 0 ? rawMedian : 12.0
        let madFilled = zip(okMask, madRaw).map { $0 ? $1 : madBaseline }
        let act = madFilled.map { log(max($0, 1e-6) / madBaseline) }
        let burst = zip(act, spike).map { $0 > 0.7 || $1 > 0.0 }
        let ibiValid = ibiRaw.map { $0 < 255.0 }
        let ibiValidFloat = ibiValid.map { $0 ? 1.0 : 0.0 }
        let ibiInterp = TinySleepFilters.interpolate(ibiRaw, good: ibiValid, defaultValue: 15.0)
        let logIbi = ibiInterp.map { log(4.0 + $0) }
        return MotionSignals(
            madFilled: madFilled,
            okMask: okMask,
            okFloat: okFloat,
            act: act,
            burst: burst,
            actMean5: TinySleepFilters.uniformFilter1d(act, size: 5),
            actMean17: TinySleepFilters.uniformFilter1d(act, size: 17),
            spike: spike,
            ibiValid: ibiValid,
            ibiValidFloat: ibiValidFloat,
            logIbi: logIbi,
            ibiMean5: TinySleepFilters.uniformFilter1d(logIbi, size: 5),
            ibiMean13: TinySleepFilters.uniformFilter1d(logIbi, size: 13),
            ibiMean61: TinySleepFilters.uniformFilter1d(logIbi, size: 61)
        )
    }

    static func baseHeartRateColumns(_ sig: HeartRateSignals) -> [[Double]] {
        let denom = Double(sig.count)
        return [
            sig.time.map { $0 / denom },
            sig.time.map { $0 / 480.0 },
            sig.pressure,
            sig.time.map { exp(-$0 / 10.0) },
            sig.left.map { exp(-$0 / 8.0) },
            sig.normHr,
            sig.hrMean5,
            sig.hrMean13,
            TinySleepFilters.subtract(sig.hrMean5, sig.hrMean61),
            TinySleepFilters.rank(sig.hrMean13),
            sig.var5,
            sig.var13,
            TinySleepFilters.rank(sig.var13),
            sig.zDiffVar,
            sig.goodFloat
        ]
    }

    static func baseMotionColumns(_ sig: MotionSignals) -> [[Double]] {
        [
            sig.act,
            sig.actMean5,
            sig.actMean17,
            sig.spike,
            TinySleepFilters.uniformFilter1d(sig.spike, size: 5),
            TinySleepFilters.uniformFilter1d(sig.spike, size: 17),
            sig.okFloat,
            TinySleepFilters.zScore(sig.logIbi),
            TinySleepFilters.zScore(sig.ibiMean5, floor: 0.1),
            TinySleepFilters.zScore(sig.ibiMean13, floor: 0.1),
            TinySleepFilters.subtract(sig.ibiMean5, sig.ibiMean61),
            TinySleepFilters.rank(sig.ibiMean13),
            TinySleepFilters.rollingStd(sig.logIbi, window: 9),
            sig.ibiValidFloat
        ]
    }

    static func extendedHeartRateColumns(_ sig: HeartRateSignals) -> [[Double]] {
        let smooth = TinySleepFilters.gaussianFilter1d(sig.normHr, sigma: 2.0)
        let deriv = TinySleepFilters.gradient(smooth)
        var columns: [[Double]] = [
            deriv,
            TinySleepFilters.gradient(deriv),
            TinySleepFilters.gradient(sig.hrMean13),
            sig.diff.map(log1p),
            TinySleepFilters.zScore(sig.var5, floor: 0.1),
            sig.zVar13,
            TinySleepFilters.rank(sig.diffVar),
            TinySleepFilters.subtract(sig.var5, TinySleepFilters.uniformFilter1d(sig.var5, size: 61)),
            TinySleepFilters.subtract(sig.hrMean13, TinySleepFilters.uniformFilter1d(sig.normHr, size: 121)),
            TinySleepFilters.subtract(sig.diffVar, TinySleepFilters.uniformFilter1d(sig.diffVar, size: 61)),
            TinySleepFilters.multiply(sig.pressure, sig.hrMean5),
            TinySleepFilters.multiply(sig.pressure, sig.zVar13),
            sig.time.map { exp(-$0 / 45.0) },
            sig.left.map { exp(-$0 / 25.0) },
            TinySleepFilters.multiply(sig.hrMean5, sig.hrMean5),
            TinySleepFilters.multiply(sig.zVar13, sig.hrMean5),
            TinySleepFilters.subtract(sig.normHr, sig.hrMean5)
        ]
        columns.append(contentsOf: TinySleepFilters.bands(sig.normHr))
        return columns
    }

    static func extendedMotionColumns(
        hrSig: HeartRateSignals,
        motionSig: MotionSignals
    ) -> [[Double]] {
        let ratio = zip(motionSig.logIbi, motionSig.madFilled).map { exp($0) / (1.0 + $1) }
        let zIbi5 = TinySleepFilters.zScore(motionSig.ibiMean5, floor: 0.1)
        let zIbi13 = TinySleepFilters.zScore(motionSig.ibiMean13, floor: 0.1)
        let cappedAct = motionSig.act.map { min($0, 0.4) }
        let burstFloat = motionSig.burst.map { $0 ? 1.0 : 0.0 }
        let revBurstDist = Array(TinySleepFilters.distance(Array(motionSig.burst.reversed())).reversed())
        let absGradIbi = TinySleepFilters.gradient(motionSig.logIbi).map(abs)
        var columns: [[Double]] = [
            TinySleepFilters.gradient(motionSig.act),
            TinySleepFilters.gradient(motionSig.actMean5),
            TinySleepFilters.distance(motionSig.burst),
            revBurstDist,
            ratio.map(log1p),
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(ratio, size: 9)),
            TinySleepFilters.subtract(motionSig.ibiMean5, motionSig.ibiMean13),
            TinySleepFilters.zScore(TinySleepFilters.rollingStd(motionSig.logIbi, window: 9), floor: 0.05),
            TinySleepFilters.rank(TinySleepFilters.rollingStd(motionSig.logIbi, window: 13)),
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(absGradIbi, size: 11), floor: 0.02),
            TinySleepFilters.multiply(motionSig.actMean5, hrSig.hrMean5),
            TinySleepFilters.multiply(motionSig.actMean5, zIbi5),
            TinySleepFilters.multiply(hrSig.pressure, motionSig.actMean5),
            TinySleepFilters.multiply(hrSig.pressure, zIbi13),
            TinySleepFilters.multiply(zIbi13, hrSig.zVar13),
            TinySleepFilters.multiply(hrSig.hrMean5, zIbi5),
            cappedAct,
            TinySleepFilters.uniformFilter1d(cappedAct, size: 9),
            TinySleepFilters.uniformFilter1d(burstFloat, size: 7).map { log(1.0 + $0 * 7.0) }
        ]
        columns.append(contentsOf: TinySleepFilters.bands(motionSig.logIbi))
        return columns
    }

    static func applySupportMasking(
        columns: inout [[Double]],
        hrSig: HeartRateSignals,
        motionSig: MotionSignals?,
        basis: TinySleepBasis
    ) {
        let hasMotion = motionSig != nil
        var clock: Set = [0, 1, 2, 3, 4]
        var cardiac = Set(5 ..< 15)
        if hasMotion {
            cardiac.formUnion(29 ..< 52)
            cardiac.formUnion(77 ..< 116)
            clock.formUnion([41, 42, 77, 78, 79, 80])
        } else {
            cardiac.formUnion(15 ..< columns.count)
            clock.formUnion([27, 28, 38, 39, 40, 41])
        }
        let hrSupport = computeSupport(hrSig.goodFloat, window: 15, divisor: 0.8)
        let coarseSupport = computeSupport(hrSig.goodFloat, window: 21, divisor: 0.15)
        let motionSupport = if let motionSig {
            computeSupport(
                zip(motionSig.okMask, motionSig.ibiValid).map { ($0 && $1) ? 1.0 : 0.0 },
                window: 15,
                divisor: 0.8
            )
        } else {
            hrSupport
        }
        let useCoarse = basis == .cadence || basis == .edge
        for colIdx in 0 ..< columns.count where !clock.contains(colIdx) {
            let support = if useCoarse, coarseHeartRateColumns.contains(colIdx) {
                coarseSupport
            } else if cardiac.contains(colIdx) {
                hrSupport
            } else {
                motionSupport
            }
            columns[colIdx] = maskColumn(columns[colIdx], support: support)
        }
    }

    static func edgeColumns(
        hrSig: HeartRateSignals,
        motionSig: MotionSignals
    ) -> [[Double]] {
        let actEdge = motionSig.act.map { TinySleepFilters.clip(($0 - 0.25) * 2.0, low: 0.0, high: 1.0) }
        let moving = zip(actEdge, motionSig.spike).map(max)
        let hrSlow = TinySleepFilters.uniformFilter1d(hrSig.normHr, size: 25)
        let hrSlowRank = TinySleepFilters.rank(hrSlow)
        let moving15 = TinySleepFilters.uniformFilter1d(moving, size: 15)
        var columns: [[Double]] = []
        columns.reserveCapacity(14)
        for dist in [hrSig.time, hrSig.left] {
            let decay = dist.map { exp(-$0 / 40.0) }
            columns.append(TinySleepFilters.multiply(decay, hrSlow))
            columns.append(TinySleepFilters.multiply(decay, moving15))
            columns.append(TinySleepFilters.multiply(decay, hrSlowRank))
            columns.append(TinySleepFilters.multiply(decay, hrSig.hrMean5))
            columns.append(TinySleepFilters.multiply(decay, hrSig.zVar13))
        }
        let hrMean11 = TinySleepFilters.uniformFilter1d(hrSig.normHr, size: 11)
        let hrMean31 = TinySleepFilters.uniformFilter1d(hrSig.normHr, size: 31)
        let moving13 = TinySleepFilters.uniformFilter1d(moving, size: 13)
        columns.append(TinySleepFilters.subtract(hrMean11, TinySleepFilters.shift(hrMean31, by: 24)))
        columns.append(TinySleepFilters.subtract(hrMean11, TinySleepFilters.shift(hrMean31, by: -24)))
        columns.append(TinySleepFilters.shift(moving13, by: 6))
        columns.append(TinySleepFilters.shift(moving13, by: -6))
        return columns
    }

    static func computeSupport(_ indicator: [Double], window: Int, divisor: Double) -> [Double] {
        TinySleepFilters.uniformFilter1d(indicator, size: window).map { min(1.0, $0 / divisor) }
    }

    static func maskColumn(_ column: [Double], support: [Double]) -> [Double] {
        zip(column, support).map { val, sup in sup < 0.65 ? Double.nan : val }
    }

    static func packRowMajor(
        columns: [[Double]],
        rows: Int
    ) -> TinySleepFeatureMatrix {
        let cols = columns.count
        var flat = [Float](repeating: 0, count: rows * cols)
        for colIdx in 0 ..< cols {
            let column = columns[colIdx]
            for rowIdx in 0 ..< rows {
                flat[rowIdx * cols + colIdx] = Float(column[rowIdx])
            }
        }
        return TinySleepFeatureMatrix(rows: rows, cols: cols, values: flat)
    }
}
