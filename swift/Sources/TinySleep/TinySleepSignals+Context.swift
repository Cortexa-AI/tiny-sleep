// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

import Foundation

extension TinySleepSignals {
    static func heartRateContextColumns(_ sig: HeartRateSignals) -> [[Double]] {
        let smooth25 = TinySleepFilters.gaussianFilter1d(sig.normHr, sigma: 2.5)
        var columns = heartRateContextBase(sig: sig, smooth25: smooth25)
        for series in [smooth25, sig.zVar13, sig.zDiffVar] {
            for delta in [8, 24] {
                columns.append(TinySleepFilters.subtract(series, TinySleepFilters.shift(series, by: -delta)))
                columns.append(TinySleepFilters.subtract(series, TinySleepFilters.shift(series, by: delta)))
            }
        }
        return columns
    }

    static func motionContextColumns(
        hrSig: HeartRateSignals,
        motionSig: MotionSignals
    ) -> [[Double]] {
        let quietAct = motionSig.act.map { TinySleepFilters.clip($0, low: -0.5, high: 0.35) }
        let elevatedAct = motionSig.act.map { TinySleepFilters.clip(($0 - 0.26) * 2.0, low: 0.0, high: 1.0) }
        let strong = zip(motionSig.spike, elevatedAct).map(max)
        let flat = TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(quietAct, size: 9), floor: 0.04)
        var columns = motionContextActivityColumns(
            quietAct: quietAct,
            elevatedAct: elevatedAct,
            strong: strong,
            flat: flat,
            motionSig: motionSig
        )
        columns.append(contentsOf: motionContextIbiColumns(hrSig: hrSig, motionSig: motionSig, strong: strong))
        let lagBases: [[Double]] = [
            TinySleepFilters.uniformFilter1d(strong, size: 7),
            flat,
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(motionSig.logIbi, size: 9), floor: 0.1)
        ]
        for series in lagBases {
            for delta in [6, 20] {
                columns.append(TinySleepFilters.subtract(series, TinySleepFilters.shift(series, by: -delta)))
                columns.append(TinySleepFilters.subtract(series, TinySleepFilters.shift(series, by: delta)))
            }
        }
        return columns
    }

    static func fastDynamicsColumns(normHr: [Double]) -> [[Double]] {
        let highPass = TinySleepFilters.subtract(normHr, TinySleepFilters.gaussianFilter1d(normHr, sigma: 3.0))
        let prev = TinySleepFilters.shift(highPass, by: -1)
        let next = TinySleepFilters.shift(highPass, by: 1)
        let step = TinySleepFilters.subtract(highPass, prev)
        let count = highPass.count
        var moments = FastDynamicsBuffers(count: count)
        for idx in 0 ..< count {
            let cur = highPass[idx]
            let sqVal = cur * cur
            moments.energy[idx] = abs(sqVal - prev[idx] * next[idx])
            moments.reversal[idx] = (step[idx] * (next[idx] - cur) < 0.0) ? 1.0 : 0.0
            moments.sqVals[idx] = sqVal
            moments.lagProd[idx] = cur * prev[idx]
            moments.cubeVals[idx] = sqVal * cur
            moments.quadVals[idx] = sqVal * sqVal
        }
        let smooth05 = TinySleepFilters.gaussianFilter1d(normHr, sigma: 0.5)
        let smooth20 = TinySleepFilters.gaussianFilter1d(normHr, sigma: 2.0)
        let smooth60 = TinySleepFilters.gaussianFilter1d(normHr, sigma: 6.0)
        let fastSq = TinySleepFilters.subtract(smooth05, smooth20).map { $0 * $0 }
        let midSq = TinySleepFilters.subtract(smooth20, smooth60).map { $0 * $0 }
        var columns: [[Double]] = []
        columns.reserveCapacity(12)
        for width in [9, 21] {
            columns.append(contentsOf: fastDynamicsWindowColumns(
                moments: moments,
                fastSq: fastSq,
                midSq: midSq,
                width: width
            ))
        }
        return columns
    }
}

private extension TinySleepSignals {
    struct FastDynamicsBuffers {
        var energy: [Double]
        var reversal: [Double]
        var sqVals: [Double]
        var lagProd: [Double]
        var cubeVals: [Double]
        var quadVals: [Double]

        init(count: Int) {
            energy = [Double](repeating: 0, count: count)
            reversal = [Double](repeating: 0, count: count)
            sqVals = [Double](repeating: 0, count: count)
            lagProd = [Double](repeating: 0, count: count)
            cubeVals = [Double](repeating: 0, count: count)
            quadVals = [Double](repeating: 0, count: count)
        }
    }

    static func heartRateContextBase(
        sig: HeartRateSignals,
        smooth25: [Double]
    ) -> [[Double]] {
        let rapid = zip(sig.normHr, TinySleepFilters.gaussianFilter1d(sig.normHr, sigma: 1.25)).map { abs($0 - $1) }
        let rapidVar = TinySleepFilters.uniformFilter1d(rapid, size: 11).map { log(0.025 + $0) }
        let localMean = TinySleepFilters.uniformFilter1d(sig.normHr, size: 41)
        let detrend = TinySleepFilters.subtract(smooth25, localMean)
        let detrendSq = TinySleepFilters.multiply(detrend, detrend)
        let sdHr7 = TinySleepFilters.rollingStd(sig.hrInterp, window: 7).map { log(0.5 + $0) }
        let sdNorm = [11, 41, 5, 19].map { win in
            TinySleepFilters.rollingStd(sig.normHr, window: win).map { log(0.01 + $0) }
        }
        let sdNorm25 = TinySleepFilters.rollingStd(sig.normHr, window: 25).map { log(0.1 + $0) }
        let posExcess = zip(sig.normHr, smooth25).map { max($0 - $1, 0.0) }
        let negExcess = zip(smooth25, sig.normHr).map { max($0 - $1, 0.0) }
        let smooth12 = TinySleepFilters.gaussianFilter1d(sig.normHr, sigma: 1.2)
        let smooth8 = TinySleepFilters.gaussianFilter1d(sig.normHr, sigma: 8.0)
        let jumpSmooth = TinySleepFilters.uniformFilter1d(sig.diff.map { $0 > 6.0 ? 1.0 : 0.0 }, size: 11)
        return [
            sig.time.map { exp(-$0 / 2.0) },
            sig.left.map { exp(-$0 / 2.0) },
            sig.time.map { exp(-pow(($0 - 40.0) / 35.0, 2.0)) },
            sig.time.map { exp(-pow(($0 - 90.0) / 30.0, 2.0)) },
            TinySleepFilters.zScore(TinySleepFilters.gaussianFilter1d(sig.var5, sigma: 3.0), floor: 0.1),
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(sig.var13, size: 31), floor: 0.1),
            TinySleepFilters.zScore(rapidVar, floor: 0.1),
            TinySleepFilters.subtract(rapidVar, TinySleepFilters.uniformFilter1d(rapidVar, size: 45)),
            TinySleepFilters.zScore(sdHr7, floor: 0.1),
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(sig.diff.map(sqrt), size: 5), floor: 0.1),
            TinySleepFilters.zScore(
                TinySleepFilters.uniformFilter1d(sig.diff.map { min($0, 6.0) }, size: 17), floor: 0.1
            ),
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(rapid, size: 5)),
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(rapid, size: 21)),
            TinySleepFilters.zScore(TinySleepFilters.subtract(smooth12, localMean)),
            TinySleepFilters.zScore(
                TinySleepFilters.subtract(localMean, TinySleepFilters.uniformFilter1d(sig.normHr, size: 101))
            ),
            TinySleepFilters.zScore(TinySleepFilters.subtract(smooth25, smooth8)),
            TinySleepFilters.zScore(detrendSq),
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(detrendSq, size: 21)),
            TinySleepFilters.zScore(
                TinySleepFilters.subtract(smooth25, TinySleepFilters.uniformFilter1d(sig.normHr, size: 151))
            ),
            TinySleepFilters.zScore(TinySleepFilters.subtract(sdNorm[0], sdNorm[1]), floor: 0.15),
            TinySleepFilters.zScore(TinySleepFilters.subtract(sdNorm[2], sdNorm[3]), floor: 0.15),
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(posExcess, size: 13)),
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(negExcess, size: 13)),
            TinySleepFilters.zScore(TinySleepFilters.subtract(sig.var13, sig.diffVar), floor: 0.1),
            TinySleepFilters.zScore(TinySleepFilters.subtract(sig.var5, sig.diffVar), floor: 0.1),
            TinySleepFilters.zScore(sdNorm25),
            TinySleepFilters.zScore(jumpSmooth)
        ]
    }

    static func motionContextActivityColumns(
        quietAct: [Double],
        elevatedAct: [Double],
        strong: [Double],
        flat: [Double],
        motionSig: MotionSignals
    ) -> [[Double]] {
        let strongActive = strong.map { $0 > 0.2 }
        let revStrongDist = Array(TinySleepFilters.distance(Array(strongActive.reversed())).reversed())
        let absGradQuiet = TinySleepFilters.gradient(quietAct).map(abs)
        return [
            quietAct,
            TinySleepFilters.zScore(quietAct, floor: 0.05),
            flat,
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(quietAct, size: 21), floor: 0.04),
            TinySleepFilters.zScore(TinySleepFilters.rollingStd(quietAct, window: 9), floor: 0.025),
            TinySleepFilters.zScore(TinySleepFilters.rollingStd(quietAct, window: 21), floor: 0.025),
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(absGradQuiet, size: 9), floor: 0.02),
            elevatedAct,
            strong,
            TinySleepFilters.distance(strongActive),
            revStrongDist,
            TinySleepFilters.uniformFilter1d(strong, size: 3),
            TinySleepFilters.uniformFilter1d(strong, size: 11),
            TinySleepFilters.uniformFilter1d(strong, size: 33),
            TinySleepFilters.uniformFilter1d(motionSig.ibiValidFloat, size: 9),
            TinySleepFilters.uniformFilter1d(motionSig.okFloat, size: 9)
        ]
    }

    static func motionContextIbiColumns(
        hrSig: HeartRateSignals,
        motionSig: MotionSignals,
        strong: [Double]
    ) -> [[Double]] {
        let strongMask = strong.map { $0 > 0.5 ? 1.0 : 0.0 }
        let maskedIbi = zip(strong, motionSig.logIbi).map { $0 > 0.5 ? 0.0 : $1 }
        let quietNum = TinySleepFilters.uniformFilter1d(maskedIbi, size: 9)
        let quietDen = TinySleepFilters.uniformFilter1d(strongMask, size: 9).map { max(0.125, 1.0 - $0) }
        let quietIbi = zip(quietNum, quietDen).map(/)
        let ibiMean21 = TinySleepFilters.uniformFilter1d(motionSig.logIbi, size: 21)
        let ibiMean81 = TinySleepFilters.uniformFilter1d(motionSig.logIbi, size: 81)
        let hrMean21 = TinySleepFilters.uniformFilter1d(hrSig.normHr, size: 21)
        let ibiHrCov = TinySleepFilters.multiply(
            TinySleepFilters.subtract(motionSig.logIbi, ibiMean21),
            TinySleepFilters.subtract(hrSig.normHr, hrMean21)
        )
        let ibiDev5 = zip(motionSig.logIbi, motionSig.ibiMean5).map { abs($0 - $1) }
        return [
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(ibiDev5, size: 11), floor: 0.025),
            TinySleepFilters.zScore(quietIbi, floor: 0.1),
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(motionSig.logIbi, size: 3), floor: 0.1),
            TinySleepFilters.zScore(TinySleepFilters.subtract(ibiMean21, ibiMean81), floor: 0.1),
            TinySleepFilters.zScore(TinySleepFilters.subtract(motionSig.ibiMean5, ibiMean21), floor: 0.05),
            TinySleepFilters.zScore(TinySleepFilters.uniformFilter1d(ibiHrCov, size: 11), floor: 0.02)
        ]
    }

    static func fastDynamicsWindowColumns(
        moments: FastDynamicsBuffers,
        fastSq: [Double],
        midSq: [Double],
        width: Int
    ) -> [[Double]] {
        let power = TinySleepFilters.uniformFilter1d(moments.sqVals, size: width)
        let meanEnergy = TinySleepFilters.uniformFilter1d(moments.energy, size: width)
        let meanLag = TinySleepFilters.uniformFilter1d(moments.lagProd, size: width)
        let meanRev = TinySleepFilters.uniformFilter1d(moments.reversal, size: width)
        let meanFast = TinySleepFilters.uniformFilter1d(fastSq, size: width)
        let meanMid = TinySleepFilters.uniformFilter1d(midSq, size: width)
        let meanCube = TinySleepFilters.uniformFilter1d(moments.cubeVals, size: width)
        let meanQuad = TinySleepFilters.uniformFilter1d(moments.quadVals, size: width)
        return [
            TinySleepFilters.zScore(meanEnergy.map { log(0.01 + $0) }),
            TinySleepFilters.zScore(zip(meanLag, power).map { $0 / (0.01 + $1) }),
            TinySleepFilters.zScore(meanRev),
            TinySleepFilters.zScore(zip(meanFast, meanMid).map { log(0.01 + $0) - log(0.01 + $1) }),
            TinySleepFilters.zScore(zip(meanCube, power).map { $0 / pow(0.02 + $1, 1.5) }),
            TinySleepFilters.zScore(zip(meanQuad, power).map {
                let den = 0.02 + $1
                return $0 / (den * den)
            })
        ]
    }
}
