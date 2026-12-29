// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

import Foundation

public enum SleepStage: Int, Codable, Hashable, Sendable, CaseIterable {
    case awake = 0
    case core = 1
    case deep = 2
    case rem = 3

    public var label: String {
        switch self {
        case .awake: "awake"
        case .core: "core"
        case .deep: "deep"
        case .rem: "rem"
        }
    }
}

public enum SleepModelId: String, Codable, Hashable, Sendable, CaseIterable {
    case bcFull4B = "BC_F"
    case bgSession4B = "BG_T"
    case alHeartRate1m = "AL_H"
    case bFull4BSymbolic = "B_F"
    case bSession4BSymbolic = "B_T"
    case mHeartRate1mSymbolic = "M_H"

    public var fileName: String {
        "\(rawValue).bin"
    }

    public var requiresMotion: Bool {
        switch self {
        case .bcFull4B, .bgSession4B, .bFull4BSymbolic, .bSession4BSymbolic:
            true
        case .alHeartRate1m, .mHeartRate1mSymbolic:
            false
        }
    }

    public var minMinutes: Int {
        switch self {
        case .bcFull4B:
            202
        case .bgSession4B, .alHeartRate1m, .bFull4BSymbolic, .bSession4BSymbolic, .mHeartRate1mSymbolic:
            2
        }
    }
}

public enum SleepInputError: Error, Equatable, Sendable {
    case insufficientLength(minRequired: Int, actual: Int)
    case nonFiniteValues(stream: String)
    case mismatchedLength(stream: String, expected: Int, actual: Int)
    case missingMotionStreams
    case nonBinarySpike
}

public struct SleepInput: Equatable, Sendable {
    public let hrSpot: [Double]
    public let madU8: [Double]?
    public let spike: [Double]?
    public let ibiProxy: [Double]?

    public var count: Int {
        hrSpot.count
    }

    public init(
        hrSpot: [Double],
        madU8: [Double]? = nil,
        spike: [Double]? = nil,
        ibiProxy: [Double]? = nil
    ) {
        self.hrSpot = hrSpot
        self.madU8 = madU8
        self.spike = spike
        self.ibiProxy = ibiProxy
    }

    public init(
        hrSpot: [Int],
        madU8: [Int]? = nil,
        spike: [Int]? = nil,
        ibiProxy: [Int]? = nil
    ) {
        self.hrSpot = hrSpot.map(Double.init)
        self.madU8 = madU8?.map(Double.init)
        self.spike = spike?.map(Double.init)
        self.ibiProxy = ibiProxy?.map(Double.init)
    }

    public func validate(for model: SleepModelId) throws {
        guard hrSpot.count >= model.minMinutes else {
            throw SleepInputError.insufficientLength(minRequired: model.minMinutes, actual: hrSpot.count)
        }
        guard hrSpot.allSatisfy(\.isFinite) else {
            throw SleepInputError.nonFiniteValues(stream: "hrSpot")
        }
        if let madU8 {
            guard madU8.count == hrSpot.count else {
                throw SleepInputError.mismatchedLength(stream: "madU8", expected: hrSpot.count, actual: madU8.count)
            }
            guard madU8.allSatisfy(\.isFinite) else {
                throw SleepInputError.nonFiniteValues(stream: "madU8")
            }
        }
        if let spike {
            guard spike.count == hrSpot.count else {
                throw SleepInputError.mismatchedLength(stream: "spike", expected: hrSpot.count, actual: spike.count)
            }
            guard spike.allSatisfy(\.isFinite) else {
                throw SleepInputError.nonFiniteValues(stream: "spike")
            }
            guard spike.allSatisfy({ $0 == 0.0 || $0 == 1.0 }) else {
                throw SleepInputError.nonBinarySpike
            }
        }
        if let ibiProxy {
            guard ibiProxy.count == hrSpot.count else {
                throw SleepInputError.mismatchedLength(
                    stream: "ibiProxy",
                    expected: hrSpot.count,
                    actual: ibiProxy.count
                )
            }
            guard ibiProxy.allSatisfy(\.isFinite) else {
                throw SleepInputError.nonFiniteValues(stream: "ibiProxy")
            }
        }
        if model.requiresMotion, madU8 == nil || spike == nil || ibiProxy == nil {
            throw SleepInputError.missingMotionStreams
        }
    }

    public func sliced(_ range: Range<Int>) -> SleepInput {
        SleepInput(
            hrSpot: Array(hrSpot[range]),
            madU8: madU8.map { Array($0[range]) },
            spike: spike.map { Array($0[range]) },
            ibiProxy: ibiProxy.map { Array($0[range]) }
        )
    }
}

public struct SleepPrediction: Equatable, Sendable {
    public let model: SleepModelId
    public let stageIndices: [Int]
    public let stages: [SleepStage]
    public let cropStart: Int?
    public let cropEnd: Int?

    public var counts: [Int] {
        var result = [0, 0, 0, 0]
        for idx in stageIndices where idx >= 0 && idx < 4 {
            result[idx] += 1
        }
        return result
    }

    public init(
        model: SleepModelId,
        stageIndices: [Int],
        cropStart: Int? = nil,
        cropEnd: Int? = nil
    ) {
        self.model = model
        self.stageIndices = stageIndices
        stages = stageIndices.map { SleepStage(rawValue: $0) ?? .awake }
        self.cropStart = cropStart
        self.cropEnd = cropEnd
    }
}

public struct SleepTensor: Equatable, Sendable {
    public let shape: [Int]
    public let values: [Float]

    public var count: Int {
        values.count
    }

    public init(shape: [Int], values: [Float]) {
        self.shape = shape
        self.values = values
    }
}

public enum SleepUnpackError: Error, Equatable, Sendable {
    case invalidHeader
    case truncatedBlob
    case invalidShape
    case unexpectedWeights(expectedTensors: Int, actualTensors: Int)
}

public enum SleepBlobUnpacker {
    private static let magicSLP1: [UInt8] = [0x53, 0x4C, 0x50, 0x31]
    private static let magicSLQ1: [UInt8] = [0x53, 0x4C, 0x51, 0x31]

    public static func unpack(_ data: Data) throws -> [SleepTensor] {
        let bytes = [UInt8](data)
        guard bytes.count >= 4 else { throw SleepUnpackError.invalidHeader }
        let header = Array(bytes[0 ..< 4])
        guard header == magicSLP1 || header == magicSLQ1 else {
            throw SleepUnpackError.invalidHeader
        }
        var offset = 4
        var tensors: [SleepTensor] = []
        while offset < bytes.count {
            let tag = bytes[offset]
            let dims = Int(tag & 0x7F)
            let isQuantized = (tag & 0x80) != 0
            offset += 1
            guard dims > 0 else { throw SleepUnpackError.invalidShape }
            let (dimsBytes, dimsOverflow) = dims.multipliedReportingOverflow(by: 2)
            guard !dimsOverflow, bytes.count - offset >= dimsBytes else {
                throw SleepUnpackError.truncatedBlob
            }
            var shape: [Int] = []
            shape.reserveCapacity(dims)
            var total = 1
            for _ in 0 ..< dims {
                let dimSize = Int(readUInt16LE(bytes, offset: offset))
                offset += 2
                guard dimSize > 0 else { throw SleepUnpackError.invalidShape }
                let (nextTotal, totalOverflow) = total.multipliedReportingOverflow(by: dimSize)
                guard !totalOverflow else { throw SleepUnpackError.invalidShape }
                shape.append(dimSize)
                total = nextTotal
            }
            let values = try decodeTensorValues(
                bytes: bytes,
                offset: &offset,
                shape: shape,
                total: total,
                isQuantized: isQuantized
            )
            tensors.append(SleepTensor(shape: shape, values: values))
        }
        return tensors
    }

    public static func float16BitsToFloat(_ bits: UInt16) -> Float {
        let sign = UInt32(bits & 0x8000) << 16
        let exp = Int((bits >> 10) & 0x1F)
        let mant = UInt32(bits & 0x03FF)
        if exp == 0 {
            if mant == 0 {
                return Float(bitPattern: sign)
            }
            var normalized = mant
            var shift = 0
            while (normalized & 0x0400) == 0 {
                normalized <<= 1
                shift += 1
            }
            let exp32 = UInt32(113 - shift) << 23
            let mant32 = (normalized & 0x03FF) << 13
            return Float(bitPattern: sign | exp32 | mant32)
        }
        if exp == 31 {
            return Float(bitPattern: sign | 0x7F80_0000 | (mant << 13))
        }
        let exp32 = UInt32(exp + 112) << 23
        return Float(bitPattern: sign | exp32 | (mant << 13))
    }

    private static func decodeTensorValues(
        bytes: [UInt8],
        offset: inout Int,
        shape: [Int],
        total: Int,
        isQuantized: Bool
    ) throws -> [Float] {
        let remaining = bytes.count - offset
        if isQuantized {
            let channels = shape[0]
            let inner = total / channels
            let (scaleBytes, scaleOverflow) = channels.multipliedReportingOverflow(by: 2)
            let (neededBytes, neededOverflow) = scaleBytes.addingReportingOverflow(total)
            guard !scaleOverflow, !neededOverflow, remaining >= neededBytes else {
                throw SleepUnpackError.truncatedBlob
            }
            var scales = [Float](repeating: 0, count: channels)
            for idx in 0 ..< channels {
                scales[idx] = float16BitsToFloat(readUInt16LE(bytes, offset: offset))
                offset += 2
            }
            var values = [Float](repeating: 0, count: total)
            for channel in 0 ..< channels {
                let scale = scales[channel]
                let base = channel * inner
                for elem in 0 ..< inner {
                    let quantized = Int8(bitPattern: bytes[offset])
                    offset += 1
                    values[base + elem] = Float(quantized) * scale
                }
            }
            return values
        }
        let (neededBytes, mulOverflow) = total.multipliedReportingOverflow(by: 2)
        guard !mulOverflow, remaining >= neededBytes else {
            throw SleepUnpackError.truncatedBlob
        }
        var values = [Float](repeating: 0, count: total)
        for idx in 0 ..< total {
            values[idx] = float16BitsToFloat(readUInt16LE(bytes, offset: offset))
            offset += 2
        }
        return values
    }

    private static func readUInt16LE(_ bytes: [UInt8], offset: Int) -> UInt16 {
        UInt16(bytes[offset]) | (UInt16(bytes[offset + 1]) << 8)
    }
}
