// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

import Foundation
import TinySleep
import XCTest

private struct GoldenFixture: Decodable {
    let schemaVersion: Int
    let contractId: String
    let classes: [String]
    let modelSha256: [String: String]
    let unpackChecks: [String: UnpackCheck]
    let cases: [GoldenCase]
}

private struct UnpackCheck: Decodable {
    let tensorCount: Int
    let totalValues: Int
    let shapes: [[Int]]
    let tensorSums: [Double]
    let firstValues: [Double]
    let lastValues: [Double]
}

private struct GoldenCase: Decodable {
    let id: String
    let model: String
    let hrSpot: [Int]
    let madU8: [Int]?
    let spike: [Int]?
    let ibiProxy: [Int]?
    let expectedCropStart: Int?
    let expectedCropEnd: Int?
    let expectedStages: [Int]
    let expectedCounts: [Int]
}

final class GoldenParityTests: XCTestCase {
    private static var repoRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent() // TinySleepTests
            .deletingLastPathComponent() // Tests
            .deletingLastPathComponent() // swift
            .deletingLastPathComponent() // tiny-sleep
    }

    private func loadGolden() throws -> GoldenFixture {
        let url = Self.repoRoot.appendingPathComponent("fixtures/golden_replay.json")
        let data = try Data(contentsOf: url)
        return try JSONDecoder().decode(GoldenFixture.self, from: data)
    }

    private func loadModelData(_ model: SleepModelId) throws -> Data {
        let url = Self.repoRoot.appendingPathComponent("models/\(model.fileName)")
        return try Data(contentsOf: url)
    }

    func testUnpackParityAllSixModels() throws {
        let golden = try loadGolden()
        for model in SleepModelId.allCases {
            let data = try loadModelData(model)
            let tensors = try SleepBlobUnpacker.unpack(data)
            let check = try XCTUnwrap(golden.unpackChecks[model.rawValue], "Missing unpack check for \(model.rawValue)")

            XCTAssertEqual(tensors.count, check.tensorCount, model.rawValue)
            XCTAssertEqual(tensors.reduce(0) { $0 + $1.count }, check.totalValues, model.rawValue)
            XCTAssertEqual(tensors.map(\.shape), check.shapes, model.rawValue)

            for (idx, tensor) in tensors.enumerated() {
                let sum = tensor.values.reduce(0.0) { $0 + Double($1) }
                XCTAssertEqual(sum, check.tensorSums[idx], accuracy: 1e-3, "\(model.rawValue) tensor \(idx) sum")
                XCTAssertEqual(Double(tensor.values[0]), check.firstValues[idx], accuracy: 1e-4, "\(model.rawValue) tensor \(idx) first")
                XCTAssertEqual(
                    Double(tensor.values[tensor.count - 1]),
                    check.lastValues[idx],
                    accuracy: 1e-4,
                    "\(model.rawValue) tensor \(idx) last"
                )
            }
        }
    }

    func testGoldenReplayExactParityAllSixModels() throws {
        let golden = try loadGolden()
        var weightsCache: [SleepModelId: [SleepTensor]] = [:]
        for model in SleepModelId.allCases {
            weightsCache[model] = try SleepBlobUnpacker.unpack(loadModelData(model))
        }

        var seenModels: Set<SleepModelId> = []
        for testCase in golden.cases {
            let model = try XCTUnwrap(SleepModelId(rawValue: testCase.model), "Unknown model \(testCase.model)")
            seenModels.insert(model)
            let input = SleepInput(
                hrSpot: testCase.hrSpot,
                madU8: testCase.madU8,
                spike: testCase.spike,
                ibiProxy: testCase.ibiProxy
            )
            let weights = try XCTUnwrap(weightsCache[model])
            let prediction = try TinySleepStager.predict(model: model, input: input, weights: weights)

            XCTAssertEqual(prediction.stageIndices, testCase.expectedStages, "Stage mismatch on \(testCase.id)")
            XCTAssertEqual(prediction.counts, testCase.expectedCounts, "Count mismatch on \(testCase.id)")
            if let expectedStart = testCase.expectedCropStart, let expectedEnd = testCase.expectedCropEnd {
                XCTAssertEqual(prediction.cropStart, expectedStart, "Crop start mismatch on \(testCase.id)")
                XCTAssertEqual(prediction.cropEnd, expectedEnd, "Crop end mismatch on \(testCase.id)")
            }
        }
        XCTAssertEqual(seenModels, Set(SleepModelId.allCases))
    }

    func testUnpackerRejectsMalformedBlobs() {
        XCTAssertThrowsError(try SleepBlobUnpacker.unpack(Data("BAD!".utf8)))
        XCTAssertThrowsError(try SleepBlobUnpacker.unpack(Data([0x53, 0x4C, 0x50, 0x31, 0x00])))
        XCTAssertThrowsError(try SleepBlobUnpacker.unpack(Data([0x53, 0x4C, 0x50, 0x31, 0x01, 0x00, 0x00])))
        XCTAssertThrowsError(try SleepBlobUnpacker.unpack(Data([0x53, 0x4C, 0x50, 0x31, 0x01, 0x04, 0x00, 0x00])))
    }
}
