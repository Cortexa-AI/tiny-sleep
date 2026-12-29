// swift-tools-version: 5.9
// Copyright 2026 Cortexa AI, Inc.
// Licensed under the Apache License, Version 2.0.

import PackageDescription

let package = Package(
    name: "TinySleep",
    platforms: [
        .iOS(.v16),
        .macOS(.v13)
    ],
    products: [
        .library(
            name: "TinySleep",
            targets: ["TinySleep"]
        )
    ],
    targets: [
        .target(
            name: "TinySleep",
            path: "Sources/TinySleep"
        ),
        .testTarget(
            name: "TinySleepTests",
            dependencies: ["TinySleep"],
            path: "Tests/TinySleepTests"
        )
    ]
)
