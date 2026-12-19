// swift-tools-version: 5.9
// The swift-tools-version declares the minimum version of Swift required to build this package.

import PackageDescription

let package = Package(
    name: "vad_plus",
    platforms: [
        .macOS("13.4")
    ],
    products: [
        // Dynamic, so the @_cdecl FFI functions (looked up by name from Dart,
        // never referenced by the app) are neither dead-stripped nor dropped.
        .library(name: "vad-plus", type: .dynamic, targets: ["vad_plus"])
    ],
    targets: [
        .target(
            name: "vad_plus",
            resources: [
                .copy("Resources/silero_vad_v6_16k.mlmodelc"),
                .copy("Resources/silero_vad_v6_8k.mlmodelc")
            ]
        )
    ]
)
