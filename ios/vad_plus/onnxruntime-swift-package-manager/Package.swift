// swift-tools-version: 5.6
// Vendored from microsoft/onnxruntime-swift-package-manager (1.20.0, MIT)
// because the upstream GitHub repository became unavailable (HTTP 404).
// The prebuilt C/C++ xcframework is still fetched from Microsoft's CDN with
// SHA-256 verification.

import PackageDescription

let package = Package(
    name: "onnxruntime",
    platforms: [.iOS(.v13), .macOS(.v11)],
    products: [
        .library(
            name: "onnxruntime",
            type: .static,
            targets: ["OnnxRuntimeBindings"]
        )
    ],
    dependencies: [],
    targets: [
        .target(
            name: "OnnxRuntimeBindings",
            dependencies: ["onnxruntime"],
            path: "objectivec",
            exclude: [
                "ReadMe.md",
                "format_objc.sh",
                "ort_checkpoint.mm",
                "ort_checkpoint_internal.h",
                "ort_training_session_internal.h",
                "ort_training_session.mm",
                "include/ort_checkpoint.h",
                "include/ort_training_session.h",
                "include/onnxruntime_training.h",
            ],
            cxxSettings: [
                .define("SPM_BUILD")
            ]
        ),
        .binaryTarget(
            name: "onnxruntime",
            url: "https://download.onnxruntime.ai/pod-archive-onnxruntime-c-1.20.0.zip",
            checksum: "50891a8aadd17d4811acb05ed151ba6c394129bb3ab14e843b0fc83a48d450ff"
        ),
    ],
    cxxLanguageStandard: .cxx17
)
