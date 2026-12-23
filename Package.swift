// swift-tools-version: 5.9
import PackageDescription

let package = Package(
    name: "Kirinki",
    platforms: [
        .iOS(.v17),
        .macOS(.v14),
    ],
    products: [
        .library(
            name: "Kirinki",
            targets: ["Kirinki"]
        ),
    ],
    targets: [
        .target(
            name: "Kirinki",
            path: "Sources/Kirinki"
        ),
        .testTarget(
            name: "KirinkiTests",
            dependencies: ["Kirinki"],
            path: "Tests/KirinkiTests"
        ),
    ]
)
