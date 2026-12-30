// swift-tools-version: 5.9
import PackageDescription

let package = Package(
  name: "LibreYOLO26", platforms: [.macOS(.v14), .iOS(.v17)],
  products: [.library(name: "LibreYOLO26", targets: ["LibreYOLO26"])],
  targets: [
    .target(name: "LibreYOLO26"),
    .testTarget(name: "LibreYOLO26Tests", dependencies: ["LibreYOLO26"]),
  ])
