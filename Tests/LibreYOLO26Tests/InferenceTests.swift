import CoreImage
import CoreML
import Metal
import XCTest

@testable import LibreYOLO26

#if canImport(AppKit)
  import AppKit
#endif

final class InferenceTests: XCTestCase {
  func testGeometry() {
    XCTAssertEqual(overlap([1, 2, 3, 4], [2, 2, 4, 4]), 1 / 3, accuracy: 0.0001)
    let a: [Float] = [10, 10, 6, 2, 0]
    XCTAssertEqual(rotatedOverlap(a, a), 1, accuracy: 0.0001)
    XCTAssertEqual(rotatedOverlap(a, [10, 10, 6, 2, .pi / 2]), 0.2, accuracy: 0.0001)
    XCTAssertEqual(rotatedOverlap(a, [100, 100, 1, 2, 0]), 0)
  }

  // Exercise each API using the same image. Models and validation data are local only.
  func testInputs() async throws {
    guard let folder = ProcessInfo.processInfo.environment["LY26_ROOT"] else {
      throw XCTSkip("Set LY26_ROOT to run inference")
    }
    let root = URL(fileURLWithPath: folder)
    let source = try String(contentsOf: root.appendingPathComponent("results/det.txt")).split(
      separator: "\n")[0]
    let image = try XCTUnwrap(CIImage(contentsOf: root.appendingPathComponent(String(source))))
    let url = try await MLModel.compileModel(
      at: root.appendingPathComponent("converted/LibreYOLO26n.mlpackage"))
    defer { try? FileManager.default.removeItem(at: url) }
    let model = try YOLO26Detection(url: url)
    XCTAssertThrowsError(try YOLO26Classification(url: url)) { error in
      guard case YOLO26Error.incompatibleModel([.classification], .detection) = error
      else { return XCTFail("Wrong error: \(error)") }
    }
    let frame = try YOLO26(url: url, expected: [.detection]).prepare(image)
    let buffer = frame.pixels
    let sync: (CVPixelBuffer, Float, Int?) throws -> [Detection] = model.predict
    let expected = try sync(buffer, 0.25, 300)
    XCTAssertEqual(expected.first?.label, "dog")
    let actual = try await model.predict(buffer)
    XCTAssertEqual(expected.map(\.classID), actual.map(\.classID))
    let cg = try XCTUnwrap(
      CIContext().createCGImage(
        CIImage(cvPixelBuffer: buffer), from: CGRect(x: 0, y: 0, width: 640, height: 640)))
    let still = try await model.predict(cg)
    XCTAssertEqual(expected.first?.classID, still.first?.classID)
    #if canImport(AppKit)
      let native = NSImage(cgImage: cg, size: .zero)
      let mac = try await model.predict(native, limit: 1)
      XCTAssertEqual(mac.count, 1)
      XCTAssertEqual(mac.first?.classID, expected.first?.classID)
    #endif
    XCTAssertThrowsError(try sync(buffer, .nan, nil))
    XCTAssertThrowsError(try sync(buffer, 0, 0))
    XCTAssertEqual(try sync(buffer, 0.25, nil).count, expected.count)
    let gpu = try XCTUnwrap(MTLCreateSystemDefaultDevice())
    var cache: CVMetalTextureCache?
    CVMetalTextureCacheCreate(nil, nil, gpu, nil, &cache)
    var ref: CVMetalTexture?
    CVMetalTextureCacheCreateTextureFromImage(
      nil, try XCTUnwrap(cache), buffer, nil, .bgra8Unorm, 640, 640, 0, &ref)
    let texture = try XCTUnwrap(CVMetalTextureGetTexture(try XCTUnwrap(ref)))
    let metal = try await model.predict(texture)
    withExtendedLifetime(ref) {}
    let a = try XCTUnwrap(expected.first)
    let b = try XCTUnwrap(metal.first)
    XCTAssertEqual(a.classID, b.classID)
    let rectA = try XCTUnwrap(a.boundingBox).rect
    let rectB = try XCTUnwrap(b.boundingBox).rect
    let intersection = rectA.intersection(rectB)
    let area = intersection.width * intersection.height
    XCTAssertGreaterThan(
      area / (rectA.width * rectA.height + rectB.width * rectB.height - area), 0.95)
  }
}

extension InferenceTests {
  func testTaskOutputs() async throws {
    guard let folder = ProcessInfo.processInfo.environment["LY26_ROOT"] else {
      throw XCTSkip("Set LY26_ROOT to run inference")
    }
    let root = URL(fileURLWithPath: folder)
    let sizes =
      ProcessInfo.processInfo.environment["LY26_ALL_SIZES"] == "1"
      ? ["n", "s", "m", "l", "xl"] : ["n"]
    for size in sizes {
      for task in ["det", "cls", "poseSplit", "seg", "obj365", "obb"] {
        try await checkOutput(root: root, size: size, task: task)
      }
    }
  }

  private func checkOutput(root: URL, size: String, task: String) async throws {
    let stem = "LibreYOLO26" + size
    let suffix = task == "det" ? "" : "-" + task
    let paths = try String(contentsOf: root.appendingPathComponent("results/" + task + ".txt"))
      .split(separator: "\n")
    let source = paths[task == "poseSplit" ? 3 : 0]
    let image = try XCTUnwrap(CIImage(contentsOf: root.appendingPathComponent(String(source))))
    let base = root.appendingPathComponent("converted")
    let url = try await MLModel.compileModel(
      at: base.appendingPathComponent(stem + suffix + ".mlpackage"))
    defer { try? FileManager.default.removeItem(at: url) }
    var decoder: URL?
    if task == "poseSplit" {
      decoder = try await MLModel.compileModel(
        at: base.appendingPathComponent(stem + "-keypoints.mlpackage"))
    }
    defer { if let decoder { try? FileManager.default.removeItem(at: decoder) } }
    func check<T: Codable>(_ result: T, _ info: ModelInfo) throws -> T {
      XCTAssertEqual(info.size.rawValue, size)
      XCTAssertEqual(info.task.rawValue, task == "poseSplit" ? "pose" : task)
      return try JSONDecoder().decode(T.self, from: JSONEncoder().encode(result))
    }
    switch task {
    case "det", "obj365":
      let model = try YOLO26Detection(url: url)
      let results = try await model.predict(image)
      let first = try XCTUnwrap(results.first)
      XCTAssertEqual(model.info.labels.count, task == "det" ? 80 : 365)
      XCTAssertEqual(try check(first, model.info).boundingBox, first.boundingBox)
      XCTAssertTrue(first.confidence.isFinite)
    case "cls":
      let model = try YOLO26Classification(url: url)
      let results = try await model.predict(image)
      XCTAssertEqual(results.count, 5)
      let sync: (CIImage, Int?) throws -> [Classification] = model.predict
      let all = try sync(image, nil)
      XCTAssertEqual(all.count, 1000)
      XCTAssertEqual(Set(all.map(\.classID)).count, 1000)
      XCTAssertEqual(all.map(\.confidence).reduce(0, +), 1, accuracy: 0.0001)
      XCTAssertEqual(all.map(\.confidence), all.map(\.confidence).sorted(by: >))
      XCTAssertEqual(try sync(image, 1).first?.classID, results.first?.classID)
      let twenty = try await model.predict(image, topK: 20)
      XCTAssertEqual(twenty.count, 20)
      XCTAssertEqual(try sync(image, Int.max).count, 1000)
      XCTAssertThrowsError(try sync(image, 0))
      XCTAssertThrowsError(try sync(image, -1))
      XCTAssertEqual(try check(all, model.info).prefix(5).map(\.classID), results.map(\.classID))
    case "seg":
      let model = try YOLO26Segmentation(url: url)
      let results = try await model.predict(image)
      let first = try XCTUnwrap(results.first)
      let mask = try check(first, model.info).mask
      XCTAssertTrue(mask.pixels.contains(1))
      XCTAssertEqual(mask.pixels, first.mask.pixels)
      let rendered = try mask.makeCGImage()
      XCTAssertEqual(rendered.width, mask.width)
      XCTAssertEqual(rendered.height, mask.height)
      let data = try XCTUnwrap(rendered.dataProvider?.data)
      XCTAssertEqual(data as Data, Data(mask.pixels.map { $0 == 0 ? UInt8(0) : 255 }))
    case "poseSplit":
      let model = try YOLO26Pose(url: url, decoderURL: decoder)
      let results = try await model.predict(image)
      let first = try XCTUnwrap(results.first)
      let pose = try check(first, model.info)
      XCTAssertEqual(pose[.leftWrist], first[.leftWrist])
      XCTAssertTrue(BodyJoint.allCases.allSatisfy { pose[$0].visibility.isFinite })
      if size == "n" {
        XCTAssertThrowsError(try YOLO26Pose(url: url, decoderURL: url))
        XCTAssertThrowsError(
          try YOLO26Pose(url: url, decoderURL: url.appendingPathComponent("missing")))
        let dir = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: dir) }
        let renamed = dir.appendingPathComponent("renamed.mlmodelc")
        try FileManager.default.copyItem(at: url, to: renamed)
        try FileManager.default.copyItem(
          at: XCTUnwrap(decoder), to: dir.appendingPathComponent(stem + "-keypoints.mlmodelc"))
        XCTAssertEqual(try YOLO26Pose(url: renamed).info.size, .nano)
      }
      let crowded = try XCTUnwrap(
        CIImage(contentsOf: root.appendingPathComponent(String(paths[7]))))
      let sync: (CIImage, Float, Int?) throws -> [Pose] = model.predict
      let baseline = try sync(crowded, 0.25, 300)
      if size == "n" { XCTAssertGreaterThan(baseline.count, 8) }
      async let a = model.predict(crowded)
      async let b = model.predict(image)
      let (many, few) = try await (a, b)
      XCTAssertEqual(few.count, results.count)
      XCTAssertEqual(many.count, baseline.count)
      for (expected, actual) in zip(baseline, many) {
        let a = actual
        let b = expected
        for joint in BodyJoint.allCases {
          XCTAssertEqual(a[joint].x, b[joint].x, accuracy: 0.01)
          XCTAssertEqual(a[joint].y, b[joint].y, accuracy: 0.01)
          XCTAssertEqual(a[joint].visibility, b[joint].visibility, accuracy: 0.01)
        }
      }
    case "obb":
      let model = try YOLO26OrientedDetection(url: url)
      let results = try await model.predict(image)
      let first = try XCTUnwrap(results.first)
      XCTAssertEqual(try check(first, model.info).boundingBox, first.boundingBox)
      XCTAssertTrue(first.boundingBox.angleRadians.isFinite)
    default: XCTFail("Unexpected task")
    }
  }

  func testEmptyMask() throws {
    let mask = try JSONDecoder().decode(
      Mask.self, from: Data(#"{"x":0,"y":5,"width":0,"height":3,"pixels":[]}"#.utf8))
    XCTAssertEqual(mask.rect, CGRect(x: 0, y: 5, width: 0, height: 3))
    XCTAssertThrowsError(try mask.makeCGImage())
  }

  func testNamedGeometry() throws {
    let box = BoundingBox(minX: 10, minY: 20, maxX: 80, maxY: 120)
    XCTAssertEqual(box.rect, CGRect(x: 10, y: 20, width: 70, height: 100))
    XCTAssertEqual(box.center, CGPoint(x: 45, y: 70))
    let rotated = OrientedBoundingBox(centerX: 2, centerY: 1, width: 4, height: 2, angleRadians: 0)
    XCTAssertEqual(
      rotated.corners, [.zero, CGPoint(x: 4, y: 0), CGPoint(x: 4, y: 2), CGPoint(x: 0, y: 2)])
    let vertical = OrientedBoundingBox(
      centerX: 2, centerY: 1, width: 4, height: 2, angleRadians: .pi / 2)
    XCTAssertEqual(vertical.angleDegrees, 90, accuracy: 0.001)
    XCTAssertEqual(vertical.corners[0].x, 3, accuracy: 0.001)
    XCTAssertEqual(vertical.corners[0].y, -1, accuracy: 0.001)
    let joints = (0..<17).map { Keypoint(x: Float($0), y: 1, visibility: 0.8) }
    let pose = try Pose(
      classID: 0, label: "person", confidence: 1, qualityScore: 1, boundingBox: box, joints: joints)
    XCTAssertEqual(pose[.leftWrist].x, 9)
    XCTAssertEqual(pose[.rightAnkle].x, 16)
    XCTAssertThrowsError(
      try Pose(
        classID: 0, label: "person", confidence: 1, qualityScore: 1, boundingBox: box, joints: []))
    XCTAssertEqual(BodyJoint.connections.count, 19)
  }
}
