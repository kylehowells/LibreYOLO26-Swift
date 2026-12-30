import CoreImage
import CoreML
import Metal

#if canImport(UIKit)
  import UIKit
#endif

#if canImport(AppKit)
  import AppKit
#endif

struct Options {
  let threshold: Float
  let limit: Int?
  let topK: Int?
  init(threshold: Float, limit: Int?) throws {
    guard (0...1).contains(threshold) else { throw YOLO26Error.invalidThreshold(threshold) }
    if let limit, limit <= 0 { throw YOLO26Error.invalidLimit(limit) }
    self.threshold = threshold
    self.limit = limit
    topK = nil
  }
  init(topK: Int?) throws {
    if let topK, topK <= 0 { throw YOLO26Error.invalidTopK(topK) }
    self.topK = topK
    threshold = 0
    limit = nil
  }
}

/// Prepared input and transform from original pixels to model coordinates.
struct Frame {
  /// Source width in pixels.
  let width: Int
  /// Source height in pixels.
  let height: Int
  /// Resized BGRA model input.
  let pixels: CVPixelBuffer
  /// Uniform resize factor before padding or cropping.
  let scale: Float
  /// Horizontal translation in input pixels.
  let dx: Float
  /// Vertical translation in input pixels.
  let dy: Float
}

/// Async predictions can overlap. Callers must give synchronous predictions
/// exclusive access to this instance, including when mixing both APIs.
final class YOLO26: @unchecked Sendable {
  /// Checkpoint metadata, including task and class names.
  let spec: Metadata
  let info: ModelInfo
  private let model: MLModel
  private let decoder: MLModel?
  private let context = CIContext(options: [
    .workingColorSpace: NSNull(), .cacheIntermediates: false,
  ])
  private let pool: CVPixelBufferPool

  /// Loads a compiled model. For split pose, supply decoderURL when the compiled
  /// keypoint decoder is outside the primary model's directory.
  init(url: URL, expected: [ModelTask], units: MLComputeUnits = .all, decoderURL: URL? = nil) throws
  {
    let config = MLModelConfiguration()
    config.computeUnits = units
    model = try MLModel(contentsOf: url, configuration: config)
    spec = try Metadata.read(model)
    try spec.validate(model, expected: expected)
    info = spec.info
    if let name = spec.decoder {
      let url =
        decoderURL ?? url.deletingLastPathComponent().appendingPathComponent(name + ".mlmodelc")
      guard FileManager.default.fileExists(atPath: url.path) else {
        throw YOLO26Error.missingPoseDecoder(url)
      }
      let companion = try MLModel(contentsOf: url, configuration: config)
      guard let meta = try? Metadata.read(companion), meta.task == .pose,
        meta.variant == spec.variant,
        meta.decoder == name, meta.size == spec.size,
        let channels = model.modelDescription.outputDescriptionsByName["vectors"]?
          .multiArrayConstraint?.shape.last?.intValue,
        let input = companion.modelDescription.inputDescriptionsByName["packed"]?
          .multiArrayConstraint,
        input.dataType == .float16 || input.dataType == .float32,
        input.shape.map(\.intValue) == [1, 8, channels + 6],
        let output = companion.modelDescription.outputDescriptionsByName["coordinates"]?
          .multiArrayConstraint,
        output.dataType == .float32, output.shape.map(\.intValue) == [1, 8, 17, 2]
      else { throw YOLO26Error.incompatiblePoseDecoder }
      decoder = companion
    } else {
      guard decoderURL == nil else { throw YOLO26Error.incompatiblePoseDecoder }
      decoder = nil
    }
    let attrs: [CFString: Any] = [
      kCVPixelBufferWidthKey: spec.size, kCVPixelBufferHeightKey: spec.size,
      kCVPixelBufferPixelFormatTypeKey: kCVPixelFormatType_32BGRA,
      kCVPixelBufferMetalCompatibilityKey: true,
      kCVPixelBufferIOSurfacePropertiesKey: [:],
    ]
    var p: CVPixelBufferPool?
    guard CVPixelBufferPoolCreate(nil, nil, attrs as CFDictionary, &p) == 0, let p else {
      throw YOLO26Error.pixelBufferAllocationFailed
    }
    pool = p
  }

  /// Resizes and pads the image, or center-crops it for classification.
  func prepare(_ image: CIImage) throws -> Frame {
    var out: CVPixelBuffer?
    guard CVPixelBufferPoolCreatePixelBuffer(nil, pool, &out) == 0, let out else {
      throw YOLO26Error.pixelBufferAllocationFailed
    }
    let e = image.extent
    let s = CGFloat(spec.size)
    guard e.width > 0, e.height > 0, !e.isInfinite else { throw YOLO26Error.invalidImage }
    let cls = spec.task == .classification
    let r = cls ? (s / 0.875) / min(e.width, e.height) : s / max(e.width, e.height)
    let w = max(1, (e.width * r).rounded(cls ? .down : .toNearestOrEven))
    let h = max(1, (e.height * r).rounded(cls ? .down : .toNearestOrEven))
    let x = floor((s - w) / 2)
    let y = floor((s - h) / 2)
    let source = image.transformed(by: .init(translationX: -e.minX, y: -e.minY))
    let transform = CGAffineTransform(scaleX: w / e.width, y: h / e.height)
    let clamped = source.clampedToExtent()
    // DOTA's fine vehicles are sensitive to Core Image's default smoothing on
    // large reductions. Match the reference detector's OpenCV bilinear resize.
    let resized =
      spec.task == .orientedDetection
      ? clamped.samplingLinear().transformed(by: transform, highQualityDownsample: false)
      : clamped.transformed(by: transform)
    let scaled =
      resized
      .cropped(to: CGRect(x: 0, y: 0, width: w, height: h))
      .transformed(by: .init(translationX: x, y: s - h - y))
    let background = CIImage(color: CIColor(red: 114 / 255, green: 114 / 255, blue: 114 / 255))
    context.render(
      scaled.composited(over: background), to: out, bounds: CGRect(x: 0, y: 0, width: s, height: s),
      colorSpace: nil)
    return Frame(
      width: Int(e.width), height: Int(e.height), pixels: out, scale: Float(r), dx: Float(x),
      dy: Float(y))
  }

  private func features(_ frame: Frame) throws -> MLFeatureProvider {
    try MLDictionaryFeatureProvider(dictionary: ["image": MLFeatureValue(pixelBuffer: frame.pixels)]
    )
  }

  /// Runs inference synchronously on the calling thread.
  /// You must ensure this call does not overlap any other prediction on the
  /// same instance, including async predictions. This applies on every thread.
  func forward(_ frame: Frame) throws -> MLFeatureProvider {
    try model.prediction(from: features(frame))
  }

  /// Runs inference synchronously on the calling thread.
  /// You must ensure this call does not overlap any other prediction on the
  /// same instance, including async predictions. This applies on every thread.
  func predict(_ image: CIImage, _ options: Options) throws -> [Prediction] {
    try autoreleasepool {
      let frame = try prepare(image)
      var batches = [PoseBatch]()
      var results = try decode(forward(frame), frame, options, batches: &batches)
      for batch in batches {
        guard let decoder else { throw YOLO26Error.invalidModel }
        let output = try decoder.prediction(from: batch.input)
        try batch.apply(output, to: &results, frame: frame)
      }
      return results
    }
  }

  // Async requests use native Core ML scheduling for both graphs.
  func predict(_ image: CIImage, _ options: Options) async throws -> [Prediction] {
    try Task.checkCancellation()
    let frame = try autoreleasepool { try prepare(image) }
    let output = try await model.prediction(from: features(frame))
    try Task.checkCancellation()
    var batches = [PoseBatch]()
    var results = try autoreleasepool { try decode(output, frame, options, batches: &batches) }
    for batch in batches {
      try Task.checkCancellation()
      guard let decoder else { throw YOLO26Error.invalidModel }
      let coordinates = try await decoder.prediction(from: batch.input)
      try batch.apply(coordinates, to: &results, frame: frame)
    }
    return results
  }

  func input(_ texture: MTLTexture) throws -> CIImage {
    guard let image = CIImage(mtlTexture: texture, options: [.colorSpace: NSNull()]) else {
      throw YOLO26Error.unsupportedTexture
    }
    return image.oriented(.downMirrored)
  }

  #if canImport(UIKit)
    func input(_ image: UIImage) throws -> CIImage {
      guard let ci = CIImage(image: image, options: [.applyOrientationProperty: true]) else {
        throw YOLO26Error.invalidImage
      }
      return ci
    }
  #endif
  #if canImport(AppKit)
    func input(_ image: NSImage) throws -> CIImage {
      guard let cg = image.cgImage(forProposedRect: nil, context: nil, hints: nil) else {
        throw YOLO26Error.invalidImage
      }
      return CIImage(cgImage: cg)
    }
  #endif
}
