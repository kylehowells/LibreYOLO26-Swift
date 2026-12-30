import CoreML

/// A task identified by the model's embedded metadata.
public enum ModelTask: String, CaseIterable, Codable, Sendable {
  /// COCO object detection.
  case detection = "det"
  /// Detection using the Objects365 vocabulary.
  case objects365 = "obj365"
  /// Each object has its own binary mask.
  case segmentation = "seg"
  /// Human pose with 17 anatomical landmarks.
  case pose
  /// Objects enclosed by rotated rectangles.
  case orientedDetection = "obb"
  /// Whole-image classification.
  case classification = "cls"
}

/// Network capacity, independent of image resolution.
public enum ModelSize: String, CaseIterable, Codable, Sendable {
  /// Nano.
  case nano = "n"
  /// Small.
  case small = "s"
  /// Medium.
  case medium = "m"
  /// Large.
  case large = "l"
  /// Extra large.
  case extraLarge = "xl"
}

/// Read-only properties of a loaded checkpoint.
public struct ModelInfo: Codable, Sendable {
  /// Task and vocabulary of this checkpoint.
  public let task: ModelTask
  /// Capacity read from the checkpoint, independent of the filename.
  public let size: ModelSize
  /// Labels indexed by the zero-based class identifier.
  public let labels: [String]
  /// Side length of the square input in pixels.
  public let inputSize: Int
}

/// Inference configuration stored alongside public model information.
struct Metadata: Decodable {
  let task: ModelTask
  let variant: ModelSize
  let labels: [String]
  let size: Int
  let decoder: String?
  let iou, alpha: Float
  var info: ModelInfo { ModelInfo(task: task, size: variant, labels: labels, inputSize: size) }

  static func read(_ model: MLModel) throws -> Self {
    guard let meta = model.modelDescription.metadata[.creatorDefinedKey] as? [String: String],
      let json = meta["ly26"],
      let value = try? JSONDecoder().decode(Self.self, from: Data(json.utf8)),
      !value.labels.isEmpty, value.size > 0, (0...1).contains(value.iou),
      (0...1).contains(value.alpha)
    else { throw YOLO26Error.invalidModel }
    return value
  }

  func validate(_ model: MLModel, expected: [ModelTask]) throws {
    guard expected.contains(task) else {
      throw YOLO26Error.incompatibleModel(expected: expected, actual: task)
    }
    let description = model.modelDescription
    guard let image = description.inputDescriptionsByName["image"]?.imageConstraint,
      image.pixelsWide == size, image.pixelsHigh == size,
      decoder == nil
        || (task == .pose && decoder == "LibreYOLO26" + variant.rawValue + "-keypoints")
    else { throw YOLO26Error.invalidModel }
    func shape(_ name: String) -> [Int] {
      guard let a = description.outputDescriptionsByName[name]?.multiArrayConstraint,
        a.dataType == .float32
      else { return [] }
      return a.shape.map(\.intValue)
    }
    if task == .classification {
      guard shape("logits") == [1, labels.count] else { throw YOLO26Error.invalidModel }
      return
    }
    let scores = shape("scores")
    guard scores.count == 3, scores[0] == 1, scores[1] > 0, scores[2] == labels.count
    else { throw YOLO26Error.invalidModel }
    let n = scores[1]
    guard shape("boxes") == [1, n, task == .orientedDetection ? 5 : 4],
      alpha == 0 || shape("quality") == [1, n, 1]
    else { throw YOLO26Error.invalidModel }
    switch task {
    case .segmentation:
      guard let channels = shape("coeff").last, channels > 0, shape("coeff") == [1, n, channels],
        shape("proto") == [1, channels, size / 4, size / 4]
      else { throw YOLO26Error.invalidModel }
    case .pose where decoder != nil:
      guard let channels = shape("vectors").last, channels > 0,
        shape("vectors") == [1, n, channels],
        shape("visibility") == [1, n, 17],
        n == (size / 16) * (size / 16) + (size / 32) * (size / 32)
      else { throw YOLO26Error.invalidModel }
    case .pose:
      guard shape("points") == [1, n, 17, 3] else { throw YOLO26Error.invalidModel }
    default: break
    }
  }
}

/// Errors specific to model loading and inference. Core ML and cancellation errors can also propagate.
public enum YOLO26Error: LocalizedError, Sendable {
  /// Missing metadata or incompatible input or output tensors.
  case invalidModel
  /// The wrapper accepts the expected tasks, but the checkpoint declares the actual task.
  case incompatibleModel(expected: [ModelTask], actual: ModelTask)
  /// No compiled pose decoder exists at this URL.
  case missingPoseDecoder(URL)
  /// The decoder does not match the primary pose model.
  case incompatiblePoseDecoder
  /// The image could not be decoded or has an invalid extent.
  case invalidImage
  /// Core Video could not allocate the model's input storage.
  case pixelBufferAllocationFailed
  /// Core Image could not read the Metal texture.
  case unsupportedTexture
  /// Prediction returned incompatible tensors.
  case invalidModelOutput
  /// The crop is empty or could not be rendered.
  case maskImageCreationFailed
  /// The requested classification count must be positive or nil.
  case invalidTopK(Int)
  /// The confidence threshold must be finite and between zero and one.
  case invalidThreshold(Float)
  /// The maximum number of results must be positive or nil.
  case invalidLimit(Int)

  /// A human-readable explanation of the error.
  public var errorDescription: String? {
    switch self {
    case .invalidModel:
      return "The checkpoint is missing LibreYOLO26 metadata or compatible tensors."
    case .incompatibleModel(let expected, let actual):
      return
        "Expected \(expected.map(\.rawValue).joined(separator: " or ")), received \(actual.rawValue)."
    case .missingPoseDecoder(let url): return "Missing pose decoder at \(url.path)."
    case .incompatiblePoseDecoder: return "The keypoint decoder does not match this pose model."
    case .invalidImage: return "Could not read the image or its pixel dimensions."
    case .pixelBufferAllocationFailed: return "Could not allocate an input buffer."
    case .unsupportedTexture: return "Core Image cannot read this texture."
    case .invalidModelOutput: return "The model returned unexpected data."
    case .maskImageCreationFailed: return "Could not render the mask as an image."
    case .invalidTopK(let n): return "Expected a positive topK or nil, received \(n)."
    case .invalidThreshold(let t): return "Expected a threshold in 0...1, received \(t)."
    case .invalidLimit(let n): return "Expected a positive limit or nil, received \(n)."
    }
  }
}
