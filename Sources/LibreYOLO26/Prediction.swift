import CoreGraphics

/// An axis-aligned rectangle in source pixels, measured from the top left.
/// Edges may extend outside the image.
public struct BoundingBox: Codable, Sendable, Equatable {
  /// Left edge.
  public let minX: Float
  /// Top edge.
  public let minY: Float
  /// Right edge.
  public let maxX: Float
  /// Bottom edge.
  public let maxY: Float
  /// Horizontal extent in pixels.
  public var width: Float { maxX - minX }
  /// Vertical extent in pixels.
  public var height: Float { maxY - minY }
  /// Center in source pixels.
  public var center: CGPoint { CGPoint(x: rect.midX, y: rect.midY) }
  /// Rectangle in the same top-left coordinate system.
  public var rect: CGRect {
    CGRect(x: CGFloat(minX), y: CGFloat(minY), width: CGFloat(width), height: CGFloat(height))
  }
}

/// A rotated rectangle in source pixels, measured from the top left.
public struct OrientedBoundingBox: Codable, Sendable, Equatable {
  /// Horizontal position of the center.
  public let centerX: Float
  /// Vertical position of the center.
  public let centerY: Float
  /// Length along the rotated horizontal axis.
  public let width: Float
  /// Length along the rotated vertical axis.
  public let height: Float
  /// Clockwise rotation from the positive x-axis in image coordinates.
  public let angleRadians: Float
  /// Clockwise rotation in degrees in the top-left image coordinate system.
  public var angleDegrees: Float { angleRadians * 180 / .pi }
  /// Clockwise source-pixel vertices, starting at the local top left before rotation.
  public var corners: [CGPoint] {
    polygon([centerX, centerY, width, height, angleRadians]).map {
      CGPoint(x: CGFloat($0.x), y: CGFloat($0.y))
    }
  }
  /// Center in source pixels.
  public var center: CGPoint { CGPoint(x: CGFloat(centerX), y: CGFloat(centerY)) }
}

/// The person's anatomical sides, in COCO keypoint order.
public enum BodyJoint: Int, CaseIterable, Codable, Sendable {
  /// Nose.
  case nose
  /// Left eye.
  case leftEye
  /// Right eye.
  case rightEye
  /// Left ear.
  case leftEar
  /// Right ear.
  case rightEar
  /// Left shoulder.
  case leftShoulder
  /// Right shoulder.
  case rightShoulder
  /// Left elbow.
  case leftElbow
  /// Right elbow.
  case rightElbow
  /// Left wrist.
  case leftWrist
  /// Right wrist.
  case rightWrist
  /// Left hip.
  case leftHip
  /// Right hip.
  case rightHip
  /// Left knee.
  case leftKnee
  /// Right knee.
  case rightKnee
  /// Left ankle.
  case leftAnkle
  /// Right ankle.
  case rightAnkle

  /// Pairs of joints to connect when drawing a COCO skeleton.
  public static let connections: [(from: Self, to: Self)] = [
    (.leftAnkle, .leftKnee), (.leftKnee, .leftHip), (.rightAnkle, .rightKnee),
    (.rightKnee, .rightHip),
    (.leftHip, .rightHip), (.leftShoulder, .leftHip), (.rightShoulder, .rightHip),
    (.leftShoulder, .rightShoulder), (.leftShoulder, .leftElbow), (.rightShoulder, .rightElbow),
    (.leftElbow, .leftWrist), (.rightElbow, .rightWrist), (.leftEye, .rightEye), (.nose, .leftEye),
    (.nose, .rightEye), (.leftEye, .leftEar), (.rightEye, .rightEar), (.leftEar, .leftShoulder),
    (.rightEar, .rightShoulder),
  ]
}

/// One estimated joint. Low visibility makes its location less reliable.
public struct Keypoint: Codable, Sendable, Equatable {
  /// Horizontal source pixel coordinate from the left.
  public let x: Float
  /// Vertical source pixel coordinate from the top.
  public let y: Float
  /// Model's visibility score in the range 0...1.
  public let visibility: Float
  /// Position for drawing in image coordinates.
  public var position: CGPoint { CGPoint(x: CGFloat(x), y: CGFloat(y)) }
}

/// A detected person with all 17 joints. Read a joint with `pose[.leftWrist]`.
public struct Pose: Codable, Sendable {
  /// Zero-based index into the model's labels.
  public let classID: Int
  /// Category name from the checkpoint.
  public let label: String
  /// Probability or ranking confidence in 0...1.
  public let confidence: Float
  /// Quality-adjusted confidence for ranking instances.
  public let qualityScore: Float
  /// The detected person's extent.
  public let boundingBox: BoundingBox
  private let joints: [Keypoint]

  init(
    classID: Int, label: String, confidence: Float, qualityScore: Float, boundingBox: BoundingBox,
    joints: [Keypoint]
  ) throws {
    guard joints.count == BodyJoint.allCases.count else { throw YOLO26Error.invalidModelOutput }
    self.classID = classID
    self.label = label
    self.confidence = confidence
    self.qualityScore = qualityScore
    self.boundingBox = boundingBox
    self.joints = joints
  }

  private enum CodingKeys: CodingKey {
    case classID, label, confidence, qualityScore, boundingBox, joints
  }
  /// Decodes a pose and verifies all 17 landmarks are present.
  /// - Parameter decoder: A decoder containing the serialized pose.
  /// - Throws: A decoding error or `YOLO26Error.invalidModelOutput` for a wrong joint count.
  public init(from decoder: Decoder) throws {
    let values = try decoder.container(keyedBy: CodingKeys.self)
    try self.init(
      classID: values.decode(Int.self, forKey: .classID),
      label: values.decode(String.self, forKey: .label),
      confidence: values.decode(Float.self, forKey: .confidence),
      qualityScore: values.decode(Float.self, forKey: .qualityScore),
      boundingBox: values.decode(BoundingBox.self, forKey: .boundingBox),
      joints: values.decode([Keypoint].self, forKey: .joints))
  }

  /// Returns the requested joint, including its visibility estimate.
  /// - Parameter joint: The anatomical joint to inspect.
  /// - Returns: Coordinates in source pixels and a visibility score.
  public subscript(_ joint: BodyJoint) -> Keypoint { joints[joint.rawValue] }
}

/// Task-specific data associated with one prediction.
enum PredictionResult {
  /// A COCO or Objects365 detection.
  case detection(BoundingBox)
  /// A detected object with its cropped source-resolution mask.
  case segmentation(boundingBox: BoundingBox, mask: Mask)
  /// A person and their named body landmarks.
  case pose(Pose)
  /// A rotated object, including its orientation.
  case orientedDetection(OrientedBoundingBox)
  /// A label for the entire input image.
  case classification
}

/// A scored label and the matching task's output.
struct Prediction {
  /// Zero-based category index into the model's labels. Shared by objects of the same class.
  let classID: Int
  /// Category name from the checkpoint.
  let label: String
  /// Confidence used to rank predictions, in the range 0...1.
  let confidence: Float
  /// Quality-adjusted score for mask or pose ranking. Otherwise equal to confidence.
  let qualityScore: Float
  /// Geometry or task-specific details. Switch on this to handle every task.
  var result: PredictionResult

}

extension Pose {
  init(_ p: Prediction) throws {
    guard case .pose(let value) = p.result else { throw YOLO26Error.invalidModelOutput }
    self = value
  }
}

/// An object in the COCO or Objects365 vocabulary.
public struct Detection: Codable, Sendable {
  /// Zero-based index into the model's labels.
  public let classID: Int
  /// Category name from the checkpoint.
  public let label: String
  /// Probability or ranking confidence in 0...1.
  public let confidence: Float
  /// Extent of this instance in source pixels.
  public let boundingBox: BoundingBox
  init(_ p: Prediction) throws {
    guard case .detection(let box) = p.result else { throw YOLO26Error.invalidModelOutput }
    classID = p.classID
    label = p.label
    confidence = p.confidence
    boundingBox = box
  }
}

/// A detected instance and its binary mask.
public struct Segmentation: Codable, Sendable {
  /// Zero-based index into the model's labels.
  public let classID: Int
  /// Category name from the checkpoint.
  public let label: String
  /// Probability or ranking confidence in 0...1.
  public let confidence: Float
  /// Quality-adjusted confidence for ranking instances.
  public let qualityScore: Float
  /// Extent of this instance in source pixels.
  public let boundingBox: BoundingBox
  /// Cropped binary pixels of this instance.
  public let mask: Mask
  init(_ p: Prediction) throws {
    guard case .segmentation(let box, let mask) = p.result else {
      throw YOLO26Error.invalidModelOutput
    }
    classID = p.classID
    label = p.label
    confidence = p.confidence
    boundingBox = box
    qualityScore = p.qualityScore
    self.mask = mask
  }
}

/// An object enclosed by a rotated rectangle.
public struct OrientedDetection: Codable, Sendable {
  /// Zero-based index into the model's labels.
  public let classID: Int
  /// Category name from the checkpoint.
  public let label: String
  /// Probability or ranking confidence in 0...1.
  public let confidence: Float
  /// Extent of this instance in source pixels.
  public let boundingBox: OrientedBoundingBox
  init(_ p: Prediction) throws {
    guard case .orientedDetection(let box) = p.result else { throw YOLO26Error.invalidModelOutput }
    classID = p.classID
    label = p.label
    confidence = p.confidence
    boundingBox = box
  }
}

/// One category assigned to the entire image.
public struct Classification: Codable, Sendable {
  /// Zero-based index into the model's labels.
  public let classID: Int
  /// Category name from the checkpoint.
  public let label: String
  /// Probability or ranking confidence in 0...1.
  public let confidence: Float
  init(_ p: Prediction) throws {
    guard case .classification = p.result else { throw YOLO26Error.invalidModelOutput }
    classID = p.classID
    label = p.label
    confidence = p.confidence
  }
}
