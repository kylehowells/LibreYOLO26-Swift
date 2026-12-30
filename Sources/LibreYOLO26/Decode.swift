import Accelerate
import CoreML

func overlap(_ a: [Float], _ b: [Float]) -> Float {
  let w = min(a[2], b[2]) - max(a[0], b[0])
  let h = min(a[3], b[3]) - max(a[1], b[1])
  if min(w, h) <= 0 { return 0 }
  return w * h / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h)
}

extension YOLO26 {
  func decode(
    _ output: MLFeatureProvider, _ f: Frame, _ options: Options, batches: inout [PoseBatch]
  ) throws -> [Prediction] {
    let threshold = options.threshold
    var retained = [MLMultiArray]()
    func tensor(_ key: String) throws -> UnsafeBufferPointer<Float> {
      guard var a = output.featureValue(for: key)?.multiArrayValue, a.dataType == .float32 else {
        throw YOLO26Error.invalidModelOutput
      }
      var stride = 1
      for i in a.shape.indices.reversed() {
        if a.shape[i].intValue > 1 && a.strides[i].intValue != stride {
          let contiguous = try MLMultiArray(shape: a.shape, dataType: .float32)
          if #available(macOS 15, iOS 18, *) {
            a.transfer(to: contiguous)
          } else {
            let shape = a.shape.map { $0.intValue }
            let strides = a.strides.map { $0.intValue }
            let source = a.dataPointer.assumingMemoryBound(to: Float.self)
            let dest = contiguous.dataPointer.assumingMemoryBound(to: Float.self)
            for n in 0..<a.count {
              var j = n
              var offset = 0
              for k in shape.indices.reversed() {
                offset += (j % shape[k]) * strides[k]
                j /= shape[k]
              }
              dest[n] = source[offset]
            }
          }
          a = contiguous
          break
        }
        stride *= a.shape[i].intValue
      }
      retained.append(a)
      return UnsafeBufferPointer(
        start: a.dataPointer.assumingMemoryBound(to: Float.self), count: a.count)
    }
    defer { withExtendedLifetime(retained) {} }
    let labels = spec.labels
    let nc = labels.count
    guard nc > 0 else { throw YOLO26Error.invalidModel }
    if spec.task == .classification {
      let logits = try tensor("logits")
      guard logits.count == nc, let peak = logits.max() else {
        throw YOLO26Error.invalidModelOutput
      }
      let exps = logits.map { exp($0 - peak) }
      let sum = exps.reduce(0, +)
      return exps.indices.sorted { exps[$0] > exps[$1] }.prefix(min(nc, options.topK ?? nc)).map {
        Prediction(
          classID: $0, label: labels[$0], confidence: exps[$0] / sum, qualityScore: exps[$0] / sum,
          result: .classification)
      }
    }
    let scores = try tensor("scores")
    let boxes = try tensor("boxes")
    let quality = spec.alpha > 0 ? try tensor("quality") : nil
    let points = spec.task == .pose && spec.decoder == nil ? try tensor("points") : nil
    let coeff = spec.task == .segmentation ? try tensor("coeff") : nil
    let proto = spec.task == .segmentation ? try tensor("proto") : nil
    let rotated = spec.task == .orientedDetection
    let dim = rotated ? 5 : 4
    let rows = scores.count / nc
    guard rows > 0 else { throw YOLO26Error.invalidModelOutput }
    let channels = (coeff?.count ?? 0) / rows
    guard scores.count == rows * nc, boxes.count == rows * dim,
      quality == nil || quality?.count == rows,
      points == nil || points?.count == rows * 51,
      coeff == nil || (channels > 0 && coeff?.count == rows * channels),
      proto == nil || proto?.count == channels * (spec.size / 4) * (spec.size / 4),
      spec.decoder == nil || rows == poseGridCount
    else { throw YOLO26Error.invalidModelOutput }
    var candidates = [(Int, Int, Float, Float)]()
    for i in 0..<(scores.count / nc) {
      var score: Float = 0
      var id: vDSP_Length = 0
      vDSP_maxvi(scores.baseAddress! + i * nc, 1, &score, &id, vDSP_Length(nc))
      guard score > (rotated ? min(0.01, threshold) : threshold) else { continue }
      let q =
        quality.map { pow(score, 1 - spec.alpha) * pow(max(1e-7, $0[i]), spec.alpha) } ?? score
      if rotated { score = q }
      if score > threshold { candidates.append((i, Int(id), score, q)) }
    }
    candidates.sort { $0.2 > $1.2 }
    var selected = [Int]()
    var kept = [Prediction]()
    var regions = [(id: Int, box: [Float])]()
    for (i, id, score, q) in candidates.prefix(
      spec.decoder == nil ? candidates.count : (options.limit ?? candidates.count))
    {
      var box = Array(boxes[i * dim..<(i + 1) * dim])
      guard box.allSatisfy({ $0.isFinite }) else { continue }
      for k in 0..<4 {
        let pad: Float = rotated && k >= 2 ? 0 : (k % 2 == 0 ? f.dx : f.dy)
        box[k] = (box[k] - pad) / f.scale
      }
      if regions.contains(where: {
        $0.id == id && (rotated ? rotatedOverlap($0.box, box) : overlap($0.box, box)) > spec.iou
      }) {
        continue
      }
      regions.append((id, box))
      selected.append(i)
      let result: PredictionResult
      if rotated {
        result = .orientedDetection(
          OrientedBoundingBox(
            centerX: box[0], centerY: box[1], width: box[2], height: box[3], angleRadians: box[4]))
      } else {
        let bounds = BoundingBox(minX: box[0], minY: box[1], maxX: box[2], maxY: box[3])
        if let points {
          let joints = BodyJoint.allCases.map { joint in
            let j = i * 51 + joint.rawValue * 3
            return Keypoint(
              x: (points[j] - f.dx) / f.scale, y: (points[j + 1] - f.dy) / f.scale,
              visibility: points[j + 2])
          }
          result = .pose(
            try Pose(
              classID: id, label: labels[id], confidence: score, qualityScore: q,
              boundingBox: bounds, joints: joints))
        } else if let proto, let coeff {
          let side = spec.size / 4
          let pixels = side * side
          var values = [Float](repeating: 0, count: pixels)
          vDSP_mmul(
            coeff.baseAddress! + i * channels, 1, proto.baseAddress!, 1, &values, 1, 1,
            vDSP_Length(pixels),
            vDSP_Length(channels))
          result = .segmentation(
            boundingBox: bounds, mask: Mask(logits: values, side: side, box: box, frame: f))
        } else {
          // Split pose predictions acquire their landmarks after NMS.
          result = .detection(bounds)
        }
      }
      kept.append(
        Prediction(
          classID: id, label: labels[id], confidence: score, qualityScore: q, result: result))
      if kept.count == options.limit { break }
    }
    if spec.decoder != nil && !selected.isEmpty {
      batches = try poseBatches(
        selected, vectors: tensor("vectors"), visibility: tensor("visibility"), boxes: boxes)
    }
    return kept
  }
}
