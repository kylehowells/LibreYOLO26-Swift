import CoreML

/// Own the selected inputs so no borrowed tensor pointers cross an await.
struct PoseBatch {
  let input: MLFeatureProvider
  let visibility: [[Float]]
  let start: Int

  func apply(_ output: MLFeatureProvider, to predictions: inout [Prediction], frame: Frame) throws {
    guard let coords = output.featureValue(for: "coordinates")?.multiArrayValue,
      coords.count == 272
    else { throw YOLO26Error.invalidModelOutput }
    for (j, scores) in visibility.enumerated() {
      var result = [Keypoint]()
      result.reserveCapacity(17)
      for k in 0..<17 {
        let x = coords[j * 34 + k * 2].floatValue
        let y = coords[j * 34 + k * 2 + 1].floatValue
        result.append(
          Keypoint(
            x: (x - frame.dx) / frame.scale, y: (y - frame.dy) / frame.scale, visibility: scores[k])
        )
      }
      let prediction = predictions[start + j]
      guard case .detection(let bounds) = prediction.result else {
        throw YOLO26Error.invalidModelOutput
      }
      predictions[start + j].result = .pose(
        try Pose(
          classID: prediction.classID, label: prediction.label, confidence: prediction.confidence,
          qualityScore: prediction.qualityScore, boundingBox: bounds, joints: result))
    }
  }
}

extension YOLO26 {
  // All released pose heads use strides 16 and 32, in that order.
  var poseGridCount: Int {
    let first = spec.size / 16
    let second = spec.size / 32
    return first * first + second * second
  }

  /// DCC
  /// processes candidates independently, so discarded boxes need no decoding.
  func poseBatches(
    _ ids: [Int], vectors: UnsafeBufferPointer<Float>, visibility: UnsafeBufferPointer<Float>,
    boxes: UnsafeBufferPointer<Float>
  ) throws -> [PoseBatch] {
    let rows = poseGridCount
    let width = vectors.count / rows
    let packedWidth = width + 6
    guard width > 0, vectors.count == rows * width, visibility.count == rows * 17 else {
      throw YOLO26Error.invalidModelOutput
    }
    let first = spec.size / 16
    let boundary = first * first
    var batches = [PoseBatch]()
    for start in stride(from: 0, to: ids.count, by: 8) {
      let batch = ids[start..<min(start + 8, ids.count)]
      let packed = try MLMultiArray(
        shape: [1, 8, NSNumber(value: packedWidth)], dataType: .float32)
      let dst = packed.dataPointer.assumingMemoryBound(to: Float.self)
      dst.update(repeating: 0, count: packed.count)
      for (j, i) in batch.enumerated() {
        let p = dst + j * packedWidth
        p.update(from: vectors.baseAddress! + i * width, count: width)
        (p + width).update(from: boxes.baseAddress! + i * 4, count: 4)
        let grid = i < boundary ? first : spec.size / 32
        let index = i < boundary ? i : i - boundary
        p[width + 4] = (Float(index % grid) + 0.5) * Float(spec.size / grid)
        p[width + 5] = (Float(index / grid) + 0.5) * Float(spec.size / grid)
      }
      let input = try MLDictionaryFeatureProvider(dictionary: [
        "packed": MLFeatureValue(multiArray: packed)
      ])
      let scores = batch.map { Array(visibility[$0 * 17..<($0 + 1) * 17]) }
      batches.append(PoseBatch(input: input, visibility: scores, start: start))
    }
    return batches
  }
}
