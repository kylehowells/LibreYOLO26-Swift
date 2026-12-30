import Accelerate
import CoreGraphics
import Foundation

/// Row-major binary pixels cropped to the object's extent in the source image.
public struct Mask: Codable, Sendable {
  /// Left edge of the crop in source pixels.
  public let x: Int
  /// Top edge of the crop in source pixels.
  public let y: Int
  /// Pixels per row.
  public let width: Int
  /// Number of rows.
  public let height: Int
  /// Binary data in row-major order. One denotes foreground and zero background.
  public let pixels: [UInt8]

  // Match upstream align_corners=false bilinear grid_sample on the logits.
  init(logits: [Float], side: Int, box: [Float], frame: Frame) {
    let l = max(0, Int(ceil(box[0] - 0.5)))
    let t = max(0, Int(ceil(box[1] - 0.5)))
    x = l
    y = t
    width = max(0, min(frame.width, Int(floor(box[2] - 0.5)) + 1) - l)
    height = max(0, min(frame.height, Int(floor(box[3] - 0.5)) + 1) - t)
    var result = [UInt8](repeating: 0, count: width * height)
    guard width > 0 && height > 0 else {
      pixels = []
      return
    }
    // Interpolate each prototype row just once. A zero border models grid_sample padding.
    let w = width
    let indices = (0..<w).map { i -> Float in
      let x = ((Float(i + l) + 0.5) * frame.scale + frame.dx) * 0.25 + 0.5
      return max(0, min(Float(side + 1).nextDown, x))
    }
    var padded = [Float](repeating: 0, count: side + 2)
    var upper = [Float](repeating: 0, count: w)
    var lower = upper
    func expand(_ j: Int, _ output: inout [Float]) {
      guard j >= 0 && j < side else {
        output = .init(repeating: 0, count: w)
        return
      }
      padded[1...side] = logits[j * side..<(j + 1) * side]
      vDSP_vlint(padded, indices, 1, &output, 1, vDSP_Length(w), vDSP_Length(side + 2))
    }
    var previous = -3
    for j in 0..<height {
      let v = ((Float(j + t) + 0.5) * frame.scale + frame.dy) * 0.25 - 0.5
      let iy = Int(floor(v))
      let fy = v - Float(iy)
      if iy != previous {
        if iy == previous + 1 { swap(&upper, &lower) } else { expand(iy, &upper) }
        expand(iy + 1, &lower)
        previous = iy
      }
      for i in 0..<w {
        result[j * w + i] = upper[i] * (1 - fy) + lower[i] * fy > 0 ? 1 : 0
      }
    }
    pixels = result
  }
}

extension Mask {
  /// Exact clipped, integral source-pixel region occupied by this crop.
  public var rect: CGRect { CGRect(x: x, y: y, width: width, height: height) }

  /// Expands the cropped binary pixels into a grayscale image on demand.
  /// - Returns: An 8-bit image with black background and white foreground.
  /// - Throws: `YOLO26Error.maskImageCreationFailed` for an empty or invalid crop.
  public func makeCGImage() throws -> CGImage {
    let count = width.multipliedReportingOverflow(by: height)
    guard width > 0, height > 0, !count.overflow, count.partialValue == pixels.count,
      let provider = CGDataProvider(data: Data(pixels.map { $0 == 0 ? UInt8(0) : 255 }) as CFData),
      let image = CGImage(
        width: width, height: height, bitsPerComponent: 8, bitsPerPixel: 8,
        bytesPerRow: width, space: CGColorSpaceCreateDeviceGray(),
        bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue),
        provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)
    else { throw YOLO26Error.maskImageCreationFailed }
    return image
  }
}
