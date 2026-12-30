import Foundation

typealias Point = SIMD2<Float>
func polygon(_ b: [Float]) -> [Point] {
  let u = Point(cos(b[4]), sin(b[4]))
  let v = Point(-u.y, u.x)
  let c = Point(b[0], b[1])
  let w = u * (b[2] / 2)
  let h = v * (b[3] / 2)
  return [c - w - h, c + w - h, c + w + h, c - w + h]
}
private func cross(_ a: Point, _ b: Point) -> Float { a.x * b.y - a.y * b.x }

/// Clip a convex rectangle against each half-plane of the other rectangle.
func rotatedOverlap(_ a: [Float], _ b: [Float]) -> Float {
  if max(abs(a[0] - b[0]), abs(a[1] - b[1])) > (a[2] + a[3] + b[2] + b[3]) / 2 { return 0 }
  var p = polygon(a)
  let q = polygon(b)
  for i in 0..<4 {
    guard var prev = p.last else { return 0 }
    let edge = q[(i + 1) % 4] - q[i]
    var clipped = [Point]()
    for next in p {
      let u = cross(edge, prev - q[i])
      let v = cross(edge, next - q[i])
      if (u < 0) != (v < 0) { clipped.append(prev + (next - prev) * (u / (u - v))) }
      if v >= 0 { clipped.append(next) }
      prev = next
    }
    p = clipped
  }
  guard p.count >= 3 else { return 0 }
  var area: Float = 0
  for j in 2..<p.count { area += cross(p[j - 1] - p[0], p[j] - p[0]) / 2 }
  return area / max(1e-8, a[2] * a[3] + b[2] * b[3] - area)
}
