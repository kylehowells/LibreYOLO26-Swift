# LibreYOLO26 for Swift

> **Model availability** — The Core ML uploads are pending. The Hugging Face links and download commands below will work once the models are public. In the meantime, [convert the original checkpoints locally](https://github.com/kylehowells/LibreYOLO26-Swift-Tools#convert-weights).

Run LibreYOLO26 on iOS 17+ and macOS 14+ with Core ML. The Swift package uses Apple frameworks only and supports six tasks in five model sizes.

[Installation](#install-the-package-and-the-weights) · [Quick start](#quick-start) · [Swift examples](#six-tasks) · [Swift vs. Python](#swift-vs-python)

![Six Swift inference examples showing a detected person, seven individually masked elephants, soccer players’ poses, Objects365 street detections, rotated boxes around two aircraft and a tiger classified with 72% confidence.](Assets/tasks.webp)

These examples show selected predictions from the medium models running in Swift. For training and fine-tuning, use [LibreYOLO26 Python](https://github.com/LibreYOLO/libreyolo26).

## Install the package and the weights

### 1. Add LibreYOLO26

In Xcode choose **File → Add Package Dependencies**, enter `https://github.com/kylehowells/LibreYOLO26-Swift.git` and add **LibreYOLO26** to your app target. Choose **Up to Next Minor Version** starting at `0.1.0`.

For a Swift package, add this entry to the package's `dependencies` array.

```swift
.package(url: "https://github.com/kylehowells/LibreYOLO26-Swift.git", .upToNextMinor(from: "0.1.0"))
```

Add the product to your target's `dependencies` array.

```swift
.product(name: "LibreYOLO26", package: "LibreYOLO26-Swift")
```

### 2. Choose a model

Weights ship separately. Start with **LibreYOLO26n** for a fast detector. Sizes in increasing order are `n` (nano), `s` (small), `m` (medium), `l` (large) and `xl` (extra large). Choose the task by suffix.

| Task | Nano model | Input | Swift type |
|---|---|---|---|
| Detection · COCO | LibreYOLO26n | 640 × 640 | `YOLO26Detection` |
| Detection · Objects365 | LibreYOLO26n-obj365 | 640 × 640 | `YOLO26Detection` |
| Instance segmentation | LibreYOLO26n-seg | 640 × 640 | `YOLO26Segmentation` |
| Human pose | LibreYOLO26n-pose | 640 × 640 | `YOLO26Pose` |
| Oriented boxes | LibreYOLO26n-obb | 1024 × 1024 | `YOLO26OrientedDetection` |
| Classification | LibreYOLO26n-cls | 224 × 224 | `YOLO26Classification` |

**Manual download** — Open the [Core ML collection on Hugging Face](https://huggingface.co/collections/iky1e/libreyolo26), select a model and follow its installation instructions. To download in a browser, open **Files and versions** and save all files under each `.mlpackage` with their original folder structure. Keep each `.mlpackage` directory intact. Pose includes both a `-poseSplit` package and a `-keypoints` decoder. The original Python `.pt` files cannot be opened by Core ML.

**Command line** — From the root of this repository, run the included [download script](Scripts/download-models.sh) with a current Hugging Face CLI that supports `hf cache verify`. If you installed via Xcode, you can also save just the script from that link and run it with Bash.

```bash
bash Scripts/download-models.sh detection nano
bash Scripts/download-models.sh pose medium --output ./Models
```

Tasks are `detection`, `objects365`, `segmentation`, `pose`, `orientedDetection` and `classification`. Sizes are `nano`, `small`, `medium`, `large` and `extraLarge`. The script downloads the latest selection, verifies the files against Hugging Face and installs them under `Models/` by default. It retrieves both pose components together and refuses to overwrite an existing package. Choose a fresh output directory for an update.

### 3. Bundle the model with your app

Drag the complete `.mlpackage` into Xcode, copy it into the project and check your app's target membership. For pose, add both same-size packages side by side and preserve their names. Set **Core ML Model Class Generation Language** to **None** in the target build settings. Xcode compiles each package into a bundled `.mlmodelc` directory.

Load the compiled URL once off the main thread and reuse the model. The app works offline with bundled weights.

## Quick start

The application chooses where its models live. This helper illustrates loading from the main app bundle. Every example below uses this helper and imports.

```swift
import AVFoundation
import CoreImage
import CoreML
import Foundation
import LibreYOLO26
import Metal

func bundled(_ name: String) throws -> URL {
    guard let url = Bundle.main.url(forResource: name, withExtension: "mlmodelc") else {
        throw CocoaError(.fileNoSuchFile, userInfo: [NSFilePathErrorKey: name])
    }
    return url
}

func loadDetector() throws -> YOLO26Detection {
    try YOLO26Detection(url: bundled("LibreYOLO26n"), units: .all)
}

func process(_ frame: CVPixelBuffer, with model: YOLO26Detection) throws -> [Detection] {
    try model.predict(frame)
}

func processAsync(_ frame: CVPixelBuffer, with model: YOLO26Detection) async throws -> [Detection] {
    try await model.predict(frame)
}
```

Both styles accept `CGImage`, `CIImage`, `CVPixelBuffer`, readable `MTLTexture`, `UIImage` on iOS and `NSImage` on macOS. All models expose read-only `info.task`, `info.size`, `info.inputSize` and `info.labels`. The loader checks embedded metadata and tensor shapes. Renaming a primary model does not change its identity.

## Six tasks

The examples show loading and a single prediction. For repeated calls, keep the loaded model outside the loop. Coordinates use source pixels from the top left. The library handles model resizing, padding, classification cropping, suppression and coordinate conversion.

### Object detection

```swift
func detect(_ image: CGImage) throws {
    let model = try loadDetector()
    for object in try model.predict(image, threshold: 0.4) {
        print(object.label, object.confidence, object.boundingBox.rect)
    }
}
```

### Objects365

```swift
func detect365(_ image: CGImage) async throws {
    let model = try YOLO26Detection(url: bundled("LibreYOLO26m-obj365"))
    print(model.info.labels.count) // 365
    for object in try await model.predict(image, limit: 20) {
        print(object.classID, object.label, object.boundingBox.center)
    }
}
```

### Instance segmentation

```swift
func segment(_ image: CGImage) throws {
    let model = try YOLO26Segmentation(url: bundled("LibreYOLO26m-seg"))
    for object in try model.predict(image) {
        let mask = object.mask
        guard !mask.rect.isEmpty else { continue }
        let grayscale = try mask.makeCGImage()
        print(object.label, object.qualityScore, mask.rect, grayscale.width)
    }
}
```

The floating-point box may extend beyond the image. Draw a mask at `mask.rect`, its clipped integer crop. `mask.pixels` contains row-major binary values 0 and 1. Image conversion expands these to 0 and 255 on demand.

### Pose

```swift
func estimatePose(_ image: CGImage) async throws {
    let model = try YOLO26Pose(url: bundled("LibreYOLO26m-poseSplit"))
    for person in try await model.predict(image) {
        print(person.boundingBox.rect, person[.leftWrist].position)
        for (from, to) in BodyJoint.connections {
            let a = person[from], b = person[to]
            if a.visibility > 0.5 && b.visibility > 0.5 {
                print(a.position, b.position)
            }
        }
    }
}
```

Left and right are anatomical. The loader looks beside the primary model for the matching `-keypoints.mlmodelc`. Pass `decoderURL:` explicitly if you use a different name or directory.

### Oriented bounding boxes

```swift
func detectRotated(_ image: CGImage) throws {
    let model = try YOLO26OrientedDetection(url: bundled("LibreYOLO26n-obb"))
    for object in try model.predict(image) {
        let box = object.boundingBox
        print(object.label, box.center, box.angleDegrees, box.corners)
    }
}
```

Angles are clockwise from the positive x-axis. Corners start at the local top left before rotation and proceed clockwise.

### Classification

```swift
func classify(_ image: CGImage) async throws {
    let model = try YOLO26Classification(url: bundled("LibreYOLO26xl-cls"))
    let results = try await model.predict(image, topK: nil)
    for result in results {
        print(result.label, result.confidence)
    }
}
```

Omit `topK` for five, use any positive count for up to that many, or pass `nil` for every class. Confidence is computed across the entire vocabulary. The other four interfaces use `threshold` (strictly greater than 0.25 by default) and `limit` (300 by default, `nil` to remove the cap). For split pose this also limits the shortlist before suppression. Larger shortlists can increase memory and processing time.

## Cameras, video files and Metal

```swift
final class CameraProcessor: NSObject, AVCaptureVideoDataOutputSampleBufferDelegate {
    let detector: YOLO26Detection

    init(detector: YOLO26Detection) {
        self.detector = detector
    }

    func captureOutput(_ output: AVCaptureOutput, didOutput sample: CMSampleBuffer,
                       from connection: AVCaptureConnection) {
        guard let frame = CMSampleBufferGetImageBuffer(sample) else { return }
        do { print(try detector.predict(frame).count) }
        catch { print(error.localizedDescription) }
    }
}

func processMovie(_ output: AVAssetReaderTrackOutput, model: YOLO26Detection) throws {
    while let sample = output.copyNextSampleBuffer() {
        guard let frame = CMSampleBufferGetImageBuffer(sample) else { continue }
        print(try model.predict(frame).count)
    }
}

func processTexture(_ texture: MTLTexture, model: YOLO26Detection) async throws -> [Detection] {
    try await model.predict(texture)
}
```

Use a serial capture queue and discard late frames. Supply a started asset reader with decoded, upright frames. For rotated movies, apply the track transform first. Preview mirroring and aspect-fit or fill transforms belong in the app. Provide Metal textures with a top-left origin. Complete GPU writes first and keep texture contents and any `CVMetalTexture` wrapper alive until prediction returns. Shared storage can avoid an extra copy, although Core Image still preprocesses the input.

**Concurrency** — Async predictions can overlap. A synchronous call needs exclusive use of its instance. Never run it alongside another sync or async call on the same instance. Avoid blocking the main thread. Keep the supplied image data valid and unchanged until the call completes.

**Swift 6** — A synchronous prediction on the serial capture queue keeps the pixel buffer on that queue. If an actor retains a `CVPixelBuffer`, the compiler may reject sending that buffer directly to an async method. You can create a Core Image view before the call when you control the storage.

```swift
@MainActor
final class FrameProcessor {
    var frame: CVPixelBuffer?

    func process(with detector: YOLO26Detection) async throws -> [Detection] {
        guard let frame else { return [] }
        let image = CIImage(cvPixelBuffer: frame)
        return try await detector.predict(image)
    }
}
```

The view shares the underlying storage. Keep it alive and do not write to or recycle it during prediction. If the producer needs to reuse the memory immediately, copy the frame first.

**Errors** — Catch `YOLO26Error.incompatibleModel(expected:actual:)` for a task mismatch. Missing companions and mismatched decoders have separate errors. Core ML errors and cancellation can propagate. A valid image with no detections returns an empty array.

## Optional downloads managed by your app

If your app needs on-demand models, add [swift-huggingface](https://github.com/huggingface/swift-huggingface) to the app alone. For example, with a repository containing one converted detector, download a pinned revision into a dedicated app-owned folder. Keep the compiled directory alive for the model's lifetime and move it to persistent storage if you want to reuse it on later launches.

```swift
import HuggingFace

func downloadedDetector(repo: Repo.ID, revision: String, directory: URL,
                        name: String) async throws -> YOLO26Detection {
    let client = HubClient(cache: .default)
    _ = try await client.downloadSnapshot(
        of: repo, kind: .model, to: directory, revision: revision,
        matching: ["\(name).mlpackage/*"], progressHandler: { _ in }
    )
    let package = directory.appendingPathComponent(name + ".mlpackage")
    let compiled = try await MLModel.compileModel(at: package)
    return try YOLO26Detection(url: compiled)
}
```

For pose, download and compile both directories, then supply both URLs. The library has no networking dependency.

## Choosing a model

Start with nano for latency, then compare larger sizes on representative images. Use `.all` for automatic scheduling or select `.cpuAndNeuralEngine`, `.cpuAndGPU` or `.cpuOnly` at initialization. The [examples and benchmarks](https://github.com/kylehowells/LibreYOLO26-Swift-Examples/) include a demo, the full results and reproducible measurement tools.

### Swift vs. Python

On an **Apple M4 with 16 GB of memory**, Swift with Core ML FP16 had lower median latency than PyTorch FP32 on MPS for all 30 models. The median speedup across models was **4.03×**. The comparison includes preprocessing, inference and postprocessing. Each panel has its own vertical scale. Lower times are faster.

![Swift and Python median latency across six tasks and five model sizes. Speedups range from 2.7× to 6.4× on Apple M4.](Assets/performance.webp)

These examples use automatic Core ML scheduling and a release build. Image times are medians of 30 warm calls on decoded inputs. Video p95 measures the 95th percentile over 100 pre-rendered 1080p buffers, excluding capture and display. Scores are AP50–95 on labeled subsets, except classification, which uses top-1 accuracy in percent.

| Task | Size | Image (ms) | Video p95 (ms) | Score |
|---|---|---:|---:|---:|
| Detection | S | 6.30 | 8.25 | 59.91 |
| Objects365 | M | 8.92 | 10.06 | 35.88 |
| Segmentation | M | 9.57 | 12.44 | 51.17 |
| Pose | M | 9.41 | 10.38 | 68.84 |
| Oriented boxes | N | 9.32 | 10.41 | 33.33 |
| Classification | XL | 2.47 | 2.76 | 81.30 |

[See all 30 measurements and the protocol](https://github.com/kylehowells/LibreYOLO26-Swift-Examples/blob/0.1.0/Benchmarks/Results/Comparison.md). The results reflect the full pipelines, including differences in numerical precision and hardware scheduling. Measure on your own device before choosing a frame budget. Physical iPhone performance has not been measured.

## License and attribution

Copyright © 2026 Kyle Howells. Choose either [Apache 2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT) for the original code in this repository. See [LICENSE](LICENSE) for scope.

The six-panel preview uses the [upstream maintainer’s photo](https://github.com/LibreYOLO/libreyolo26/blob/47873d71d1b95d3c06532a5bb1ac725984bb1e7c/assets/source/img/gug_base.jpg) and [five CC0 or public-domain notebook photos](https://github.com/LibreYOLO/libreyolo26/blob/47873d71d1b95d3c06532a5bb1ac725984bb1e7c/notebooks/images/SOURCES.md). We cropped the photos and added Swift predictions and labels.

This Swift implementation runs [LibreYOLO26](https://github.com/LibreYOLO/libreyolo26) by Xuban Ceccon. The upstream Python code and weights retain their Apache 2.0 license. See [NOTICE](NOTICE) for acknowledgements and keep the license and notices supplied with your chosen weights when distributing them.
