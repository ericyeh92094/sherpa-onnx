//
//  TranscriptPiPController.swift
//  SherpaOnnx (SecureTalk port — ios-swift target)
//
//  Drives a Picture-in-Picture window whose video content is a
//  continuously-rendered "subtitle strip" showing the current transcript and
//  translation. iOS forbids true cross-app overlays, so PiP is the only
//  sanctioned way to keep our output visible while the user is in Safari /
//  YouTube / any other foreground app.
//
//  Pipeline:
//    setText(transcript:translation:)   ← view model pushes new text
//        ↓ (rendered at `frameRate` fps on `renderQueue`)
//    CGContext draws into a CVPixelBuffer (BGRA, 480×270, 16:9)
//        ↓ wrapped as CMSampleBuffer with monotonically increasing PTS
//    AVSampleBufferDisplayLayer.enqueue(_:)
//        ↓
//    AVPictureInPictureController(contentSource: .init(sampleBufferDisplayLayer:
//        playbackDelegate:))   ← live "stream" delegate
//
//  Requirements:
//    - iOS 15+ for the sample-buffer-display-layer PiP content source
//      (deployment target is 16.2, so we're well above the floor).
//    - `UIBackgroundModes = audio` in Info.plist (PiP needs it to keep the
//      app alive while the user is in another app).
//    - AVAudioSession in `.playAndRecord` (already configured by
//      `SenseVoiceStreamingViewModel`).
//
//  App Store note: Apple has historically rejected "pure text" PiP apps.
//  We mitigate by giving the frame motion (a subtle pulsing accent bar)
//  and by tying the PiP session to the user's live ASR+translation
//  stream — i.e., we *are* effectively a video translator overlay.
//

import AVFoundation
import AVKit
import Combine
import UIKit

@MainActor
final class TranscriptPiPController: NSObject, ObservableObject {

    // MARK: - Public

    /// Layer that callers should add to a host UIView for the inline
    /// preview. PiP also pulls frames from here once started.
    let displayLayer = AVSampleBufferDisplayLayer()

    @Published private(set) var isPiPActive: Bool = false
    @Published private(set) var isPiPPossible: Bool = false
    @Published private(set) var lastError: String?

    var isSupported: Bool { AVPictureInPictureController.isPictureInPictureSupported() }

    // MARK: - Private

    private var pipController: AVPictureInPictureController?
    private var pipObservers: [NSKeyValueObservation] = []

    private let renderQueue = DispatchQueue(
        label: "com.securetalk.pip.render", qos: .userInitiated
    )
    private var renderTimer: DispatchSourceTimer?
    private var frameCount: Int64 = 0
    private let frameRate: Int32 = 6           // 6 fps — text doesn't need more
    private let size = CGSize(width: 480, height: 270)

    // Text state — touched on `renderQueue` only.
    private var transcriptText: String = ""
    private var translationText: String = ""
    private var sourceLangLabel: String = ""
    private var targetLangLabel: String = ""

    // MARK: - Init

    override init() {
        super.init()
        displayLayer.videoGravity = .resizeAspect
        displayLayer.backgroundColor = UIColor.black.cgColor

        let supported = AVPictureInPictureController.isPictureInPictureSupported()
        print("[FloatPiP] PiP supported on this device: \(supported)")
        guard supported else {
              self.lastError = L10n.string("此裝置不支援 Picture in Picture。")
            return
        }
        let source = AVPictureInPictureController.ContentSource(
            sampleBufferDisplayLayer: displayLayer,
            playbackDelegate: self
        )
        let controller = AVPictureInPictureController(contentSource: source)
        controller.canStartPictureInPictureAutomaticallyFromInline = true
        controller.delegate = self
        self.pipController = controller

        // Track availability + active state via KVO.
        pipObservers.append(controller.observe(\.isPictureInPicturePossible,
                                                options: [.initial, .new]) { [weak self] c, _ in
            Task { @MainActor in self?.isPiPPossible = c.isPictureInPicturePossible }
        })
        pipObservers.append(controller.observe(\.isPictureInPictureActive,
                                                options: [.initial, .new]) { [weak self] c, _ in
            Task { @MainActor in self?.isPiPActive = c.isPictureInPictureActive }
        })
    }

    deinit {
        pipObservers.forEach { $0.invalidate() }
    }

    // MARK: - Public API

    /// Update the text shown in the PiP frame. Safe to call from any thread.
    func setText(transcript: String,
                 translation: String,
                 source: String = "",
                 target: String = "") {
        renderQueue.async { [weak self] in
            guard let self = self else { return }
            // [FloatPiP] Log only when the text actually changes — otherwise
            // the 6 fps render loop would spam.
            let changed = self.transcriptText != transcript
                || self.translationText != translation
                || self.sourceLangLabel != source
                || self.targetLangLabel != target
            if changed {
                let trimT = transcript.suffix(60)
                let trimX = translation.suffix(60)
                print("[FloatPiP] PiP setText src=\(source) tgt=\(target) "
                    + "transcript[\(transcript.count)]…\"\(trimT)\" "
                    + "translation[\(translation.count)]…\"\(trimX)\"")
            }
            self.transcriptText = transcript
            self.translationText = translation
            self.sourceLangLabel = source
            self.targetLangLabel = target
        }
    }

    /// Start the inline rendering loop. Must be called once the host view
    /// containing `displayLayer` is on screen (PiP requires a layer that's
    /// in a window hierarchy at startup).
    func startRendering() {
        renderQueue.async { [weak self] in
            guard let self = self, self.renderTimer == nil else { return }
            let interval = 1.0 / Double(self.frameRate)
            let t = DispatchSource.makeTimerSource(queue: self.renderQueue)
            t.schedule(deadline: .now(), repeating: interval)
            t.setEventHandler { [weak self] in self?.renderFrame() }
            t.resume()
            self.renderTimer = t
        }
    }

    func stopRendering() {
        renderQueue.async { [weak self] in
            self?.renderTimer?.cancel()
            self?.renderTimer = nil
        }
    }

    func startPiP() {
        guard let c = pipController else {
          lastError = L10n.string("Picture in Picture 不可用。")
            print("[FloatPiP] startPiP: controller is nil (unsupported device?)")
            return
        }
        guard c.isPictureInPicturePossible else {
          lastError = L10n.string("Picture in Picture 暫時無法啟動，請稍候再試。")
            print("[FloatPiP] startPiP: not possible yet (active=\(c.isPictureInPictureActive))")
            return
        }
        print("[FloatPiP] startPiP: requesting PiP")
        c.startPictureInPicture()
    }

    func stopPiP() {
        print("[FloatPiP] stopPiP requested")
        pipController?.stopPictureInPicture()
    }

    // MARK: - Frame rendering (runs on renderQueue)

    private var lastHeartbeatTime: CFAbsoluteTime = 0
    private var lastHeartbeatFrameCount: Int64 = 0
    private var consecutiveEnqueueFailures: Int = 0

    private func renderFrame() {
        // [FloatPiP] If the layer drops into `.failed` (PiP can put it
        // there when it transitions in/out, or after a long stall) we MUST
        // flush before any new buffer can be accepted; otherwise every
        // subsequent enqueue is silently rejected and the tile stays
        // frozen on the last visible frame.
        if displayLayer.status == .failed {
            print("[FloatPiP] displayLayer status=.failed (err=\(String(describing: displayLayer.error))) — flushing")
            displayLayer.flush()
            // Reset PTS so the layer doesn't reject "old" timestamps.
            frameCount = 0
        }
        guard let buffer = makeSampleBuffer() else {
            print("[FloatPiP] renderFrame: makeSampleBuffer returned nil")
            return
        }
        guard displayLayer.isReadyForMoreMediaData else {
            // Don't increment frameCount; try again next tick.
            consecutiveEnqueueFailures += 1
            if consecutiveEnqueueFailures % 30 == 1 {
                print("[FloatPiP] displayLayer not ready for media (status=\(displayLayer.status.rawValue) consecutive=\(consecutiveEnqueueFailures))")
            }
            // After ~5 s of stall, force a flush to recover.
            if consecutiveEnqueueFailures >= Int(frameRate) * 5 {
                print("[FloatPiP] displayLayer stalled — forcing flush")
                displayLayer.flush()
                frameCount = 0
                consecutiveEnqueueFailures = 0
            }
            return
        }
        consecutiveEnqueueFailures = 0
        displayLayer.enqueue(buffer)
        frameCount &+= 1

        // [FloatPiP] Heartbeat — every ~3 s log frames-since-last-beat plus
        // displayLayer status. Lets us see whether the render loop is alive
        // when the user reports "PiP frozen".
        let now = CFAbsoluteTimeGetCurrent()
        if lastHeartbeatTime == 0 { lastHeartbeatTime = now; lastHeartbeatFrameCount = frameCount; return }
        if now - lastHeartbeatTime >= 3.0 {
            let delta = frameCount - lastHeartbeatFrameCount
            print(String(format:
                "[FloatPiP] PiP render heartbeat: %lld frames in %.1fs (status=%d)",
                delta, now - lastHeartbeatTime, displayLayer.status.rawValue))
            lastHeartbeatTime = now
            lastHeartbeatFrameCount = frameCount
        }
    }

    private func makeSampleBuffer() -> CMSampleBuffer? {
        let w = Int(size.width), h = Int(size.height)
        let attrs: [String: Any] = [
            kCVPixelBufferCGImageCompatibilityKey as String: true,
            kCVPixelBufferCGBitmapContextCompatibilityKey as String: true,
            kCVPixelBufferIOSurfacePropertiesKey as String: [:],
        ]
        var pb: CVPixelBuffer?
        guard CVPixelBufferCreate(kCFAllocatorDefault, w, h,
                                  kCVPixelFormatType_32BGRA,
                                  attrs as CFDictionary, &pb) == kCVReturnSuccess,
              let pixelBuffer = pb else { return nil }

        CVPixelBufferLockBaseAddress(pixelBuffer, [])
        defer { CVPixelBufferUnlockBaseAddress(pixelBuffer, []) }

        guard let ctx = CGContext(
            data: CVPixelBufferGetBaseAddress(pixelBuffer),
            width: w, height: h,
            bitsPerComponent: 8,
            bytesPerRow: CVPixelBufferGetBytesPerRow(pixelBuffer),
            space: CGColorSpaceCreateDeviceRGB(),
            bitmapInfo: CGImageAlphaInfo.premultipliedFirst.rawValue
                | CGBitmapInfo.byteOrder32Little.rawValue
        ) else { return nil }

        drawFrame(into: ctx, size: CGSize(width: w, height: h))

        // Wrap as CMSampleBuffer.
        var fmt: CMVideoFormatDescription?
        CMVideoFormatDescriptionCreateForImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: pixelBuffer,
            formatDescriptionOut: &fmt)
        guard let formatDesc = fmt else { return nil }

        let pts = CMTime(value: frameCount, timescale: frameRate)
        var timing = CMSampleTimingInfo(
            duration: CMTime(value: 1, timescale: frameRate),
            presentationTimeStamp: pts,
            decodeTimeStamp: .invalid)

        var sampleBuffer: CMSampleBuffer?
        CMSampleBufferCreateReadyWithImageBuffer(
            allocator: kCFAllocatorDefault,
            imageBuffer: pixelBuffer,
            formatDescription: formatDesc,
            sampleTiming: &timing,
            sampleBufferOut: &sampleBuffer)

        if let sb = sampleBuffer,
           let attachments = CMSampleBufferGetSampleAttachmentsArray(sb, createIfNecessary: true),
           CFArrayGetCount(attachments) > 0 {
            let dict = unsafeBitCast(CFArrayGetValueAtIndex(attachments, 0),
                                     to: CFMutableDictionary.self)
            CFDictionarySetValue(
                dict,
                Unmanaged.passUnretained(kCMSampleAttachmentKey_DisplayImmediately).toOpaque(),
                Unmanaged.passUnretained(kCFBooleanTrue).toOpaque())
        }
        return sampleBuffer
    }

    private func drawFrame(into ctx: CGContext, size: CGSize) {
        // Background — solid dark; PiP composites against an opaque host so
        // we do not get true transparency, but high contrast keeps text
        // readable above whatever app the user has placed underneath.
        ctx.setFillColor(UIColor(red: 0.05, green: 0.07, blue: 0.10, alpha: 1.0).cgColor)
        ctx.fill(CGRect(origin: .zero, size: size))

        // Pulse bar at the *bottom* of the image. CG origin is bottom-left,
        // so y = 0 is the bottom row of pixels.
        let pulse = CGFloat(frameCount % Int64(frameRate * 2)) / CGFloat(frameRate * 2)
        let barHeight: CGFloat = 3
        ctx.setFillColor(UIColor(red: 0.30, green: 0.78, blue: 1.0, alpha: 0.9).cgColor)
        ctx.fill(CGRect(x: 0, y: 0, width: size.width * pulse, height: barHeight))

        // ---- Text rendering via Core Text (no UIKit, thread-safe) ----
        // We pretend to use UIKit-style coordinates (origin top-left) for
        // layout convenience, then `ctRect` flips Y back to CG when we
        // hand the path to Core Text.
        let pad: CGFloat = 14
        let body = CGRect(x: pad, y: pad,
                          width: size.width - pad * 2,
                          height: size.height - pad * 2 - barHeight)

        var contentTop = body.minY
        if !sourceLangLabel.isEmpty || !targetLangLabel.isEmpty {
            let header = "\(sourceLangLabel.isEmpty ? "?" : sourceLangLabel)  →  \(targetLangLabel.isEmpty ? "?" : targetLangLabel)"
            let headerAttrs: [NSAttributedString.Key: Any] = [
                .font: UIFont.systemFont(ofSize: 11, weight: .medium),
                .foregroundColor: UIColor(white: 1.0, alpha: 0.55),
            ]
            let headerHeight: CGFloat = 14
            drawCoreText(header,
                         attrs: headerAttrs,
                         uiRect: CGRect(x: body.minX, y: contentTop,
                                        width: body.width, height: headerHeight),
                         imageHeight: size.height,
                         ctx: ctx)
            contentTop += headerHeight + 4
        }

        let upper = CGRect(x: body.minX, y: contentTop,
                           width: body.width,
                           height: (body.maxY - contentTop) * 0.5 - 4)
        let lower = CGRect(x: body.minX, y: upper.maxY + 8,
                           width: body.width,
                           height: body.maxY - upper.maxY - 8)

        let transcriptAttrs: [NSAttributedString.Key: Any] = [
            .font: UIFont.systemFont(ofSize: 18, weight: .semibold),
            .foregroundColor: UIColor.white,
        ]
        let translationAttrs: [NSAttributedString.Key: Any] = [
            .font: UIFont.systemFont(ofSize: 16, weight: .regular),
            .foregroundColor: UIColor(red: 0.70, green: 0.95, blue: 1.0, alpha: 1.0),
        ]

            drawTrailing(transcriptText.isEmpty ? L10n.string("（聆聽中…）") : transcriptText,
                     attrs: transcriptAttrs,
                     uiRect: upper,
                     imageHeight: size.height,
                     ctx: ctx)
            drawTrailing(translationText.isEmpty ? L10n.string("（翻譯中…）") : translationText,
                     attrs: translationAttrs,
                     uiRect: lower,
                     imageHeight: size.height,
                     ctx: ctx)
    }

    /// Draws `text` so that the *trailing* portion which fits in `uiRect`
    /// (UIKit coords: y grows downward, origin at top-left) is rendered.
    /// Uses Core Text so it is safe on background threads.
    private func drawTrailing(_ text: String,
                              attrs: [NSAttributedString.Key: Any],
                              uiRect: CGRect,
                              imageHeight: CGFloat,
                              ctx: CGContext) {
        guard uiRect.width > 0, uiRect.height > 0, !text.isEmpty else { return }
        let chars = Array(text)
        var lo = 0, hi = chars.count, best = 0
        while lo <= hi {
            let mid = (lo + hi) / 2
            let candidate = String(chars.suffix(mid))
            if measure(candidate, attrs: attrs, width: uiRect.width).height <= uiRect.height {
                best = mid; lo = mid + 1
            } else {
                hi = mid - 1
            }
        }
        let visible = String(chars.suffix(best))
        guard !visible.isEmpty else {
            // Even one character doesn't fit — render whatever we can.
            drawCoreText(String(chars.suffix(1)),
                         attrs: attrs, uiRect: uiRect,
                         imageHeight: imageHeight, ctx: ctx)
            return
        }
        drawCoreText(visible, attrs: attrs, uiRect: uiRect,
                     imageHeight: imageHeight, ctx: ctx)
    }

    private func measure(_ text: String,
                         attrs: [NSAttributedString.Key: Any],
                         width: CGFloat) -> CGSize {
        let attr = NSAttributedString(string: text, attributes: attrs)
        let fs = CTFramesetterCreateWithAttributedString(attr)
        let sz = CTFramesetterSuggestFrameSizeWithConstraints(
            fs, CFRange(location: 0, length: attr.length), nil,
            CGSize(width: width, height: .greatestFiniteMagnitude), nil)
        return sz
    }

    /// Renders `text` into `uiRect` (UIKit coords) using Core Text.
    private func drawCoreText(_ text: String,
                              attrs: [NSAttributedString.Key: Any],
                              uiRect: CGRect,
                              imageHeight: CGFloat,
                              ctx: CGContext) {
        // Convert UIKit -> CG (flip Y, origin bottom-left).
        let cgRect = CGRect(x: uiRect.minX,
                            y: imageHeight - uiRect.maxY,
                            width: uiRect.width,
                            height: uiRect.height)
        let attr = NSAttributedString(string: text, attributes: attrs)
        let framesetter = CTFramesetterCreateWithAttributedString(attr)
        let path = CGPath(rect: cgRect, transform: nil)
        let frame = CTFramesetterCreateFrame(
            framesetter,
            CFRange(location: 0, length: attr.length),
            path, nil)
        ctx.saveGState()
        ctx.textMatrix = .identity
        CTFrameDraw(frame, ctx)
        ctx.restoreGState()
    }
}

// MARK: - AVPictureInPictureSampleBufferPlaybackDelegate

extension TranscriptPiPController: AVPictureInPictureSampleBufferPlaybackDelegate {

    func pictureInPictureController(_ controller: AVPictureInPictureController,
                                    setPlaying playing: Bool) {
        // We're a live stream — no pause semantics. Ignore.
    }

    func pictureInPictureControllerTimeRangeForPlayback(
        _ controller: AVPictureInPictureController) -> CMTimeRange {
        // Infinite live range — tells PiP HUD to hide scrubber.
        return CMTimeRange(start: .negativeInfinity, duration: .positiveInfinity)
    }

    func pictureInPictureControllerIsPlaybackPaused(
        _ controller: AVPictureInPictureController) -> Bool {
        return false
    }

    func pictureInPictureController(_ controller: AVPictureInPictureController,
                                    didTransitionToRenderSize newRenderSize: CMVideoDimensions) {
        // No-op: our raster size is fixed; PiP scales the layer for us.
    }

    func pictureInPictureController(_ controller: AVPictureInPictureController,
                                    skipByInterval skipInterval: CMTime,
                                    completion completionHandler: @escaping () -> Void) {
        completionHandler()
    }
}

// MARK: - AVPictureInPictureControllerDelegate

extension TranscriptPiPController: AVPictureInPictureControllerDelegate {

    nonisolated func pictureInPictureController(
        _ pictureInPictureController: AVPictureInPictureController,
        failedToStartPictureInPictureWithError error: Error
    ) {
        print("[FloatPiP] PiP failedToStart: \(error.localizedDescription)")
        Task { @MainActor in
          self.lastError = L10n.format("PiP 啟動失敗：%@", error.localizedDescription)
        }
    }

    nonisolated func pictureInPictureControllerWillStartPictureInPicture(
        _ pictureInPictureController: AVPictureInPictureController) {
        print("[FloatPiP] PiP willStart")
    }

    nonisolated func pictureInPictureControllerDidStartPictureInPicture(
        _ pictureInPictureController: AVPictureInPictureController) {
        print("[FloatPiP] PiP didStart (active)")
    }

    nonisolated func pictureInPictureControllerWillStopPictureInPicture(
        _ pictureInPictureController: AVPictureInPictureController) {
        print("[FloatPiP] PiP willStop")
    }

    nonisolated func pictureInPictureControllerDidStopPictureInPicture(
        _ pictureInPictureController: AVPictureInPictureController) {
        print("[FloatPiP] PiP didStop")
    }
}
