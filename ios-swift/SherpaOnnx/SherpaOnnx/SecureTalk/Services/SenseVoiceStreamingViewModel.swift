//
//  SenseVoiceStreamingViewModel.swift
//  SherpaOnnx (SecureTalk port — ios-swift target)
//
//  SwiftUI ObservableObject that ports the "simulate-streaming" pipeline
//  from ViewController.swift to a value publisher consumable by SwiftUI.
//
//  Pipeline (mirrors cxx-api-examples/
//  sense-voice-simulate-streaming-microphone-cxx-api.cc):
//    - mic tap → AVAudioConverter → 16 kHz mono Float32
//    - cumulative buffer fed to Silero VAD in 512-sample windows
//    - while no speech: keep only ~10 windows of pre-roll
//    - while speech: every ~200 ms re-decode whole buffer (partial)
//    - on each finalized VAD segment: decode it (final), append, reset
//
//  All VAD/recognizer mutations run on a dedicated serial queue
//  (`asrQueue`); the audio tap thread only enqueues work.
//

import AVFoundation
import Combine
import Darwin
import Foundation

/// Reference-typed one-shot flag used by the AVAudioConverter input callback.
/// `AVAudioConverterInputBlock` is `@Sendable`, so it can't capture a mutable
/// local `var`. Capturing a class instance (and mutating through it) is the
/// idiomatic Swift 6-safe alternative. The closure is invoked synchronously
/// by `converter.convert(...)` from the audio tap thread, so there is no
/// real concurrent access — `@unchecked Sendable` accepts that responsibility.
private final class OneShotInputFlag: @unchecked Sendable {
    var hasMore: Bool = true
}

// Note: this class is intentionally NOT `@MainActor`-isolated. It mutates
// internal buffers (`audioBuffer`, `vadOffset`, …) and calls the recognizer
// from `asrQueue`, which is a non-main serial queue. UI-bound `@Published`
// properties are still written on the main thread via explicit
// `DispatchQueue.main.async` hops in `processSimulateStreaming` and
// `drainVadSegments`. SwiftUI observes them on the main thread as usual.
final class SenseVoiceStreamingViewModel: ObservableObject {

    // MARK: - Public state (driven on the main actor)

    enum Status { case stop, recording }

    @Published private(set) var status: Status = .stop
    @Published private(set) var sentences: [String] = []
    @Published private(set) var lastSentence: String = ""
    @Published private(set) var errorMessage: String?
    /// `true` once the recognizer + VAD + audio engine are loaded and ready
    /// to record. UI should disable the start button until this flips true.
    @Published private(set) var isReady: Bool = false

    /// Concatenated transcript suitable for direct display.
    /// - Removes per-line numeric prefixes (no "0:", "1:", …).
    /// - Applies the system Simplified→Traditional Chinese ICU transform
    ///   (`Hans-Hant`) so Chinese output appears in 繁體.
    /// - Non-Chinese characters pass through unchanged.
    var subtitles: String {
        if sentences.isEmpty && lastSentence.isEmpty { return "" }
        let maxSentence = 50
        let start = max(sentences.count - maxSentence, 0)
        let recent = sentences[start...].map { Self.toTraditionalChinese($0) }
        let head = recent.joined(separator: "\n")
        let lastTC = Self.toTraditionalChinese(lastSentence)
        if lastTC.isEmpty { return head }
        return head.isEmpty ? lastTC : head + "\n" + lastTC
    }

    /// Converts Simplified Chinese in `s` to Traditional Chinese using the
    /// system ICU transform. `static` so it's safely callable from any thread.
    fileprivate static func toTraditionalChinese(_ s: String) -> String {
        guard !s.isEmpty else { return s }
        return s.applyingTransform(StringTransform("Hans-Hant"), reverse: false) ?? s
    }

    // MARK: - Recognizer state

    private var audioEngine: AVAudioEngine?
    private var recognizer: SherpaOnnxOfflineRecognizer!
    private var vad: SherpaOnnxVoiceActivityDetectorWrapper!

    // Simulate-streaming buffers (touched only on `asrQueue`).
    private var audioBuffer: [Float] = []
    private var vadOffset: Int = 0
    private var speechStarted: Bool = false
    private var lastDecodeTime: CFAbsoluteTime = 0
    /// Wall-clock seconds the most recent partial decode took. Used as
    /// adaptive back-pressure: the next partial waits at least this long.
    private var lastPartialDecodeCost: CFAbsoluteTime = 0
    private var lastPartialText: String = ""
    private var nonMK21RealtimeInputSamples: Int64 = 0
    private var realtimeLimitStopPending: Bool = false

    /// [FloatPiP] Set true while we want the ASR pipeline to ignore incoming
    /// samples. The audio tap can keep delivering buffers for a fraction of
    /// a second after `engine.stop()` (chunks already enqueued on
    /// `asrQueue`), and without this gate they retrigger the VAD and lead
    /// to `decode` being called on a stale/zero-length tail buffer — which
    /// SenseVoice/CoreML rejects with a runtime error.
    private var pipelineStopped: Bool = true

    // [FloatPiP] Audio-level logging state. Touched only on the audio tap
    // thread (the AVAudioEngine input bus is single-producer), so a plain
    // var is sufficient — no lock required.
    private var lastMicLogTime: CFAbsoluteTime = 0
    private var micChunksSinceLog: Int = 0
    private var micPeakSinceLog: Float = 0
    private var micRmsSumSqSinceLog: Double = 0
    private var micSamplesSinceLog: Int = 0

    private let vadWindowSize: Int = 512
    /// Higher → fewer partial UI updates; lowers CPU + UI churn.
    private let partialDecodeInterval: CFAbsoluteTime = 0.4
    private let preRollWindows: Int = 10
    private let asrSampleRate: Int = 16000
    /// Hard fallback for very long utterances (with tail-decode this rarely fires).
    private let partialDecodeMaxSeconds: Double = 30.0
    /// Length (s) of the trailing window decoded for each partial.
    /// Bounds partial-decode latency to a constant cost regardless of
    /// utterance length. Final transcript still comes from the full
    /// VAD-finalized segment in `drainVadSegments()`.
    private let partialTailSeconds: Double = 3.0

    private let asrQueue = DispatchQueue(
        label: "com.k2fsa.sherpa-onnx.asr-simulate-streaming.swiftui",
        qos: .userInteractive
    )

    /// When `true`, the model skips its own AVAudioEngine setup. Callers
    /// must instead pump samples into `feedExternalSamples(_:)` themselves
    /// (used by the system-audio capture path, where the producer is the
    /// Broadcast Upload Extension via the App-Group ring buffer).
    private let bypassMic: Bool

    // MARK: - Init

    init(bypassMic: Bool = false) {
        self.bypassMic = bypassMic
        verifyRecognizerNativeExecution()
        // Loading the SenseVoice ONNX graph and configuring the audio
        // session both block for a noticeable beat (model decode +
        // `AVAudioSession.setActive(true)`). Offload them to `asrQueue` so
        // we don't freeze the UI nor trip the iOS "should not be called
        // on the main thread" warning. `isReady` flips on main once the
        // background load finishes.
        asrQueue.async { [weak self] in
            guard let self = self else { return }
            self.initRecognizer()
            if !self.bypassMic {
                self.initRecorder()
            } else {
                print("[FloatPiP] SenseVoice ASR: external-source mode (mic disabled)")
            }
            DispatchQueue.main.async {
                self.isReady = true
            }
        }
    }

    private func initRecognizer() {
        // SenseVoice Small (offline) + Silero VAD — same config used by
        // the offline file pipeline, so behavior is consistent.
        recognizer = createSenseVoiceRecognizer()
        vad = createSileroVad(bufferSizeInSeconds: 30)
    }

    /// Must run off the main thread — `setActive(true)` is documented as
    /// potentially-blocking and iOS logs a warning if invoked on main.
    private func initRecorder() {
        let session = AVAudioSession.sharedInstance()
        do {
            // [FloatPiP] Audio session must coexist with whatever YouTube /
            // Safari plays in the foreground. Without `.mixWithOthers` the
            // OS interrupts our session as soon as another app starts
            // playback, which is exactly what we observed (mic chunks
            // stopped immediately after PiP started and YouTube began
            // playing). `.allowBluetoothA2DP` + `.allowBluetoothHFP` keep
            // wireless headset routes available; `.defaultToSpeaker` keeps
            // earpiece-vs-speaker behaviour predictable.
            //
            // `.voiceChat` mode applies system AEC/AGC — that is what we
            // want when the *same* device is playing audio and recording
            // it (the speaker→mic loopback would otherwise dominate). If
            // VAD performance regresses on quiet speech we can switch to
            // `.measurement` (raw, no processing).
            var options: AVAudioSession.CategoryOptions = [
                .defaultToSpeaker, .mixWithOthers,
            ]
            if #available(iOS 14.5, *) {
                options.insert(.allowBluetoothA2DP)
            }
            options.insert(.allowBluetooth) // HFP — covers older + newer routes.
            try session.setCategory(.playAndRecord,
                                    mode: .voiceChat,
                                    options: options)
            try session.setActive(true, options: .notifyOthersOnDeactivation)
            print("[FloatPiP] AVAudioSession ready: category=\(session.category.rawValue) "
                + "mode=\(session.mode.rawValue) sampleRate=\(session.sampleRate) "
                + "ioBuffer=\(session.ioBufferDuration)s "
                + "inputGain=\(session.inputGain) "
                + "route=\(routeDescription(session.currentRoute))")
        } catch {
            let msg = "AVAudioSession failed: \(error.localizedDescription)"
            DispatchQueue.main.async { [weak self] in
                self?.errorMessage = msg
            }
            print("[FloatPiP] AVAudioSession setup failed: \(error)")
        }

        // [FloatPiP] Subscribe to interruption / route-change / media-reset
        // notifications so we can (a) log lifecycle transitions and (b)
        // auto-resume the engine when an interruption ends.
        installAudioSessionObservers()

        let engine = AVAudioEngine()
        let inputNode = engine.inputNode
        let bus = 0
        let inputFormat = inputNode.outputFormat(forBus: bus)
        guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
            DispatchQueue.main.async { [weak self] in
                self?.errorMessage = "Invalid mic input format. Check microphone permission."
            }
            print("Invalid input format. sampleRate=\(inputFormat.sampleRate) channels=\(inputFormat.channelCount)")
            return
        }
        guard let outputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16000, channels: 1, interleaved: false
        ),
        let converter = AVAudioConverter(from: inputFormat, to: outputFormat) else {
            DispatchQueue.main.async { [weak self] in
                self?.errorMessage = "AVAudioConverter init failed"
            }
            return
        }

        inputNode.installTap(onBus: bus, bufferSize: 1024, format: inputFormat) {
            [weak self] (buffer, _) in
            guard let self = self else { return }

            // AVAudioConverterInputBlock is `@Sendable`, so it can't capture
            // a mutable local `var`. Box the one-shot flag in a class that
            // we explicitly mark as Sendable (see `OneShotInputFlag` at file
            // scope) — the closure then captures a reference and mutates
            // through it, which is Swift 6-safe.
            let flag = OneShotInputFlag()
            let inputCallback: AVAudioConverterInputBlock = { _, outStatus in
                if flag.hasMore {
                    flag.hasMore = false
                    outStatus.pointee = .haveData
                    return buffer
                }
                outStatus.pointee = .noDataNow
                return nil
            }
            guard let convertedBuffer = AVAudioPCMBuffer(
                pcmFormat: outputFormat,
                frameCapacity: AVAudioFrameCount(outputFormat.sampleRate)
                    * buffer.frameLength
                    / AVAudioFrameCount(buffer.format.sampleRate)
            ) else { return }

            var error: NSError?
            _ = converter.convert(to: convertedBuffer, error: &error, withInputFrom: inputCallback)
            let array = convertedBuffer.array()
            guard !array.isEmpty else { return }

            // [FloatPiP] Periodic mic-level diagnostic — confirms audio is
            // flowing from the input device (i.e., that YouTube/Safari
            // playback is being picked up). Throttled to ~1 Hz.
            self.logMicLevelIfDue(samples: array)

            self.asrQueue.async {
                self.processSimulateStreaming(samples: array)
            }
        }

        self.audioEngine = engine
    }

    // MARK: - Public control

    func toggleRecorder() {
        if status == .stop { start() } else { stop() }
    }

    /// External-source mode: push samples (mono Float32 16 kHz) into the
    /// pipeline. Used by the system-audio capture path; ignored in mic
    /// mode. Safe to call from any thread.
    func feedExternalSamples(_ samples: [Float]) {
        guard bypassMic, !samples.isEmpty else { return }
        // Throttled diagnostic so we can verify samples are arriving and
        // whether the pipeline gate is letting them through.
        let now = CFAbsoluteTimeGetCurrent()
        externalSamplesAccum += samples.count
        externalSamplesCalls += 1
        if now - externalLastLog >= 2.0 {
            print("[FloatPiP] feedExternalSamples: \(externalSamplesCalls) calls, \(externalSamplesAccum) samples in \(String(format: "%.2f", now - externalLastLog))s, pipelineStopped=\(pipelineStopped) status=\(status)")
            externalLastLog = now
            externalSamplesAccum = 0
            externalSamplesCalls = 0
        }
        asrQueue.async { [weak self] in
            self?.processSimulateStreaming(samples: samples)
        }
    }

    private var externalSamplesAccum: Int = 0
    private var externalSamplesCalls: Int = 0
    private var externalLastLog: CFAbsoluteTime = 0

    func start() {
        guard status == .stop else { return }
        lastSentence = ""
        sentences = []
        errorMessage = nil

        asrQueue.async { [weak self] in
            guard let self = self else { return }
            self.resetSimulateStreamingState()
            self.resetRealtimeInputLimitState()
            self.vad?.reset()
            self.pipelineStopped = false   // open the gate before starting the engine

            // [FloatPiP] On second-and-later starts the engine has already
            // been stopped once. AVAudioEngine.stop() leaves it in a halted
            // state — we must call `prepare()` again before `start()` to
            // re-arm the input bus, otherwise the tap silently never fires.
            // Also re-activate the audio session in case YouTube/Safari
            // grabbed it while we were stopped.
            do {
                try AVAudioSession.sharedInstance().setActive(
                    true, options: .notifyOthersOnDeactivation)
            } catch {
                print("[FloatPiP] setActive(true) on start() failed: \(error)")
            }
            _ = MK21MicrophoneMonitor.shared.refresh(
                context: "sensevoice-realtime-start",
                prepareForInput: !self.bypassMic
            )
            self.audioEngine?.prepare()

            // [FloatPiP] In external-source mode (system-audio capture
            // via the broadcast extension) there is no AVAudioEngine to
            // start — the producer is another process. Just flip status.
            if self.bypassMic {
                DispatchQueue.main.async { self.status = .recording }
                print("[FloatPiP] ASR started in external-source mode (no engine)")
                return
            }

            do {
                try self.audioEngine?.start()
                let running = self.audioEngine?.isRunning ?? false
                DispatchQueue.main.async {
                    self.status = .recording
                }
                print("[FloatPiP] audio engine started (isRunning=\(running)) at \(self.asrSampleRate) Hz")
            } catch {
                let msg = "Failed to start audio engine: \(error.localizedDescription)"
                DispatchQueue.main.async {
                    self.errorMessage = msg
                }
                print("[FloatPiP] audio engine start FAILED: \(error)")
            }
        }
    }

    func stop() {
        guard status == .recording else { return }
        // Optimistically flip the UI state on main; the engine teardown
        // runs on `asrQueue` to keep `audioEngine.stop()` off main.
        DispatchQueue.main.async { [weak self] in
            self?.status = .stop
        }

        asrQueue.async { [weak self] in
            guard let self = self else { return }
            // [FloatPiP] Close the pipeline gate FIRST so any tap callbacks
            // that were enqueued before this block are dropped instead of
            // poisoning the recognizer.
            self.pipelineStopped = true
            if !self.bypassMic {
                self.audioEngine?.stop()
                // [FloatPiP] `reset()` clears any pending render state on each
                // node so a subsequent `prepare()`/`start()` brings the engine
                // up cleanly. Tap installation survives reset.
                self.audioEngine?.reset()
            }

            self.vad?.flush()
            self.drainVadSegments()

            if self.speechStarted, !self.lastPartialText.isEmpty {
                let finalText = self.lastPartialText
                // Trailing partial may still be mixed-language; split it
                // for consistent multi-line display.
                let fallback = parseSenseVoiceLanguage(tag: "", text: finalText)
                let chunks = splitTextByLanguage(finalText, fallback: fallback)
                let lines: [String] = chunks.isEmpty ? [finalText] : chunks.map { $0.text }
                DispatchQueue.main.async {
                    self.sentences.append(contentsOf: lines)
                    self.lastSentence = ""
                }
            }
            self.resetSimulateStreamingState()
            print("[FloatPiP] audio engine stopped")
        }
    }
    // MARK: - Simulate-streaming pipeline (runs on asrQueue)

    private func resetSimulateStreamingState() {
        audioBuffer.removeAll(keepingCapacity: true)
        vadOffset = 0
        speechStarted = false
        lastDecodeTime = 0
        lastPartialDecodeCost = 0
        lastPartialText = ""
    }

    private func resetRealtimeInputLimitState() {
        nonMK21RealtimeInputSamples = 0
        realtimeLimitStopPending = false
    }

    private func shouldStopForRealtimeInputLimit(acceptingSampleCount count: Int) -> Bool {
        if realtimeLimitStopPending { return true }
        guard !MK21MicrophoneMonitor.shared.isMK21Attached else { return false }

        nonMK21RealtimeInputSamples += Int64(count)
        if !ASRUsagePolicy.exceedsRealtimeLimit(sampleCount: nonMK21RealtimeInputSamples) {
            return false
        }

        realtimeLimitStopPending = true
        print("[MK21] SenseVoice realtime non-MK21 limit reached "
            + "samples=\(nonMK21RealtimeInputSamples) "
            + "limitSamples=\(ASRUsagePolicy.realtimeLimitSamples) "
            + "limitSeconds=\(ASRUsagePolicy.realtimeLimitSeconds)")
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.errorMessage = ASRUsagePolicy.realtimeLimitMessage
            self.stop()
        }
        return true
    }

    private func processSimulateStreaming(samples: [Float]) {
        guard let recognizer = recognizer, let vad = vad else { return }
        // [FloatPiP] Drop any audio that arrives after stop() has begun the
        // teardown — those samples are already past the recognizer's safe
        // boundary (vad.flush + drain ran), so feeding them in causes the
        // VAD to spuriously report a new speech segment whose decode then
        // hits an empty buffer (CoreML "zero elements" exception).
        guard !pipelineStopped else { return }
        if shouldStopForRealtimeInputLimit(acceptingSampleCount: samples.count) { return }
        audioBuffer.append(contentsOf: samples)

        while vadOffset + vadWindowSize <= audioBuffer.count {
            let chunk = Array(audioBuffer[vadOffset ..< vadOffset + vadWindowSize])
            vad.acceptWaveform(samples: chunk)
            vadOffset += vadWindowSize

            if !speechStarted && vad.isSpeechDetected() {
                speechStarted = true
                lastDecodeTime = CFAbsoluteTimeGetCurrent()
                print("[FloatPiP] VAD: speech START (buffer=\(audioBuffer.count) samples)")
            }
        }

        if !speechStarted {
            let cap = preRollWindows * vadWindowSize
            if audioBuffer.count > cap {
                let drop = audioBuffer.count - cap
                audioBuffer.removeFirst(drop)
                vadOffset = max(0, vadOffset - drop)
            }
        }

        // Periodic partial-decode (live preview):
        //   - Decode only the trailing `partialTailSeconds` of audio so the
        //     cost is constant regardless of utterance length.
        //   - Wait at least `max(partialDecodeInterval, lastPartialDecodeCost)`
        //     between partials so a slow device throttles instead of queueing.
        if speechStarted {
            let now = CFAbsoluteTimeGetCurrent()
            let bufferSeconds = Double(audioBuffer.count) / Double(asrSampleRate)
            let withinPartialBudget = bufferSeconds <= partialDecodeMaxSeconds
            let dueForNextPartial = now - lastDecodeTime >
                max(partialDecodeInterval, lastPartialDecodeCost)

            if withinPartialBudget, dueForNextPartial, !audioBuffer.isEmpty {
                let tailSamples = Int(partialTailSeconds * Double(asrSampleRate))
                let startIdx = max(0, audioBuffer.count - tailSamples)
                let tail = Array(audioBuffer[startIdx ..< audioBuffer.count])

                let t0 = CFAbsoluteTimeGetCurrent()
                let result = recognizer.decode(samples: tail)
                lastPartialDecodeCost = CFAbsoluteTimeGetCurrent() - t0

                let text = result.text
                if !text.isEmpty && text != lastPartialText {
                    lastPartialText = text
                    print(String(format: "[FloatPiP] partial (%.0fms tail=%.1fs): %@",
                                 lastPartialDecodeCost * 1000,
                                 Double(tail.count) / Double(asrSampleRate),
                                 text as CVarArg))
                    DispatchQueue.main.async {
                        self.lastSentence = text
                    }
                }
                lastDecodeTime = now
            } else if !withinPartialBudget && lastDecodeTime != .infinity {
                print(String(format: "partial: skipping (%.1fs > %.1fs); waiting for VAD",
                             bufferSeconds, partialDecodeMaxSeconds))
                lastDecodeTime = .infinity
            }
        }

        drainVadSegments()
    }

    private func drainVadSegments() {
        guard let recognizer = recognizer, let vad = vad else { return }
        while !vad.isEmpty() {
            let segment = vad.front()
            vad.pop()

            let result = recognizer.decode(samples: segment.samples)
            let text = result.text
            if !text.isEmpty {
                print("[FloatPiP] VAD: speech END → final: \(text)")
                // Split mixed-language transcripts into homogeneous chunks
                // (≥ `minLanguageChunkLength` chars per language) so that
                // e.g. a Chinese sentence followed by an English clause
                // shows up on two separate lines instead of being mashed
                // together. The shared `splitTextByLanguage` helper lives
                // in `BiDiRealtimeStubView.swift` and is used by the BiDi
                // panel router as well.
                let fallback = parseSenseVoiceLanguage(tag: result.lang, text: text)
                let chunks = splitTextByLanguage(text, fallback: fallback)
                let lines: [String] = chunks.isEmpty ? [text] : chunks.map { $0.text }
                DispatchQueue.main.async {
                    self.sentences.append(contentsOf: lines)
                    self.lastSentence = ""
                }
            }
            audioBuffer.removeAll(keepingCapacity: true)
            vadOffset = 0
            speechStarted = false
            lastPartialText = ""
            lastDecodeTime = 0
            lastPartialDecodeCost = 0
        }
    }

    // MARK: - [FloatPiP] AVAudioSession lifecycle

    private func installAudioSessionObservers() {
        let nc = NotificationCenter.default
        nc.addObserver(self,
                       selector: #selector(handleInterruption(_:)),
                       name: AVAudioSession.interruptionNotification,
                       object: AVAudioSession.sharedInstance())
        nc.addObserver(self,
                       selector: #selector(handleRouteChange(_:)),
                       name: AVAudioSession.routeChangeNotification,
                       object: AVAudioSession.sharedInstance())
        nc.addObserver(self,
                       selector: #selector(handleMediaServicesReset(_:)),
                       name: AVAudioSession.mediaServicesWereResetNotification,
                       object: AVAudioSession.sharedInstance())
    }

    @objc private func handleInterruption(_ note: Notification) {
        guard let info = note.userInfo,
              let raw = info[AVAudioSessionInterruptionTypeKey] as? UInt,
              let type = AVAudioSession.InterruptionType(rawValue: raw) else { return }

        switch type {
        case .began:
            print("[FloatPiP] AVAudioSession INTERRUPTED (began) — engine will pause")
        case .ended:
            var shouldResume = false
            if let optRaw = info[AVAudioSessionInterruptionOptionKey] as? UInt {
                shouldResume = AVAudioSession.InterruptionOptions(rawValue: optRaw)
                    .contains(.shouldResume)
            }
            print("[FloatPiP] AVAudioSession interruption ENDED (shouldResume=\(shouldResume)) — restarting engine")
            // Always try to resume — even if the system says shouldResume is
            // false, we explicitly want to keep listening for the PiP overlay.
            asrQueue.async { [weak self] in
                self?.restartEngineAfterInterruption()
            }
        @unknown default:
            print("[FloatPiP] AVAudioSession interruption: unknown type \(raw)")
        }
    }

    @objc private func handleRouteChange(_ note: Notification) {
        guard let info = note.userInfo,
              let raw = info[AVAudioSessionRouteChangeReasonKey] as? UInt,
              let reason = AVAudioSession.RouteChangeReason(rawValue: raw) else { return }
        let session = AVAudioSession.sharedInstance()
        let mk21Attached = MK21MicrophoneMonitor.shared.refresh(context: "sensevoice-route-change")
        print("[FloatPiP] AVAudioSession route change reason=\(reason.rawValue) "
            + "newRoute=\(routeDescription(session.currentRoute)) "
            + "mk21Attached=\(mk21Attached)")
    }

    @objc private func handleMediaServicesReset(_ note: Notification) {
        print("[FloatPiP] AVAudioSession mediaServicesWereReset — re-initializing recorder")
        asrQueue.async { [weak self] in
            guard let self = self else { return }
            self.audioEngine?.stop()
            self.audioEngine = nil
            self.initRecorder()
            if self.status == .recording {
                do {
                    try self.audioEngine?.start()
                    print("[FloatPiP] engine restarted after media-services reset")
                } catch {
                    print("[FloatPiP] engine restart failed: \(error)")
                }
            }
        }
    }

    /// Re-activates the audio session and restarts the engine after an
    /// interruption (e.g. another app started playback). Runs on `asrQueue`.
    private func restartEngineAfterInterruption() {
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setActive(true, options: .notifyOthersOnDeactivation)
        } catch {
            print("[FloatPiP] setActive(true) after interruption failed: \(error)")
        }
        guard status == .recording, let engine = audioEngine else { return }
        if engine.isRunning {
            print("[FloatPiP] engine already running; nothing to restart")
            return
        }
        engine.prepare()
        do {
            try engine.start()
            print("[FloatPiP] engine restarted after interruption (isRunning=\(engine.isRunning))")
        } catch {
            print("[FloatPiP] engine restart after interruption failed: \(error)")
        }
    }

    private func routeDescription(_ route: AVAudioSessionRouteDescription) -> String {
        let inputs = route.inputs.map { "\($0.portType.rawValue)(\($0.portName))" }.joined(separator: ",")
        let outputs = route.outputs.map { "\($0.portType.rawValue)(\($0.portName))" }.joined(separator: ",")
        return "in=[\(inputs)] out=[\(outputs)]"
    }

    // MARK: - [FloatPiP] mic-level diagnostic

    /// Logs accumulated peak/RMS over ~1 s windows on the audio tap thread.
    /// Helpful to verify that microphone capture is alive while testing the
    /// floating-overlay (PiP) mode against YouTube/Safari playback.
    fileprivate func logMicLevelIfDue(samples: [Float]) {        guard !samples.isEmpty else { return }
        var peak: Float = 0
        var sumSq: Double = 0
        for s in samples {
            let a = abs(s)
            if a > peak { peak = a }
            sumSq += Double(s) * Double(s)
        }
        if peak > micPeakSinceLog { micPeakSinceLog = peak }
        micRmsSumSqSinceLog += sumSq
        micSamplesSinceLog += samples.count
        micChunksSinceLog += 1

        let now = CFAbsoluteTimeGetCurrent()
        if lastMicLogTime == 0 { lastMicLogTime = now; return }
        guard now - lastMicLogTime >= 1.0 else { return }

        let rms = micSamplesSinceLog > 0
            ? sqrt(micRmsSumSqSinceLog / Double(micSamplesSinceLog))
            : 0
        // Convert to dBFS (full-scale = 1.0 for Float32 PCM).
        let peakDb = micPeakSinceLog > 0 ? 20.0 * log10(Double(micPeakSinceLog)) : -120.0
        let rmsDb = rms > 0 ? 20.0 * log10(rms) : -120.0
        print(String(format:
            "[FloatPiP] mic %.0fms n=%d peak=%.1fdBFS rms=%.1fdBFS chunks=%d",
            (now - lastMicLogTime) * 1000,
            micSamplesSinceLog,
            peakDb, rmsDb,
            micChunksSinceLog))

        lastMicLogTime = now
        micPeakSinceLog = 0
        micRmsSumSqSinceLog = 0
        micSamplesSinceLog = 0
        micChunksSinceLog = 0
    }

    // MARK: - Native execution diagnostic

    private func verifyRecognizerNativeExecution() {
        let compileArch: String = {
            #if arch(arm64)
            return "arm64"
            #elseif arch(x86_64)
            return "x86_64"
            #else
            return "unknown"
            #endif
        }()
        let translated: String = {
            var ret: Int32 = 0
            var size = MemoryLayout<Int32>.size
            let rc = sysctlbyname("sysctl.proc_translated", &ret, &size, nil, 0)
            if rc != 0 { return "n/a" }
            return ret == 1 ? "yes (Rosetta)" : "no"
        }()
        let cores = ProcessInfo.processInfo.activeProcessorCount
        print("SenseVoice ASR: arch=\(compileArch) translated=\(translated) cores=\(cores)")
    }
}
