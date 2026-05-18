//
//  ViewController.swift
//  SherpaOnnx
//
//  Created by fangjun on 2023/1/28.
//

import AVFoundation
import Darwin   // for sysctlbyname / sysctl(.proc_translated)
import UIKit

extension AudioBuffer {
    func array() -> [Float] {
        return Array(UnsafeBufferPointer(self))
    }
}

extension AVAudioPCMBuffer {
    func array() -> [Float] {
        return self.audioBufferList.pointee.mBuffers.array()
    }
}

class ViewController: UIViewController {
    @IBOutlet weak var resultLabel: UILabel!
    @IBOutlet weak var recordBtn: UIButton!

    var audioEngine: AVAudioEngine? = nil
    // Streaming recognizer (previous configuration — kept for reference):
    // var recognizer: SherpaOnnxRecognizer! = nil

    // Offline (non-streaming) recognizer + Silero VAD for SenseVoice Small.
    var recognizer: SherpaOnnxOfflineRecognizer! = nil
    var vad: SherpaOnnxVoiceActivityDetectorWrapper! = nil

    // -------------------------------------------------------------------------
    // "Simulate streaming" state — ported from
    // cxx-api-examples/sense-voice-simulate-streaming-microphone-cxx-api.cc
    //
    // Cumulative 16 kHz mono float buffer of resampled audio.
    var audioBuffer: [Float] = []
    /// Number of samples already consumed by the VAD's sliding window.
    var vadOffset: Int = 0
    /// Whether the VAD has detected an in-progress speech segment.
    var speechStarted: Bool = false
    /// Timestamp of the last partial-decode emission (for ~5 Hz UI updates).
    var lastDecodeTime: CFAbsoluteTime = 0
    /// Wall-clock seconds the most recent partial decode took. Used as
    /// back-pressure: the next partial waits for at least this long, so a
    /// slow device throttles partials instead of queueing stale work.
    var lastPartialDecodeCost: CFAbsoluteTime = 0
    /// Last partial transcription string emitted by `processSimulateStreaming`.
    /// Lives on `asrQueue`; mirrors what UI thread holds in `lastSentence`,
    /// but reading UI state from a background thread would be racy.
    private var lastPartialText: String = ""

    /// VAD window size in samples (Silero VAD @ 16 kHz). Do not change.
    let vadWindowSize: Int = 512
    /// Minimum interval between partial decodes once speech has started.
    /// Higher values = lower CPU / UI churn at the cost of less responsive
    /// transitional text. Final text always comes from the VAD-finalized
    /// segment, so this only affects the live preview.
    let partialDecodeInterval: CFAbsoluteTime = 0.4
    /// Pre-roll cap (windows) kept in `audioBuffer` while waiting for speech.
    let preRollWindows: Int = 10
    /// Sample rate of `audioBuffer` (Silero + recognizer both expect 16 kHz).
    let asrSampleRate: Int = 16000
    /// Skip the live partial-decode pass when the in-progress utterance is
    /// already this long; fall back to waiting for the VAD to finalize the
    /// segment. With tail-only partials this rarely fires, but we keep it as
    /// a safety net for very long utterances.
    let partialDecodeMaxSeconds: Double = 30.0
    /// Length (in seconds) of the trailing audio window decoded for each
    /// partial transcription. Decoding only the tail bounds partial-decode
    /// latency to a constant, instead of growing with the utterance.
    /// 3 s gives a useful preview without dragging down the UI.
    let partialTailSeconds: Double = 3.0

    /// Dedicated serial queue used to run VAD + recognizer work off the
    /// real-time audio tap thread. All mutations of `audioBuffer`,
    /// `vadOffset`, `speechStarted`, `lastDecodeTime`, and all calls into
    /// `vad` / `recognizer` MUST happen on this queue.
    ///
    /// QoS is `.userInteractive` so the scheduler prefers performance cores
    /// for ASR work — important on iPhones with asymmetric P/E cores, where
    /// landing on efficiency cores can multiply decode latency.
    private let asrQueue = DispatchQueue(
        label: "com.k2fsa.sherpa-onnx.asr-simulate-streaming",
        qos: .userInteractive
    )
    // -------------------------------------------------------------------------

    /// It saves the decoded results so far
    var sentences: [String] = [] {
        didSet {
            updateLabel()
        }
    }
    var lastSentence: String = ""
    let maxSentence: Int = 20

    /// Converts Simplified Chinese characters in `s` to Traditional Chinese
    /// using the system ICU transform `"Hans-Hant"`. Non-Chinese characters
    /// pass through unchanged. Returns the original string if the transform
    /// is unavailable on this OS version.
    private func toTraditionalChinese(_ s: String) -> String {
        guard !s.isEmpty else { return s }
        return s.applyingTransform(StringTransform("Hans-Hant"), reverse: false) ?? s
    }

    var results: String {
        let lastSentenceTC = toTraditionalChinese(lastSentence)
        if sentences.isEmpty && lastSentenceTC.isEmpty {
            return ""
        }
        if sentences.isEmpty {
            return lastSentenceTC
        }

        let start = max(sentences.count - maxSentence, 0)
        let recent = sentences[start...].map { toTraditionalChinese($0) }

        if lastSentenceTC.isEmpty {
            return recent.joined(separator: "\n")
        } else {
            return recent.joined(separator: "\n") + "\n" + lastSentenceTC
        }
    }

    func updateLabel() {
        DispatchQueue.main.async {
            self.resultLabel.text = self.results
        }
    }

    override func viewDidLoad() {
        super.viewDidLoad()
        // Do any additional setup after loading the view.

        verifyRecognizerNativeExecution()

        resultLabel.text = "ASR with Next-gen Kaldi\n\nSee https://github.com/k2-fsa/sherpa-onnx\n\nPress the Start button to run!"
        recordBtn.setTitle("Start", for: .normal)
        initRecognizer()
        initRecorder()
    }

    @IBAction func onRecordBtnClick(_ sender: UIButton) {
        if recordBtn.currentTitle == "Start" {
            startRecorder()
            recordBtn.setTitle("Stop", for: .normal)
        } else {
            stopRecorder()
            recordBtn.setTitle("Start", for: .normal)
        }
    }

    func initRecognizer() {
        // Please select one model that is best suitable for you.
        //
        // You can also modify Model.swift to add new pre-trained models from
        // https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html

        // -----------------------------------------------------------------
        // Previous streaming (online) configuration — kept here as a comment:
        //
        // let modelConfig = getBilingualStreamZhEnZipformer20230220()
        // // let modelConfig = getZhZipformer20230615()
        // // let modelConfig = getEnZipformer20230626()
        // // let modelConfig = getBilingualStreamingZhEnParaformer()
        //
        // let featConfig = sherpaOnnxFeatureConfig(
        //     sampleRate: 16000,
        //     featureDim: 80)
        //
        // var config = sherpaOnnxOnlineRecognizerConfig(
        //     featConfig: featConfig,
        //     modelConfig: modelConfig,
        //     enableEndpoint: true,
        //     rule1MinTrailingSilence: 2.4,
        //     rule2MinTrailingSilence: 0.8,
        //     rule3MinUtteranceLength: 30,
        //     decodingMethod: "greedy_search",
        //     maxActivePaths: 4
        // )
        // recognizer = SherpaOnnxRecognizer(config: &config)
        // -----------------------------------------------------------------

        // New configuration: SenseVoice Small (offline) + Silero VAD.
        // See Model.swift for the bundle resources expected:
        //   silero_vad.onnx, tokens 2.txt, model.int8.onnx
        recognizer = createSenseVoiceRecognizer()
        vad = createSileroVad(bufferSizeInSeconds: 30)
    }

    func initRecorder() {
        print("init recorder")

        // Configure & activate an AVAudioSession that supports recording BEFORE
        // touching audioEngine.inputNode. Otherwise inputNode.outputFormat(forBus:)
        // returns a format with sampleRate=0 / channels=0, and installTap / the
        // AVAudioConverter init will throw:
        //   'required condition is false: IsFormatSampleRateAndChannelCountValid(format)'
        let session = AVAudioSession.sharedInstance()
        do {
            try session.setCategory(.playAndRecord, mode: .measurement, options: [.defaultToSpeaker, .allowBluetooth])
            try session.setActive(true, options: .notifyOthersOnDeactivation)
        } catch {
            print("Failed to configure AVAudioSession: \(error)")
        }

        audioEngine = AVAudioEngine()
        let inputNode = self.audioEngine?.inputNode
        let bus = 0
        guard let inputFormat = inputNode?.outputFormat(forBus: bus),
              inputFormat.sampleRate > 0,
              inputFormat.channelCount > 0
        else {
            print("Invalid input format (sampleRate or channelCount is 0). " +
                  "Make sure microphone permission is granted and the simulator " +
                  "has an audio input device selected (I/O > Input).")
            return
        }
        let outputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: 16000, channels: 1,
            interleaved: false)!

        let converter = AVAudioConverter(from: inputFormat, to: outputFormat)!

        inputNode!.installTap(
            onBus: bus,
            bufferSize: 1024,
            format: inputFormat
        ) {
            // inputFormat is guaranteed valid (sampleRate > 0, channels > 0) above.
            (buffer: AVAudioPCMBuffer, when: AVAudioTime) in
            var newBufferAvailable = true

            let inputCallback: AVAudioConverterInputBlock = {
                inNumPackets, outStatus in
                if newBufferAvailable {
                    outStatus.pointee = .haveData
                    newBufferAvailable = false

                    return buffer
                } else {
                    outStatus.pointee = .noDataNow
                    return nil
                }
            }

            let convertedBuffer = AVAudioPCMBuffer(
                pcmFormat: outputFormat,
                frameCapacity:
                    AVAudioFrameCount(outputFormat.sampleRate)
                * buffer.frameLength
                / AVAudioFrameCount(buffer.format.sampleRate))!

            var error: NSError?
            let _ = converter.convert(
                to: convertedBuffer,
                error: &error, withInputFrom: inputCallback)

            // TODO(fangjun): Handle status != haveData

            let array = convertedBuffer.array()
            if !array.isEmpty {
                // -------------------------------------------------------------
                // Previous streaming-recognizer flow — kept as a comment:
                //
                // self.recognizer.acceptWaveform(samples: array)
                // while (self.recognizer.isReady()){
                //     self.recognizer.decode()
                // }
                // let isEndpoint = self.recognizer.isEndpoint()
                // let text = self.recognizer.getResult().text
                //
                // if !text.isEmpty && self.lastSentence != text {
                //     self.lastSentence = text
                //     self.updateLabel()
                //     print(text)
                // }
                //
                // if isEndpoint {
                //     if !text.isEmpty {
                //         let tmp = self.lastSentence
                //         self.lastSentence = ""
                //         self.sentences.append(tmp)
                //     }
                //     self.recognizer.reset()
                // }
                // -------------------------------------------------------------

                // Simulate-streaming flow — ported from
                // cxx-api-examples/sense-voice-simulate-streaming-microphone-cxx-api.cc
                //
                // Hop off the real-time audio tap thread onto a dedicated
                // serial queue. The tap stays cheap (just copies samples and
                // enqueues a closure); all VAD / recognizer work runs serially
                // on `asrQueue`, so there is no concurrent access to
                // `audioBuffer`, `vad`, or `recognizer`.
                self.asrQueue.async {
                    self.processSimulateStreaming(samples: array)
                }
            }
        }

    }

    func startRecorder() {
        lastSentence = ""
        sentences = []

        // Reset ASR state on the serial queue so we don't race with any
        // closures that might still be in flight from a previous session.
        asrQueue.sync {
            self.resetSimulateStreamingState()
            self.vad?.reset()
        }

        do {
            try self.audioEngine?.start()
        } catch let error as NSError {
            print("Got an error starting audioEngine: \(error.domain), \(error)")
        }
        print("started")
    }

    func stopRecorder() {
        // Stop the engine first so no new audio enters `asrQueue`.
        audioEngine?.stop()

        // Wait for any in-flight `processSimulateStreaming` to finish, then
        // flush the VAD and drain remaining segments — all on the serial
        // queue.
        asrQueue.sync {
            self.vad?.flush()
            self.drainVadSegments()

            // If speech was in progress but never finalized by VAD (e.g. user
            // tapped Stop mid-utterance), promote the current partial to a
            // final.
            if self.speechStarted, !self.lastPartialText.isEmpty {
                let finalText = self.lastPartialText
                DispatchQueue.main.async {
                    self.sentences.append(finalText)
                    self.lastSentence = ""
                }
            }

            self.resetSimulateStreamingState()
        }
        print("stopped")
    }

    // MARK: - Simulate-streaming pipeline

    /// Resets all per-utterance state used by the simulate-streaming flow.
    /// MUST be called on `asrQueue`.
    private func resetSimulateStreamingState() {
        audioBuffer.removeAll(keepingCapacity: true)
        vadOffset = 0
        speechStarted = false
        lastDecodeTime = 0
        lastPartialDecodeCost = 0
        lastPartialText = ""
    }

    /// Mirrors the main loop in
    /// `cxx-api-examples/sense-voice-simulate-streaming-microphone-cxx-api.cc`:
    ///   - append the new samples to a cumulative buffer,
    ///   - feed the VAD in fixed 512-sample windows,
    ///   - cap the buffer at a small pre-roll until speech is detected,
    ///   - every ~200 ms decode the whole buffer for a partial result,
    ///   - on each finalized VAD segment decode it as the final sentence.
    private func processSimulateStreaming(samples: [Float]) {
        guard let recognizer = recognizer, let vad = vad else { return }

        audioBuffer.append(contentsOf: samples)

        // Feed full VAD windows.
        while vadOffset + vadWindowSize <= audioBuffer.count {
            let chunk = Array(audioBuffer[vadOffset ..< vadOffset + vadWindowSize])
            vad.acceptWaveform(samples: chunk)
            vadOffset += vadWindowSize

            if !speechStarted && vad.isSpeechDetected() {
                speechStarted = true
                lastDecodeTime = CFAbsoluteTimeGetCurrent()
            }
        }

        // Trim pre-roll while we have not yet detected speech.
        if !speechStarted {
            let cap = preRollWindows * vadWindowSize
            if audioBuffer.count > cap {
                let drop = audioBuffer.count - cap
                audioBuffer.removeFirst(drop)
                vadOffset = max(0, vadOffset - drop)
            }
        }

        // Periodically decode a short trailing window of the in-progress
        // utterance as a partial preview. Two important cost controls:
        //
        //   1. We decode only the last `partialTailSeconds` of audio, not the
        //      whole cumulative buffer. This keeps partial-decode latency
        //      bounded to a constant regardless of utterance length.
        //
        //   2. We measure how long the previous partial-decode took and
        //      defer the next one by at least that long (back-pressure).
        //      That way a slow device naturally throttles partials instead
        //      of queueing a backlog of stale work on `asrQueue`.
        //
        // Final, accurate text always arrives via `drainVadSegments()` once
        // the VAD pops a finalized segment, so dropping partials only ever
        // affects the live preview.
        if speechStarted {
            let now = CFAbsoluteTimeGetCurrent()
            let bufferSeconds = Double(audioBuffer.count) / Double(asrSampleRate)
            let withinPartialBudget = bufferSeconds <= partialDecodeMaxSeconds
            let dueForNextPartial = now - lastDecodeTime > max(partialDecodeInterval, lastPartialDecodeCost)

            if withinPartialBudget, dueForNextPartial, !audioBuffer.isEmpty {
                // Take only the trailing window for the partial decode.
                let tailSamples = Int(partialTailSeconds * Double(asrSampleRate))
                let startIdx = max(0, audioBuffer.count - tailSamples)
                let tail = Array(audioBuffer[startIdx ..< audioBuffer.count])

                let t0 = CFAbsoluteTimeGetCurrent()
                let result = recognizer.decode(samples: tail)
                lastPartialDecodeCost = CFAbsoluteTimeGetCurrent() - t0

                let text = result.text
                if !text.isEmpty && text != lastPartialText {
                    lastPartialText = text
                    print(String(format: "partial (%.0fms tail-decode of %.1fs): %@",
                                 lastPartialDecodeCost * 1000,
                                 Double(tail.count) / Double(asrSampleRate),
                                 text as CVarArg))
                    DispatchQueue.main.async {
                        self.lastSentence = text
                        self.updateLabel()
                    }
                }
                lastDecodeTime = now
            } else if !withinPartialBudget && lastDecodeTime != .infinity {
                print("partial: skipping (\(String(format: "%.1f", bufferSeconds))s > \(partialDecodeMaxSeconds)s); waiting for VAD")
                lastDecodeTime = .infinity
            }
        }

        // Drain any segments the VAD has finalized.
        drainVadSegments()
    }

    /// Pops every finalized segment from the VAD, decodes it as a final
    /// sentence, appends it, and resets per-utterance state.
    /// MUST be called on `asrQueue`.
    private func drainVadSegments() {
        guard let recognizer = recognizer, let vad = vad else { return }

        while !vad.isEmpty() {
            let segment = vad.front()
            vad.pop()

            let result = recognizer.decode(samples: segment.samples)
            let text = result.text
            if !text.isEmpty {
                print("final: \(text)")
                DispatchQueue.main.async {
                    self.sentences.append(text)
                    self.lastSentence = ""
                }
            }

            // Per the C++ example: after a finalized segment, reset the
            // cumulative buffer and the VAD offset so the next utterance
            // starts fresh.
            audioBuffer.removeAll(keepingCapacity: true)
            vadOffset = 0
            speechStarted = false
            lastPartialText = ""
            lastDecodeTime = 0
            lastPartialDecodeCost = 0
        }
    }

    // MARK: - Native-execution verification

    /// Logs whether the recognizer (and the rest of the app) is running as
    /// native arm64 code or under Rosetta x86_64 translation.
    ///
    /// On an Apple Silicon Mac the iOS Simulator selects the arm64 slice of
    /// `sherpa-onnx.xcframework` and `onnxruntime.xcframework`, so the
    /// recognizer runs natively at full speed. On Intel Macs the simulator
    /// has no choice but to use the x86_64 slice. We surface the answer to
    /// the Xcode console so you can confirm at a glance.
    private func verifyRecognizerNativeExecution() {
        // 1. Compile-time architecture of this binary.
        let compileArch: String = {
            #if arch(arm64)
            return "arm64"
            #elseif arch(x86_64)
            return "x86_64"
            #elseif arch(i386)
            return "i386"
            #elseif arch(arm)
            return "armv7"
            #else
            return "unknown"
            #endif
        }()

        // 2. Are we running under Rosetta translation?
        //    sysctl `sysctl.proc_translated`:
        //      0 -> native, 1 -> translated (Rosetta), error -> N/A
        let translated: String = {
            var ret: Int32 = 0
            var size = MemoryLayout<Int32>.size
            let rc = sysctlbyname("sysctl.proc_translated", &ret, &size, nil, 0)
            if rc != 0 { return "n/a" }
            return ret == 1 ? "yes (Rosetta)" : "no"
        }()

        // 3. Host CPU brand (helpful when running on Mac via Simulator).
        let cpuBrand: String = {
            var size: Int = 0
            sysctlbyname("machdep.cpu.brand_string", nil, &size, nil, 0)
            guard size > 0 else { return "unknown" }
            var bytes = [CChar](repeating: 0, count: size)
            sysctlbyname("machdep.cpu.brand_string", &bytes, &size, nil, 0)
            return String(cString: bytes)
        }()

        // 4. Where are we running?
        let environment: String = {
            #if targetEnvironment(simulator)
            return "iOS Simulator"
            #else
            return "real device"
            #endif
        }()

        // 5. Build flavor.
        let buildFlavor: String = {
            #if DEBUG
            return "Debug"
            #else
            return "Release"
            #endif
        }()

        // 6. Active core count exposed to ONNX Runtime threadpool.
        let cores = ProcessInfo.processInfo.activeProcessorCount

        let nativeOK = (compileArch == "arm64") && (translated == "no" || translated == "n/a")

        print("""
        ┌─ sherpa-onnx native execution check ──────────────────────────
        │ environment       : \(environment)
        │ build flavor      : \(buildFlavor)
        │ compile arch      : \(compileArch)
        │ proc_translated   : \(translated)
        │ active cores      : \(cores)
        │ host CPU          : \(cpuBrand)
        │ verdict           : \(nativeOK ? "✅ NATIVE — recognizer runs at full speed" : "⚠️ NOT NATIVE — running under x86_64/Rosetta")
        └───────────────────────────────────────────────────────────────
        """)

        if !nativeOK {
            print("""
            Hint: On Apple Silicon Macs, ensure the Xcode scheme's
            "Run ▸ Options ▸ Open using Rosetta" is OFF, and that the
            target's Build Settings have no `EXCLUDED_ARCHS = arm64` for
            the iphonesimulator SDK. The xcframework already provides an
            arm64 simulator slice.
            """)
        }
    }
}
