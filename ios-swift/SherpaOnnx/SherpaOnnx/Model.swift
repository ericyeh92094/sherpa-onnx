import Foundation

func getResource(_ forResource: String, _ ofType: String) -> String {
  let path = Bundle.main.path(forResource: forResource, ofType: ofType)
  precondition(
    path != nil,
    "\(forResource).\(ofType) does not exist!\n" + "Remember to change \n"
      + "  Build Phases -> Copy Bundle Resources\n" + "to add it!"
  )
  return path!
}
/// Please refer to
/// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html
/// to download pre-trained models

/// sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20 (Bilingual, Chinese + English)
/// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/zipformer-transducer-models.html
func getBilingualStreamZhEnZipformer20230220() -> SherpaOnnxOnlineModelConfig {
  let encoder = getResource("encoder-epoch-99-avg-1", "onnx")
  let decoder = getResource("decoder-epoch-99-avg-1", "onnx")
  let joiner = getResource("joiner-epoch-99-avg-1", "onnx")
  let tokens = getResource("tokens", "txt")

  return sherpaOnnxOnlineModelConfig(
    tokens: tokens,
    transducer: sherpaOnnxOnlineTransducerModelConfig(
      encoder: encoder,
      decoder: decoder,
      joiner: joiner
    ),
    numThreads: 1,
    modelType: "zipformer"
  )
}

func getZhZipformer20230615() -> SherpaOnnxOnlineModelConfig {
  let encoder = getResource("encoder-epoch-12-avg-4-chunk-16-left-128", "onnx")
  let decoder = getResource("decoder-epoch-12-avg-4-chunk-16-left-128", "onnx")
  let joiner = getResource("joiner-epoch-12-avg-4-chunk-16-left-128", "onnx")
  let tokens = getResource("tokens", "txt")

  return sherpaOnnxOnlineModelConfig(
    tokens: tokens,
    transducer: sherpaOnnxOnlineTransducerModelConfig(
      encoder: encoder,
      decoder: decoder,
      joiner: joiner
    ),
    numThreads: 1,
    modelType: "zipformer2"
  )
}

func getZhZipformer20230615Int8() -> SherpaOnnxOnlineModelConfig {
  let encoder = getResource("encoder-epoch-12-avg-4-chunk-16-left-128.int8", "onnx")
  let decoder = getResource("decoder-epoch-12-avg-4-chunk-16-left-128", "onnx")
  let joiner = getResource("joiner-epoch-12-avg-4-chunk-16-left-128", "onnx")
  let tokens = getResource("tokens", "txt")

  return sherpaOnnxOnlineModelConfig(
    tokens: tokens,
    transducer: sherpaOnnxOnlineTransducerModelConfig(
      encoder: encoder,
      decoder: decoder,
      joiner: joiner),
    numThreads: 1,
    modelType: "zipformer2"
  )
}

func getEnZipformer20230626() -> SherpaOnnxOnlineModelConfig {
  let encoder = getResource("encoder-epoch-99-avg-1-chunk-16-left-128", "onnx")
  let decoder = getResource("decoder-epoch-99-avg-1-chunk-16-left-128", "onnx")
  let joiner = getResource("joiner-epoch-99-avg-1-chunk-16-left-128", "onnx")
  let tokens = getResource("tokens", "txt")

  return sherpaOnnxOnlineModelConfig(
    tokens: tokens,
    transducer: sherpaOnnxOnlineTransducerModelConfig(
      encoder: encoder,
      decoder: decoder,
      joiner: joiner),
    numThreads: 1,
    modelType: "zipformer2"
  )
}

func getBilingualStreamingZhEnParaformer() -> SherpaOnnxOnlineModelConfig {
  let encoder = getResource("encoder.int8", "onnx")
  let decoder = getResource("decoder.int8", "onnx")
  let tokens = getResource("tokens", "txt")

  return sherpaOnnxOnlineModelConfig(
    tokens: tokens,
    paraformer: sherpaOnnxOnlineParaformerModelConfig(
      encoder: encoder,
      decoder: decoder),
    numThreads: 1,
    modelType: "paraformer"
  )
}

/// Please refer to
/// https://k2-fsa.github.io/sherpa/onnx/pretrained_models/index.html
/// to add more models if you need

// MARK: - SenseVoice Small (offline / non-streaming)
//
// Bundle resources expected (already added to "Copy Bundle Resources"):
//   - silero_vad.onnx     (Silero VAD model)
//   - tokens 2.txt        (SenseVoice tokens file; note the space in the name)
//   - model.int8.onnx     (SenseVoice Small int8 ONNX model)
//
// Reference model:
//   sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17 (SenseVoice Small)
//   https://k2-fsa.github.io/sherpa/onnx/sense-voice/index.html

/// Default ONNX Runtime intra-op thread count for the SenseVoice recognizer.
///
/// iPhone CPUs are asymmetric (e.g. 2 performance + 4 efficiency cores on
/// A14–A18). Spawning more threads than performance cores typically hurts
/// because ONNX Runtime spreads work onto the slower efficiency cores and
/// pays additional synchronization cost. We therefore cap the default at 4,
/// which empirically gives the best wall-clock latency on modern iPhones
/// while still letting older / smaller devices use whatever they have.
///
/// Override this by passing a custom `numThreads` to `getSenseVoiceSmall`
/// or `createSenseVoiceRecognizer`.
var defaultSenseVoiceNumThreads: Int {
    let cores = ProcessInfo.processInfo.activeProcessorCount
    return max(1, min(cores, 4))
}

/// ONNX Runtime execution provider to request for SenseVoice.
///
/// - `cpu`     — pure CPU + NEON (always available, baseline performance).
/// - `coreml`  — Apple CoreML EP. On real devices this may dispatch supported
///               sub-graphs to the **Apple Neural Engine** / GPU, which can be
///               faster than CPU for SenseVoice. iPadOS/iOS does not permit
///               apps to submit GPU work after the scene becomes inactive or
///               backgrounded, so realtime/background-capable transcription
///               must not use CoreML by default.
/// - `xnnpack` — XNNPACK CPU kernels; sometimes faster than the default CPU
///               kernels on ARM, but not always.
enum SenseVoiceProvider: String {
    case cpu
    case coreml
    case xnnpack
}

/// Default SenseVoice provider for the app.
///
/// Use CPU by default so ASR remains safe across iPadOS multitasking, Stage
/// Manager resizing, app switching, and Picture-in-Picture/background audio.
/// CoreML/Espresso can fail in those transitions with:
///
///   kIOGPUCommandBufferCallbackErrorBackgroundExecutionNotPermitted
///
/// Callers that only run short, foreground-only jobs may still explicitly pass
/// `.coreml`, but long-lived realtime paths should keep this CPU default.
var defaultSenseVoiceProvider: SenseVoiceProvider { .cpu }

/// Builds the offline ASR model config for SenseVoice Small.
///
/// - Parameters:
///   - language: "" (auto), "zh", "en", "ja", "ko", or "yue".
///   - useInverseTextNormalization: enable ITN in the SenseVoice post-processing.
///   - numThreads: ONNX Runtime intra-op thread count. Defaults to
///     `defaultSenseVoiceNumThreads` (typically 4 on modern iPhones).
///   - provider: execution provider (see `SenseVoiceProvider`). Defaults to
///     `defaultSenseVoiceProvider` (`.cpu`) because realtime/background-capable
///     iPadOS transcription must not submit CoreML/GPU work while inactive.
func getSenseVoiceSmall(
    language: String = "",
    useInverseTextNormalization: Bool = true,
    numThreads: Int? = nil,
    provider: SenseVoiceProvider = defaultSenseVoiceProvider
) -> SherpaOnnxOfflineModelConfig {
    let model = getResource("model.int8", "onnx")
    let tokens = getResource("tokens 2", "txt")

    let senseVoiceConfig = sherpaOnnxOfflineSenseVoiceModelConfig(
        model: model,
        language: language,
        useInverseTextNormalization: useInverseTextNormalization
    )

    let threads = numThreads ?? defaultSenseVoiceNumThreads
    print("SenseVoice provider = \(provider.rawValue), numThreads = \(threads) (active cores = \(ProcessInfo.processInfo.activeProcessorCount))")

    return sherpaOnnxOfflineModelConfig(
        tokens: tokens,
        numThreads: threads,
        provider: provider.rawValue,
        debug: 0,
        modelType: "sense_voice",
        senseVoice: senseVoiceConfig
    )
}

/// Builds the Silero VAD model config used to segment audio before feeding
/// SenseVoice. Use a 16 kHz sample rate.
///
/// VAD is very cheap, so 1 thread is fine and avoids stealing time from the
/// recognizer threadpool. We keep VAD on CPU (CoreML compilation of the tiny
/// Silero graph isn't worth the warm-up cost).
func getSileroVad(numThreads: Int = 1) -> SherpaOnnxVadModelConfig {
    let sileroVad = sherpaOnnxSileroVadModelConfig(
        model: getResource("silero_vad", "onnx")
    )
    return sherpaOnnxVadModelConfig(
        sileroVad: sileroVad,
        sampleRate: 16000,
        numThreads: numThreads,
        provider: "cpu",
        debug: 0
    )
}

/// Convenience: builds a fully-configured offline recognizer for SenseVoice Small.
func createSenseVoiceRecognizer(
    numThreads: Int? = nil,
    provider: SenseVoiceProvider = defaultSenseVoiceProvider
) -> SherpaOnnxOfflineRecognizer {
    let modelConfig = getSenseVoiceSmall(numThreads: numThreads, provider: provider)
    let featConfig = sherpaOnnxFeatureConfig(
        sampleRate: 16000,
        featureDim: 80
    )
    var config = sherpaOnnxOfflineRecognizerConfig(
        featConfig: featConfig,
        modelConfig: modelConfig
    )
    return SherpaOnnxOfflineRecognizer(config: &config)
}

/// Convenience: builds a Silero VAD wrapper sized for ~30 s of audio buffering.
func createSileroVad(bufferSizeInSeconds: Float = 30) -> SherpaOnnxVoiceActivityDetectorWrapper {
    var vadConfig = getSileroVad()
    return SherpaOnnxVoiceActivityDetectorWrapper(
        config: &vadConfig,
        buffer_size_in_seconds: bufferSizeInSeconds
    )
}
