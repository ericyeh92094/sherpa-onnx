package com.k2fsa.sherpa.onnx

private const val SENSE_VOICE_SMALL_MODEL_DIR = "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"
private const val SILERO_VAD_MODEL = "silero_vad.onnx"
const val DEFAULT_SENSE_VOICE_SMALL_MODEL = "$SENSE_VOICE_SMALL_MODEL_DIR/model.int8.onnx"
const val DEFAULT_SENSE_VOICE_SMALL_TOKENS = "$SENSE_VOICE_SMALL_MODEL_DIR/tokens.txt"
const val FLAT_SENSE_VOICE_SMALL_MODEL = "model.int8.onnx"
const val FLAT_SENSE_VOICE_SMALL_TOKENS = "tokens 2.txt"

fun getDefaultSenseVoiceNumThreads(): Int {
    return maxOf(1, minOf(Runtime.getRuntime().availableProcessors(), 4))
}

fun getSenseVoiceSmallModelConfig(
    model: String = DEFAULT_SENSE_VOICE_SMALL_MODEL,
    tokens: String = DEFAULT_SENSE_VOICE_SMALL_TOKENS,
    language: String = "",
    useInverseTextNormalization: Boolean = true,
    numThreads: Int = getDefaultSenseVoiceNumThreads(),
    provider: String = "cpu",
    debug: Boolean = false,
): OfflineModelConfig {
    return OfflineModelConfig(
        senseVoice = OfflineSenseVoiceModelConfig(
            model = model,
            language = language,
            useInverseTextNormalization = useInverseTextNormalization,
        ),
        tokens = tokens,
        numThreads = numThreads,
        provider = provider,
        debug = debug,
        modelType = "sense_voice",
    )
}

fun getSenseVoiceSmallRecognizerConfig(
    sampleRate: Int = 16000,
    model: String = DEFAULT_SENSE_VOICE_SMALL_MODEL,
    tokens: String = DEFAULT_SENSE_VOICE_SMALL_TOKENS,
    language: String = "",
    useInverseTextNormalization: Boolean = true,
): OfflineRecognizerConfig {
    return OfflineRecognizerConfig(
        featConfig = getFeatureConfig(sampleRate = sampleRate, featureDim = 80),
        modelConfig = getSenseVoiceSmallModelConfig(
            model = model,
            tokens = tokens,
            language = language,
            useInverseTextNormalization = useInverseTextNormalization,
        ),
        decodingMethod = "greedy_search",
    )
}

fun getSileroVadForSenseVoiceConfig(): VadModelConfig {
    return VadModelConfig(
        sileroVadModelConfig = SileroVadModelConfig(
            model = SILERO_VAD_MODEL,
            threshold = 0.5f,
            minSilenceDuration = 0.25f,
            minSpeechDuration = 0.25f,
            windowSize = 512,
            maxSpeechDuration = 5.0f,
        ),
        sampleRate = 16000,
        numThreads = 1,
        provider = "cpu",
        debug = false,
    )
}

