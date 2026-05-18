package com.k2fsa.sherpa.onnx

data class TranslationOutput(val text: String, val translated: Boolean)

/**
 * Replaceable translation adapter for the Android SecureTalk port.
 *
 * iOS uses Apple's Translation framework. This Android sample currently bundles
 * only SenseVoice ASR + Silero VAD assets, so cross-language output is explicit
 * rather than pretending to translate. Swap this object for a local NMT/LLM
 * backend when translation assets are added.
 */
object LocalTranslationEngine {
	fun translate(text: String, source: AsrLanguage, target: TargetLanguage): TranslationOutput {
		val clean = text.trim()
		if (clean.isEmpty()) return TranslationOutput("", translated = true)
		if (target.matches(source)) return TranslationOutput(clean, translated = true)

		return TranslationOutput(
			"⚠️ Android translation backend is not bundled. " +
					"ASR detected ${source.displayName}; target is ${target.displayName}.\n$clean",
			translated = false,
		)
	}
}

