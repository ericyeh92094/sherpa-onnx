package com.k2fsa.sherpa.onnx

private const val MIN_LANGUAGE_CHUNK_LENGTH = 3

private enum class Script { HAN, KANA, HANGUL, LATIN, NEUTRAL }

enum class AsrLanguage(val tag: String, val displayName: String, val displayTag: String) {
    ZH("zh", "中文", "中"),
    YUE("yue", "粵語", "粵"),
    KO("ko", "한국어", "한"),
    EN("en", "English", "EN"),
    JA("ja", "日本語", "日"),
    UNKNOWN("", "Unknown", "?");

    val panelSide: PanelSide
        get() = when (this) {
            ZH, YUE, KO -> PanelSide.LEFT
            EN, JA, UNKNOWN -> PanelSide.RIGHT
        }

    companion object {
        fun fromSenseVoiceTag(tag: String, text: String): AsrLanguage {
            val cleaned = tag
                .replace("<|", "")
                .replace("|>", "")
                .lowercase()
            return values().firstOrNull { it.tag == cleaned } ?: detectFromText(text)
        }

        fun detectFromText(text: String): AsrLanguage {
            for (ch in text) {
                val code = ch.code
                when (code) {
                    in 0xAC00..0xD7AF -> return KO
                    in 0x3040..0x30FF, in 0x31F0..0x31FF -> return JA
                    in 0x4E00..0x9FFF, in 0x3400..0x4DBF, in 0xF900..0xFAFF -> return ZH
                }
            }
            return EN
        }
    }
}

enum class PanelSide { LEFT, RIGHT }

enum class TargetLanguage(val displayName: String) {
    CHINESE_TRADITIONAL("繁體中文"),
    ENGLISH("English"),
    JAPANESE("日本語"),
    KOREAN("한국어");

    fun matches(asr: AsrLanguage): Boolean = when (this) {
        CHINESE_TRADITIONAL -> asr == AsrLanguage.ZH || asr == AsrLanguage.YUE
        ENGLISH -> asr == AsrLanguage.EN
        JAPANESE -> asr == AsrLanguage.JA
        KOREAN -> asr == AsrLanguage.KO
    }

    companion object {
        fun fromPosition(position: Int): TargetLanguage = values().getOrElse(position) { ENGLISH }
        fun displayNames(): Array<String> = values().map { it.displayName }.toTypedArray()
    }
}

data class LanguageChunk(val language: AsrLanguage, val text: String)

fun splitTextByLanguage(text: String, fallback: AsrLanguage): List<LanguageChunk> {
    val trimmed = text.trim()
    if (trimmed.isEmpty()) return emptyList()


    fun script(ch: Char): Script {
        if (ch.isWhitespace() || Character.getType(ch).let {
                it == Character.CONNECTOR_PUNCTUATION.toInt() ||
                        it == Character.DASH_PUNCTUATION.toInt() ||
                        it == Character.START_PUNCTUATION.toInt() ||
                        it == Character.END_PUNCTUATION.toInt() ||
                        it == Character.OTHER_PUNCTUATION.toInt()
            }) {
            return Script.NEUTRAL
        }
        return when (ch.code) {
            in 0xAC00..0xD7AF -> Script.HANGUL
            in 0x3040..0x30FF, in 0x31F0..0x31FF -> Script.KANA
            in 0x4E00..0x9FFF, in 0x3400..0x4DBF, in 0xF900..0xFAFF -> Script.HAN
            in 0x0030..0x0039, in 0x0041..0x005A, in 0x0061..0x007A,
            in 0x00C0..0x024F, in 0x1E00..0x1EFF -> Script.LATIN
            else -> Script.NEUTRAL
        }
    }

    fun mapScript(s: Script): AsrLanguage = when (s) {
        Script.HAN -> when (fallback) {
            AsrLanguage.JA -> AsrLanguage.JA
            AsrLanguage.YUE -> AsrLanguage.YUE
            else -> AsrLanguage.ZH
        }
        Script.KANA -> AsrLanguage.JA
        Script.HANGUL -> AsrLanguage.KO
        Script.LATIN -> AsrLanguage.EN
        Script.NEUTRAL -> fallback
    }

    data class Run(var script: Script, var text: String)

    val runs = mutableListOf<Run>()
    for (ch in trimmed) {
        val s = script(ch)
        if (runs.isEmpty()) {
            if (s != Script.NEUTRAL) runs.add(Run(s, ch.toString()))
        } else {
            val last = runs.last()
            if (s == Script.NEUTRAL || last.script == s) {
                last.text += ch
            } else {
                runs.add(Run(s, ch.toString()))
            }
        }
    }

    val chunks = mutableListOf<LanguageChunk>()
    for (run in runs) {
        val lang = mapScript(run.script)
        if (chunks.lastOrNull()?.language == lang) {
            val last = chunks.removeAt(chunks.lastIndex)
            chunks.add(LanguageChunk(lang, last.text + run.text))
        } else {
            chunks.add(LanguageChunk(lang, run.text))
        }
    }

    var changed = true
    while (changed && chunks.size > 1) {
        changed = false
        val index = chunks.indexOfFirst { it.text.length < MIN_LANGUAGE_CHUNK_LENGTH }
        if (index >= 0) {
            if (index == 0) {
                val next = chunks[1]
                chunks[1] = LanguageChunk(next.language, chunks[0].text + next.text)
                chunks.removeAt(0)
            } else {
                val prev = chunks[index - 1]
                chunks[index - 1] = LanguageChunk(prev.language, prev.text + chunks[index].text)
                chunks.removeAt(index)
                val mergeIndex = index - 1
                if (mergeIndex + 1 < chunks.size && chunks[mergeIndex].language == chunks[mergeIndex + 1].language) {
                    chunks[mergeIndex] = LanguageChunk(
                        chunks[mergeIndex].language,
                        chunks[mergeIndex].text + chunks[mergeIndex + 1].text
                    )
                    chunks.removeAt(mergeIndex + 1)
                }
            }
            changed = true
        }
    }

    return chunks
}

