//
//  TargetLanguage.swift
//  SherpaOnnx (SecureTalk port — ios-swift target)
//
//  Ported from SecureTalk/SecureTalkUI/Views/RealtimeView.swift
//  (RealtimeView.TargetLanguage / DetectedLanguage). Supports the four
//  languages SecureTalk targets: 中文 (Hant) / English / 日本語 / 한국어.
//

import Foundation
import NaturalLanguage

enum TargetLanguage: String, CaseIterable, Identifiable {
    case chinese, english, japanese, korean
    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .chinese:  return L10n.string("中文")
        case .english:  return "English"
        case .japanese: return "日本語"
        case .korean:   return "한국어"
        }
    }

    /// BCP-47 components → Apple `Locale.Language` used by `Translation`
    /// framework.
    var appleLocale: Locale.Language {
        switch self {
        case .chinese:
            return Locale.Language(components: .init(
                languageCode: .init("zh"),
                script: .init("Hant"),
                region: .init("TW")))
        case .english:
            return Locale.Language(components: .init(
                languageCode: .init("en"),
                region: .init("US")))
        case .japanese:
            return Locale.Language(components: .init(
                languageCode: .init("ja"),
                region: .init("JP")))
        case .korean:
            return Locale.Language(components: .init(
                languageCode: .init("ko"),
                region: .init("KR")))
        }
    }
}

/// Output of the auto language detector — restricted to the four supported
/// SenseVoice languages plus `unknown` so the translation pipeline can
/// short-circuit when the source equals the target.
enum DetectedLanguage: String {
    case chinese, english, japanese, korean, unknown

    var appleLocale: Locale.Language? {
        switch self {
        case .chinese:
            return Locale.Language(components: .init(
                languageCode: .init("zh"),
                script: .init("Hant"),
                region: .init("TW")))
        case .english:
            return Locale.Language(components: .init(
                languageCode: .init("en"),
                region: .init("US")))
        case .japanese:
            return Locale.Language(components: .init(
                languageCode: .init("ja"),
                region: .init("JP")))
        case .korean:
            return Locale.Language(components: .init(
                languageCode: .init("ko"),
                region: .init("KR")))
        case .unknown:
            return nil
        }
    }

    var asTarget: TargetLanguage? {
        switch self {
        case .chinese:  return .chinese
        case .english:  return .english
        case .japanese: return .japanese
        case .korean:   return .korean
        case .unknown:  return nil
        }
    }

    var displayName: String {
        switch self {
        case .chinese:  return L10n.string("中文")
        case .english:  return "English"
        case .japanese: return "日本語"
        case .korean:   return "한국어"
        case .unknown:  return L10n.string("未知")
        }
    }
}

/// Lightweight wrapper around `NLLanguageRecognizer` that maps detected
/// languages to the four SenseVoice-supported buckets.
enum LanguageDetector {
    static func detect(_ text: String) -> DetectedLanguage {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return .unknown }

        // Quick script-based heuristics — `NLLanguageRecognizer` is sometimes
        // wrong on very short ASR snippets, so we sniff the script first.
        let scalars = trimmed.unicodeScalars
        var hiragana = 0, katakana = 0, hangul = 0, han = 0, latin = 0
        for s in scalars {
            switch s.value {
            case 0x3040...0x309F: hiragana += 1
            case 0x30A0...0x30FF: katakana += 1
            case 0xAC00...0xD7AF: hangul += 1
            case 0x4E00...0x9FFF, 0x3400...0x4DBF: han += 1
            case 0x0041...0x005A, 0x0061...0x007A: latin += 1
            default: break
            }
        }
        if hangul > 0 { return .korean }
        if hiragana + katakana > 0 { return .japanese }
        if han > 0 && latin == 0 { return .chinese }

        // Fall back to NaturalLanguage for the latin-only case.
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(trimmed)
        switch recognizer.dominantLanguage {
        case .simplifiedChinese, .traditionalChinese: return .chinese
        case .english: return .english
        case .japanese: return .japanese
        case .korean: return .korean
        default:
            if han > 0 { return .chinese }
            if latin > 0 { return .english }
            return .unknown
        }
    }
}
