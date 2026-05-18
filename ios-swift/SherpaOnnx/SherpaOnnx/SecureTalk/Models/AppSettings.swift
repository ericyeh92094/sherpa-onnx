//
//  AppSettings.swift
//  SherpaOnnx (SecureTalk port)
//
//  Slimmed-down iOS port of SecureTalk/SecureTalkUI/Models/AppSettings.swift.
//  Drops macOS-only bookmark-based output directories; keeps user-facing toggles.
//

import Foundation
import Combine

enum STASRLanguage: String, CaseIterable, Identifiable {
    case auto, zh, en, ja, ko
    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .auto: return L10n.string("自動")
        case .zh:   return L10n.string("中文")
        case .en:   return "English"
        case .ja:   return "日本語"
        case .ko:   return "한국어"
        }
    }
}

@MainActor
final class AppSettings: ObservableObject {
    static let shared = AppSettings()

    @Published var isDiarizationEnabled: Bool {
        didSet { UserDefaults.standard.set(isDiarizationEnabled, forKey: K.diarization) }
    }
    @Published var diarizationMaxSpeakers: Int {
        didSet {
            let v = min(max(diarizationMaxSpeakers, 0), 10)
            if v != diarizationMaxSpeakers { diarizationMaxSpeakers = v; return }
            UserDefaults.standard.set(v, forKey: K.maxSpeakers)
        }
    }
    @Published var isTimestampEnabled: Bool {
        didSet { UserDefaults.standard.set(isTimestampEnabled, forKey: K.timestamps) }
    }
    @Published var isSummaryGenerationEnabled: Bool {
        didSet { UserDefaults.standard.set(isSummaryGenerationEnabled, forKey: K.summary) }
    }
    @Published var asrLanguage: STASRLanguage {
        didSet { UserDefaults.standard.set(asrLanguage.rawValue, forKey: K.language) }
    }
    @Published var translationTargetLanguage: TargetLanguage {
        didSet { UserDefaults.standard.set(translationTargetLanguage.rawValue, forKey: K.translationTargetLanguage) }
    }
    @Published var hasAcceptedEULA: Bool {
        didSet { UserDefaults.standard.set(hasAcceptedEULA, forKey: K.eula) }
    }

    private enum K {
        static let diarization = "secureTalk.diarization"
        static let maxSpeakers = "secureTalk.maxSpeakers"
        static let timestamps  = "secureTalk.timestamps"
        static let summary     = "secureTalk.summary"
        static let language    = "secureTalk.language"
        static let translationTargetLanguage = "secureTalk.translationTargetLanguage"
        static let eula        = "secureTalk.eula"
    }

    private init() {
        let d = UserDefaults.standard
        self.isDiarizationEnabled = d.object(forKey: K.diarization) as? Bool ?? true
        self.diarizationMaxSpeakers = d.object(forKey: K.maxSpeakers) as? Int ?? 4
        self.isTimestampEnabled = d.object(forKey: K.timestamps) as? Bool ?? true
        self.isSummaryGenerationEnabled = d.object(forKey: K.summary) as? Bool ?? true
        self.asrLanguage = STASRLanguage(rawValue: d.string(forKey: K.language) ?? "auto") ?? .auto
        self.translationTargetLanguage = TargetLanguage(rawValue: d.string(forKey: K.translationTargetLanguage) ?? "english") ?? .english
        // EULA defaults to accepted on iOS port — surfacing an EULA flow is out of scope here.
        self.hasAcceptedEULA = d.object(forKey: K.eula) as? Bool ?? true
    }

    func acceptEULA() { hasAcceptedEULA = true }
    func resetEULAAcceptance() { hasAcceptedEULA = false }
}
