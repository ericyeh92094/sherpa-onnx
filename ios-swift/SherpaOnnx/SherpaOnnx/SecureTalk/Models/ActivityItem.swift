//
//  ActivityItem.swift
//  SherpaOnnx (SecureTalk port)
//
//  Ported from SecureTalk/SecureTalkUI/Models/ActivityItem.swift
//  Trimmed for iOS — no NSWindow / file-system bookmark dependencies.
//

import Foundation
import Combine

enum L10n {
  static func string(_ key: String, comment: String = "") -> String {
    NSLocalizedString(key, comment: comment)
  }

  static func format(_ key: String, _ arguments: CVarArg..., comment: String = "") -> String {
    String(format: NSLocalizedString(key, comment: comment), locale: Locale.current, arguments: arguments)
  }
}

enum ActivityType: String, Codable, CaseIterable {
    case offlineTranscription
    case realtimeTranscriptionAndTranslation
    case conversationTranslation
    case dictationInput

    var displayName: String {
        switch self {
        case .offlineTranscription:           return L10n.string("音檔轉文字")
        case .realtimeTranscriptionAndTranslation: return L10n.string("即時轉文字及翻譯")
        case .conversationTranslation:        return L10n.string("對話翻譯")
        case .dictationInput:                 return L10n.string("語音鍵盤輸入")
        }
    }

    var systemImageName: String {
        switch self {
        case .offlineTranscription:           return "waveform"
        case .realtimeTranscriptionAndTranslation: return "mic.and.signal.meter"
        case .conversationTranslation:        return "bubble.left.and.bubble.right"
        case .dictationInput:                 return "keyboard"
        }
    }
}

enum ActivityGeneratedFileKind: String, Codable, CaseIterable {
    case transcript
    case translation
    case summary
    case other

    var displayName: String {
        switch self {
        case .transcript:  return L10n.string("逐字稿")
        case .translation: return L10n.string("翻譯")
        case .summary:     return L10n.string("摘要")
        case .other:       return L10n.string("檔案")
        }
    }

    var systemImageName: String {
        switch self {
        case .transcript:  return "doc.text"
        case .translation: return "character.bubble"
        case .summary:     return "sparkles"
        case .other:       return "doc"
        }
    }
}

struct ActivityGeneratedFile: Identifiable, Codable, Equatable {
    let id: UUID
    var kind: ActivityGeneratedFileKind
    var fileName: String
    var urlString: String
    var createdAt: Date

    var url: URL? { URL(string: urlString) }

    init(id: UUID = UUID(),
         kind: ActivityGeneratedFileKind,
         fileName: String,
         url: URL,
         createdAt: Date = Date()) {
        self.id = id
        self.kind = kind
        self.fileName = fileName
        self.urlString = url.absoluteString
        self.createdAt = createdAt
    }
}

struct ActivityItem: Identifiable, Codable, Equatable {
    let id: UUID
    var type: ActivityType
    var title: String
    var subtitle: String
    var createdAt: Date
    var durationSeconds: Double?
    var transcriptPreview: String?
    var generatedFiles: [ActivityGeneratedFile]

    init(id: UUID = UUID(),
         type: ActivityType,
         title: String,
         subtitle: String = "",
         createdAt: Date = Date(),
         durationSeconds: Double? = nil,
         transcriptPreview: String? = nil,
         generatedFiles: [ActivityGeneratedFile] = []) {
        self.id = id
        self.type = type
        self.title = title
        self.subtitle = subtitle
        self.createdAt = createdAt
        self.durationSeconds = durationSeconds
        self.transcriptPreview = transcriptPreview
        self.generatedFiles = generatedFiles
    }

    private enum CodingKeys: String, CodingKey {
        case id, type, title, subtitle, createdAt, durationSeconds, transcriptPreview, generatedFiles
    }

    init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        id = try container.decode(UUID.self, forKey: .id)
        type = try container.decode(ActivityType.self, forKey: .type)
        title = try container.decode(String.self, forKey: .title)
        subtitle = try container.decodeIfPresent(String.self, forKey: .subtitle) ?? ""
        createdAt = try container.decode(Date.self, forKey: .createdAt)
        durationSeconds = try container.decodeIfPresent(Double.self, forKey: .durationSeconds)
        transcriptPreview = try container.decodeIfPresent(String.self, forKey: .transcriptPreview)
        generatedFiles = try container.decodeIfPresent([ActivityGeneratedFile].self, forKey: .generatedFiles) ?? []
    }
}

@MainActor
final class ActivityManager: ObservableObject {
    @Published private(set) var activities: [ActivityItem] = []

    private let storageKey = "secureTalk.activities.v1"

    init() { load() }

    @discardableResult
    func add(_ item: ActivityItem) -> UUID {
        activities.insert(item, at: 0)
        persist()
        return item.id
    }

    func addGeneratedFile(_ file: ActivityGeneratedFile, to activityID: UUID) {
        guard let index = activities.firstIndex(where: { $0.id == activityID }) else { return }
        activities[index].generatedFiles.removeAll {
            $0.kind == file.kind && $0.urlString == file.urlString
        }
        activities[index].generatedFiles.append(file)
        persist()
    }

    func remove(_ item: ActivityItem) {
        activities.removeAll { $0.id == item.id }
        persist()
    }

    func clearActivities() {
        activities.removeAll()
        persist()
    }

    // MARK: - Persistence (UserDefaults — sufficient for UI-port phase)

    private func load() {
        guard let data = UserDefaults.standard.data(forKey: storageKey) else { return }
        if let decoded = try? JSONDecoder().decode([ActivityItem].self, from: data) {
            activities = decoded
        }
    }

    private func persist() {
        if let data = try? JSONEncoder().encode(activities) {
            UserDefaults.standard.set(data, forKey: storageKey)
        }
    }
}
