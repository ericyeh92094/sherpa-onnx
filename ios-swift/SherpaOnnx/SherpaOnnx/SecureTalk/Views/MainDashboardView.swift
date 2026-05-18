//
//  MainDashboardView.swift
//  SherpaOnnx (SecureTalk port)
//
//  Adapted from SecureTalk/SecureTalkUI/Views/MainDashboardView.swift.
//  - macOS NSWindow-spawning navigation replaced with a parent-supplied
//    `onSelect` callback (the parent owns NavigationStack/Split).
//  - Layout adapts via `ViewThatFits`: 3-card row on iPad/wide,
//    vertical stack on iPhone/narrow.
//

import Foundation
import SwiftUI

enum SecureTalkFeature: Hashable, Identifiable, CaseIterable {
    case audioFileASR
    case realtimeASR
    case bidiRealtime
    case floatingOverlay
    case summary

    var id: Self { self }

    var title: String {
        switch self {
        case .audioFileASR:    return L10n.string("音檔轉文字服務")
        case .realtimeASR:     return L10n.string("即時轉文字及翻譯服務")
        case .bidiRealtime:    return L10n.string("對話翻譯模式")
        case .floatingOverlay: return L10n.string("懸浮字幕（PiP）")
        case .summary:         return L10n.string("摘要")
        }
    }

    var systemImage: String {
        switch self {
        case .audioFileASR:    return "waveform"
        case .realtimeASR:     return "mic.and.signal.meter"
        case .bidiRealtime:    return "bubble.left.and.bubble.right"
        case .floatingOverlay: return "pip.fill"
        case .summary:         return "doc.text.magnifyingglass"
        }
    }

    var subtitle: String {
        switch self {
        case .audioFileASR:    return L10n.string("上傳音檔，產生逐字稿與摘要。")
        case .realtimeASR:     return L10n.string("使用麥克風即時辨識，並可選擇翻譯。")
        case .bidiRealtime:    return L10n.string("雙向對話翻譯，左右分欄顯示。")
        case .floatingOverlay: return L10n.string("以子母畫面在 YouTube/Safari 上顯示即時字幕。")
        case .summary:         return L10n.string("閱讀與整理已產生的逐字稿摘要。")
        }
    }
}

extension SecureTalkFeature {
    static let sceneActivityType = "com.securetalk-ios.app.scene"
    private static let sceneFeatureKey = "SecureTalkFeature"

    var restorationIdentifier: String {
        switch self {
        case .audioFileASR:    return "audioFileASR"
        case .realtimeASR:     return "realtimeASR"
        case .bidiRealtime:    return "bidiRealtime"
        case .floatingOverlay: return "floatingOverlay"
        case .summary:         return "summary"
        }
    }

    init?(restorationIdentifier: String) {
        switch restorationIdentifier {
        case "audioFileASR":    self = .audioFileASR
        case "realtimeASR":     self = .realtimeASR
        case "bidiRealtime":    self = .bidiRealtime
        case "floatingOverlay": self = .floatingOverlay
        case "summary":         self = .summary
        default:                 return nil
        }
    }

    static func makeSceneActivity(for feature: SecureTalkFeature?) -> NSUserActivity {
        let activity = NSUserActivity(activityType: sceneActivityType)
        activity.title = feature?.title ?? "SecureTalk"
        activity.isEligibleForHandoff = false
        activity.isEligibleForSearch = false

        if let feature {
            activity.userInfo = [sceneFeatureKey: feature.restorationIdentifier]
            activity.targetContentIdentifier = feature.restorationIdentifier
        } else {
            activity.targetContentIdentifier = "dashboard"
        }

        return activity
    }

    static func feature(from activity: NSUserActivity?) -> SecureTalkFeature? {
        guard activity?.activityType == sceneActivityType,
              let identifier = activity?.userInfo?[sceneFeatureKey] as? String else {
            return nil
        }

        return SecureTalkFeature(restorationIdentifier: identifier)
    }

    static func feature(from connectionOptions: UIScene.ConnectionOptions) -> SecureTalkFeature? {
        connectionOptions.userActivities.lazy.compactMap { feature(from: $0) }.first
    }
}

struct MainDashboardView: View {
    @EnvironmentObject var activityManager: ActivityManager
    @EnvironmentObject var appSettings: AppSettings

    /// Parent-supplied selection handler. The parent (SecureTalkRootView)
    /// owns the NavigationStack/Split so the dashboard itself stays
    /// navigation-agnostic and reusable.
    let onSelect: (SecureTalkFeature) -> Void

    @State private var selectedCategory: ActivityCategory = .all
    @State private var searchText = ""
    @State private var showClearConfirm = false

    enum ActivityCategory: String, CaseIterable, Identifiable {
        case all, offline, realtime, bidi, dictation
        var id: String { rawValue }
        var displayName: String {
            switch self {
      case .all:      return L10n.string("所有活動")
      case .offline:  return L10n.string("音檔轉文字")
      case .realtime: return L10n.string("即時轉文字及翻譯")
      case .bidi:     return L10n.string("對話翻譯")
      case .dictation: return L10n.string("語音鍵盤輸入")
            }
        }
        func matches(_ a: ActivityItem) -> Bool {
            switch self {
            case .all:      return true
            case .offline:  return a.type == .offlineTranscription
            case .realtime: return a.type == .realtimeTranscriptionAndTranslation
            case .bidi:     return a.type == .conversationTranslation
            case .dictation: return a.type == .dictationInput
            }
        }
    }

    private static let activitySearchDateFormatter: DateFormatter = {
        let formatter = DateFormatter()
        formatter.dateStyle = .medium
        formatter.timeStyle = .short
        return formatter
    }()

    private var filtered: [ActivityItem] {
        let query = searchText.trimmingCharacters(in: .whitespacesAndNewlines)
        return activityManager.activities.filter { item in
            selectedCategory.matches(item) && (query.isEmpty || item.matchesActivitySearch(query, dateFormatter: Self.activitySearchDateFormatter))
        }
    }

    private var hasActiveActivityFilters: Bool {
        selectedCategory != .all || !searchText.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
    }

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 16) {
                header
                actionCards
                Divider().padding(.horizontal, 16)
                activitySection
            }
            .padding(.vertical, 12)
        }
        .alert("清除活動列表", isPresented: $showClearConfirm) {
            Button("取消", role: .cancel) {}
            Button("清除", role: .destructive) { activityManager.clearActivities() }
        } message: {
            Text("確定要清除所有活動紀錄嗎？此操作無法復原。")
        }
    }

    // MARK: - Header

    private var header: some View {
        VStack(alignment: .leading, spacing: 6) {
            //Text("SecureTalk")
            //    .font(.system(size: 24, weight: .bold))
            Text("為您提供無縫的音檔轉文字和翻譯服務。")
                .font(.system(size: 20))
                .foregroundColor(.secondary)
        }
        .padding(.horizontal, 16)
        .frame(maxWidth: .infinity, alignment: .leading)
    }

    // MARK: - Action Cards

    @ViewBuilder
    private var actionCards: some View {
        let features: [SecureTalkFeature] = [.audioFileASR, .realtimeASR, .bidiRealtime, .floatingOverlay]
        ViewThatFits(in: .horizontal) {
            HStack(spacing: 12) {
                ForEach(features) { card(for: $0, primary: $0 == .realtimeASR) }
            }
            .padding(.horizontal, 16)

            VStack(spacing: 12) {
                ForEach(features) { card(for: $0, primary: $0 == .realtimeASR) }
            }
            .padding(.horizontal, 16)
        }
    }

    @ViewBuilder
    private func card(for feature: SecureTalkFeature, primary: Bool) -> some View {
        ActionCard(
            title: feature.title,
            subtitle: feature.subtitle,
            systemImage: feature.systemImage,
            isPrimary: primary
        ) {
            onSelect(feature)
        }
    }

    // MARK: - Activity List

    private var activitySection: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("活動列表").font(.system(size: 18, weight: .semibold))
                Spacer()
                        Text(L10n.format("總共: %lld 次", filtered.count))
                    .font(.system(size: 13))
                    .foregroundColor(.secondary)
            }
            .padding(.horizontal, 16)

            VStack(alignment: .leading, spacing: 10) {
                HStack(spacing: 10) {
                    Picker("分類", selection: $selectedCategory) {
                        ForEach(ActivityCategory.allCases) { c in
                            Text(c.displayName).tag(c)
                        }
                    }
                    .pickerStyle(.menu)

                    Spacer()

                    if hasActiveActivityFilters {
                        Button("重設篩選") {
                            selectedCategory = .all
                            searchText = ""
                        }
                        .secureTalkButtonStyle()
                    }

                    Button("清除") { showClearConfirm = true }
                        .secureTalkButtonStyle()
                        .disabled(activityManager.activities.isEmpty)
                }

                HStack(spacing: 8) {
                    Image(systemName: "magnifyingglass")
                        .foregroundColor(.secondary)
                    TextField("搜尋活動、日期或檔名", text: $searchText)
                        .textInputAutocapitalization(.never)
                        .disableAutocorrection(true)
                    if !searchText.isEmpty {
                        Button {
                            searchText = ""
                        } label: {
                            Image(systemName: "xmark.circle.fill")
                                .foregroundColor(.secondary)
                        }
                        .buttonStyle(.plain)
                        .accessibilityLabel("清除搜尋")
                    }
                }
                .padding(.horizontal, 10)
                .padding(.vertical, 8)
                .background(Color(.secondarySystemBackground))
                .clipShape(RoundedRectangle(cornerRadius: 10))
            }
            .padding(.horizontal, 16)

            if filtered.isEmpty {
                emptyState
            } else {
                LazyVStack(spacing: 0) {
                    ForEach(filtered) { item in
                        ActivityRow(activity: item)
                        Divider().padding(.leading, 56)
                    }
                }
            }
        }
    }

    private var emptyState: some View {
        VStack(spacing: 8) {
            Image(systemName: hasActiveActivityFilters ? "magnifyingglass" : "tray")
                .font(.system(size: 36))
                .foregroundColor(.secondary)
            Text(hasActiveActivityFilters ? "找不到符合條件的活動" : "尚無活動紀錄")
                .font(.system(size: 14))
                .foregroundColor(.secondary)
        }
        .frame(maxWidth: .infinity)
        .padding(.vertical, 36)
    }
}

private extension ActivityItem {
    func matchesActivitySearch(_ query: String, dateFormatter: DateFormatter) -> Bool {
        let visibleSubtitle = subtitle.trimmingCharacters(in: .whitespacesAndNewlines)
        let searchableSubtitle = Self.modelNameSubtitles.contains(visibleSubtitle.lowercased()) ? "" : visibleSubtitle
        let searchableParts: [String] = [
            title,
            searchableSubtitle,
            type.displayName,
            dateFormatter.string(from: createdAt)
        ] + generatedFiles.flatMap { file in
            [file.kind.displayName, file.fileName]
        }

        return searchableParts.contains {
            $0.range(of: query, options: [.caseInsensitive, .diacriticInsensitive]) != nil
        }
    }

    private static var modelNameSubtitles: Set<String> {
        ["sensevoice small"]
    }
}

/// Resolves a feature enum to its concrete View (used by both iPad split and
/// iPhone stack navigation paths).
struct FeatureDetailView: View {
    let feature: SecureTalkFeature
    let sessionStore: SecureTalkFeatureSessionStore

    init(feature: SecureTalkFeature,
         sessionStore: SecureTalkFeatureSessionStore) {
        self.feature = feature
        self.sessionStore = sessionStore
    }

    var body: some View {
        switch feature {
        case .audioFileASR:    AudioFileASRView()
        case .realtimeASR:
            RealtimeTranslationView(asr: sessionStore.realtimeASR,
                                    summaryViewModel: sessionStore.realtimeSummary)
        case .bidiRealtime:
            BiDiRealtimeStubView(recognizer: sessionStore.bidiRecognizer)
        case .floatingOverlay:
            FloatingOverlayView(asrMic: sessionStore.floatingASRMic,
                                asrSystem: sessionStore.floatingASRSystem,
                                sysReader: sessionStore.floatingSystemReader,
                                pip: sessionStore.floatingPiP)
        case .summary:         SummaryStubView()
        }
    }
}
