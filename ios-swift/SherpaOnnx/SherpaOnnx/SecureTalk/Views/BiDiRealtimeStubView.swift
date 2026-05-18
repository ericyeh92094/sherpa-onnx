//
//  BiDiRealtimeStubView.swift
//  SherpaOnnx (SecureTalk port)
//
//  Real implementation of the bi-directional realtime translation feature,
//  ported from `SecureTalk/SecureTalkUI/Views/BiDiRealtimeView.swift` (macOS).
//
//  ASR pipeline (on-device):
//      AVAudioEngine → 16 kHz mono Float32 → Silero VAD → SenseVoice
//      (language="auto") which provides a recognized-language label per
//      finalized speech segment.
//
//  Translation:
//      Apple's built-in Translation framework via `.translationTask`
//      (iOS 17.4+). On older iOS the BiDi panels degrade to source-only
//      transcripts.
//
//  The previous file name (BiDiRealtimeStubView.swift) is preserved purely
//  to avoid an Xcode project file edit; the public type below is named
//  `BiDiRealtimeView` to match SecureTalk and a typealias keeps the legacy
//  name working from `MainDashboardView` / `FeatureDetailView`.
//

import AVFoundation
import Foundation
import NaturalLanguage
import SwiftUI
import UniformTypeIdentifiers
#if canImport(Translation)
import Translation
#endif

// MARK: - Public type / legacy alias

typealias BiDiRealtimeStubView = BiDiRealtimeView

private struct PendingBiDiTextExport {
    let text: String
    let filename: String
}

private struct BiDiTextExportDocument: FileDocument {
    static var readableContentTypes: [UTType] { [.plainText] }

    var text: String

    init(text: String = "") {
        self.text = text
    }

    init(configuration: ReadConfiguration) throws {
        text = ""
    }

    func fileWrapper(configuration: WriteConfiguration) throws -> FileWrapper {
        FileWrapper(regularFileWithContents: text.data(using: .utf8) ?? Data())
    }
}

// MARK: - BiDi realtime translation view

struct BiDiRealtimeView: View {
    @EnvironmentObject var activityManager: ActivityManager
    @EnvironmentObject private var leaveGuard: SecureTalkLeaveGuardStore
    @Environment(\.dismiss) private var dismiss
    @Environment(\.horizontalSizeClass) private var hSize

    // MARK: - Source ASR language

    enum ASRLanguage: String {
        case zh, yue, ko, en, ja

        var panelSide: PanelSide {
            switch self {
            case .zh, .yue, .ko: return .left
            case .en, .ja:       return .right
            }
        }

        var displayTag: String {
            switch self {
            case .zh:  return "中"
            case .yue: return "粵"
            case .ko:  return "한"
            case .en:  return "EN"
            case .ja:  return "日"
            }
        }

        var displayName: String {
            switch self {
              case .zh:  return L10n.string("中文")
              case .yue: return L10n.string("粵語")
            case .ko:  return "한국어"
            case .en:  return "English"
            case .ja:  return "日本語"
            }
        }

        var appleLocale: Locale.Language {
            switch self {
            case .zh, .yue:
                return Locale.Language(components: .init(
                    languageCode: .init("zh"),
                    script: .init("Hant"),
                    region: .init("TW")))
            case .ko:
                return Locale.Language(components: .init(
                    languageCode: .init("ko"), region: .init("KR")))
            case .en:
                return Locale.Language(components: .init(
                    languageCode: .init("en"), region: .init("US")))
            case .ja:
                return Locale.Language(components: .init(
                    languageCode: .init("ja"), region: .init("JP")))
            }
        }
    }

    enum PanelSide { case left, right }

    // MARK: - Translation target language

    enum TranslationLanguage: String, CaseIterable, Identifiable {
        case chineseTraditional, english, japanese, korean
        var id: String { rawValue }

        var displayName: String {
            switch self {
              case .chineseTraditional: return L10n.string("繁體中文")
            case .english:            return "English"
            case .japanese:           return "日本語"
            case .korean:             return "한국어"
            }
        }

        /// True if the given ASR-detected language is essentially the same
        /// language as this translation target (so we can echo the source
        /// instead of round-tripping through translation).
        func matches(_ asr: ASRLanguage) -> Bool {
            switch self {
            case .chineseTraditional: return asr == .zh || asr == .yue
            case .english:            return asr == .en
            case .japanese:           return asr == .ja
            case .korean:             return asr == .ko
            }
        }

        var appleLocale: Locale.Language {
            switch self {
            case .chineseTraditional:
                return Locale.Language(components: .init(
                    languageCode: .init("zh"),
                    script: .init("Hant"),
                    region: .init("TW")))
            case .english:
                return Locale.Language(components: .init(
                    languageCode: .init("en"), region: .init("US")))
            case .japanese:
                return Locale.Language(components: .init(
                    languageCode: .init("ja"), region: .init("JP")))
            case .korean:
                return Locale.Language(components: .init(
                    languageCode: .init("ko"), region: .init("KR")))
            }
        }
    }

    // MARK: - Entry / pending translation

    struct BidiEntry: Identifiable, Equatable {
        let id: UUID
        var source: String
        var translation: String?
        var sourceLanguage: ASRLanguage
    }

    struct PendingTranslation: Identifiable, Equatable {
        let id: UUID            // matches BidiEntry.id
        let text: String
        let source: ASRLanguage
        let target: TranslationLanguage
        let side: PanelSide
    }

    // MARK: - State

    @ObservedObject private var recognizer: BiDiRealtimeRecognizer

    @State private var leaveGuardRegistrationID = UUID()
    @State private var leftEntries: [BidiEntry] = []
    @State private var rightEntries: [BidiEntry] = []

    @State private var leftTargetLanguage: TranslationLanguage =
        TranslationLanguage(rawValue:
            UserDefaults.standard.string(forKey: "bidi.leftTargetLanguage") ?? "")
        ?? .english
    @State private var rightTargetLanguage: TranslationLanguage =
        TranslationLanguage(rawValue:
            UserDefaults.standard.string(forKey: "bidi.rightTargetLanguage") ?? "")
        ?? .chineseTraditional
    @State private var isPanelSwapped: Bool =
        UserDefaults.standard.bool(forKey: "bidi.isPanelSwapped")

    @State private var showSettings = false
    @State private var contentFontSize: CGFloat = 15
    @State private var sessionStart: Date?

    @State private var pending: [PendingTranslation] = []

    @State private var translationError: String?
    @State private var showTranslationError = false
    @State private var pendingTextExport: PendingBiDiTextExport?
    @State private var textExportDocument = BiDiTextExportDocument()
    @State private var textExportFilename = "bidi-conversation.txt"
    @State private var showingTextExporter = false
    @State private var exportErrorMessage: String?
    @State private var showingUnsavedLeaveConfirmation = false
    @State private var savedConversationExportText = ""
    @State private var currentActivityID: UUID?
    @State private var generatedFiles: [ActivityGeneratedFile] = []
    @State private var pendingLeaveAction: (() -> Void)?
    @State private var timeLimitAlertMessage: String?

    init(recognizer: BiDiRealtimeRecognizer) {
        self.recognizer = recognizer
    }

    // MARK: - Body

    var body: some View {
        VStack(spacing: 0) {
            statusBar
            Divider()
            panelContainer
            Divider()
            controlBar
        }
        .background(Color(.systemBackground))
        .navigationBarBackButtonHidden(true)
        .onAppear {
            leaveGuard.register(id: leaveGuardRegistrationID) { leave in
                requestLeave(perform: leave)
            }
        }
        .onDisappear {
            leaveGuard.unregister(id: leaveGuardRegistrationID)
        }
        .toolbar {
            ToolbarItem(placement: .navigationBarLeading) {
                Button {
                    handleBackTapped()
                } label: {
                    Image(systemName: "chevron.left")
                        .font(.system(size: 17, weight: .semibold))
                }
                .accessibilityLabel("返回")
            }
        }
        .sheet(isPresented: $showSettings) {
            settingsSheet
        }
        .alert("翻譯錯誤", isPresented: $showTranslationError) {
            Button("好", role: .cancel) {}
        } message: {
            Text(translationError ?? "")
        }
        .alert(
            ASRUsagePolicy.timeLimitAlertTitle,
            isPresented: Binding(
                get: { timeLimitAlertMessage != nil },
                set: { if !$0 { timeLimitAlertMessage = nil } }
            )
        ) {
            Button(L10n.string("好"), role: .cancel) { }
        } message: {
            Text(timeLimitAlertMessage ?? "")
        }
        .alert(
            "無法儲存檔案",
            isPresented: Binding(
                get: { exportErrorMessage != nil },
                set: { if !$0 { exportErrorMessage = nil } }
            )
        ) {
            Button("好", role: .cancel) { }
        } message: {
            Text(exportErrorMessage ?? "")
        }
        .alert("尚未儲存檔案", isPresented: $showingUnsavedLeaveConfirmation) {
            Button("留下", role: .cancel) { pendingLeaveAction = nil }
            Button("不儲存並離開", role: .destructive) {
                stopRecognitionAndLeave()
            }
        } message: {
            Text(unsavedLeaveMessage)
        }
        .fileExporter(
            isPresented: $showingTextExporter,
            document: textExportDocument,
            contentType: .plainText,
            defaultFilename: textExportFilename
        ) { result in
            handleTextExport(result)
        }
        .onChange(of: leftTargetLanguage) { _ in
            UserDefaults.standard.set(leftTargetLanguage.rawValue, forKey: "bidi.leftTargetLanguage")
        }
        .onChange(of: rightTargetLanguage) { _ in
            UserDefaults.standard.set(rightTargetLanguage.rawValue, forKey: "bidi.rightTargetLanguage")
        }
        .onChange(of: isPanelSwapped) { _ in
            UserDefaults.standard.set(isPanelSwapped, forKey: "bidi.isPanelSwapped")
        }
        .onChange(of: recognizer.lastFinalized) { _ in
            handleFinalizedSegments()
        }
        .onChange(of: recognizer.errorMessage) { message in
            presentTimeLimitAlertIfNeeded(message)
        }
        .onChange(of: recognizer.isRecording) { newValue in
            if newValue {
                sessionStart = Date()
            } else if let start = sessionStart {
                saveActivity(start: start)
                sessionStart = nil
            }
        }
        .modifier(BiDiTranslationTaskModifier(
            pending: $pending,
            onTranslated: applyTranslation
        ))
    }

    private var conversationExportText: String {
        let leftDisplay  = isPanelSwapped ? rightEntries : leftEntries
        let rightDisplay = isPanelSwapped ? leftEntries  : rightEntries
        let zhKo = L10n.string("中文 / 한국어")
        let enJa = L10n.string("English / 日本語")
        let leftTitle = isPanelSwapped
          ? L10n.format("左側面板（%@ → %@）", enJa, rightTargetLanguage.displayName)
          : L10n.format("左側面板（%@ → %@）", zhKo, leftTargetLanguage.displayName)
        let rightTitle = isPanelSwapped
          ? L10n.format("右側面板（%@ → %@）", zhKo, leftTargetLanguage.displayName)
          : L10n.format("右側面板（%@ → %@）", enJa, rightTargetLanguage.displayName)

        let sections = [
            exportSection(title: leftTitle, entries: leftDisplay),
            exportSection(title: rightTitle, entries: rightDisplay)
        ]
        return sections.joined(separator: "\n\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var hasUnsavedConversationExport: Bool {
        guard hasConversationContent else { return false }
        let text = conversationExportText
        return !text.isEmpty && text != savedConversationExportText
    }

    private var hasConversationContent: Bool {
        (leftEntries + rightEntries).contains { entry in
            !entry.source.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty
            || !(entry.translation?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        }
    }

    private var unsavedLeaveMessage: String {
            L10n.string("你有尚未儲存的對話轉文字與翻譯。離開前可先使用儲存圖示將兩側面板內容存成單一文字檔。")
    }

    // MARK: - Status bar

    private var statusBar: some View {
        HStack(spacing: 12) {
            Circle()
                .fill(recognizer.isRecording ? Color.red : Color.secondary)
                .frame(width: 10, height: 10)
                  Text(recognizer.isRecording ? L10n.string("錄音中…") : L10n.string("待機"))
                .font(.system(size: 13, weight: .medium))
            if recognizer.isSpeechDetected {
                Image(systemName: "waveform")
                    .foregroundColor(.accentColor)
                    .font(.system(size: 12))
            }
            if let error = recognizer.errorMessage {
                Label(error, systemImage: "exclamationmark.triangle")
                    .font(.footnote)
                    .foregroundColor(.red)
                    .lineLimit(1)
            }
            Spacer()
            HStack(spacing: 4) {
                Button { contentFontSize = max(11, contentFontSize - 1) } label: {
                    Image(systemName: "textformat.size.smaller")
                }
                Button { contentFontSize = min(22, contentFontSize + 1) } label: {
                    Image(systemName: "textformat.size.larger")
                }
            }
            .buttonStyle(.bordered)
            .controlSize(.small)

            Button { showSettings = true } label: {
                Image(systemName: "slider.horizontal.3")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color(.secondarySystemBackground))
    }

    // MARK: - Panel container

    @ViewBuilder
    private var panelContainer: some View {
        let leftDisplay  = isPanelSwapped ? rightEntries : leftEntries
        let rightDisplay = isPanelSwapped ? leftEntries  : rightEntries
        let leftTempDisplay  = isPanelSwapped ? recognizer.rightTemp : recognizer.leftTemp
        let rightTempDisplay = isPanelSwapped ? recognizer.leftTemp  : recognizer.rightTemp
        let leftTarget  = isPanelSwapped ? rightTargetLanguage : leftTargetLanguage
        let rightTarget = isPanelSwapped ? leftTargetLanguage  : rightTargetLanguage
            let zhKo = L10n.string("中文 / 한국어")
            let enJa = L10n.string("English / 日本語")

        // Use the actual available area to decide orientation: in landscape
        // (width > height) place panels left/right on both iPhone and iPad;
        // in portrait keep them stacked top/bottom. This is more robust than
        // size classes, since iPad reports `.regular` for both orientations.
        GeometryReader { proxy in
            let isLandscape = proxy.size.width > proxy.size.height
            Group {
                if isLandscape {
                    HStack(spacing: 0) {
                        panelView(
                                      title: "\(zhKo) → \(leftTarget.displayName)",
                            entries: leftDisplay,
                            tempLine: leftTempDisplay,
                            scrollID: "leftBottom"
                        )
                        Divider()
                        panelView(
                                      title: "\(enJa) → \(rightTarget.displayName)",
                            entries: rightDisplay,
                            tempLine: rightTempDisplay,
                            scrollID: "rightBottom"
                        )
                    }
                } else {
                    VStack(spacing: 0) {
                        panelView(
                                      title: "\(zhKo) → \(leftTarget.displayName)",
                            entries: leftDisplay,
                            tempLine: leftTempDisplay,
                            scrollID: "leftBottom"
                        )
                        Divider()
                        panelView(
                                      title: "\(enJa) → \(rightTarget.displayName)",
                            entries: rightDisplay,
                            tempLine: rightTempDisplay,
                            scrollID: "rightBottom"
                        )
                    }
                }
            }
            .frame(width: proxy.size.width, height: proxy.size.height)
        }
    }

    private func panelView(
        title: String,
        entries: [BidiEntry],
        tempLine: String,
        scrollID: String
    ) -> some View {
        VStack(spacing: 0) {
            HStack {
                Text(title)
                    .font(.system(size: 13, weight: .semibold))
                    .foregroundColor(.secondary)
                Spacer()
            }
            .padding(.horizontal, 12)
            .frame(height: 32)
            .background(Color(.secondarySystemBackground))

            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 12) {
                        if entries.isEmpty && tempLine.isEmpty {
                            Text("（按下「開始」後，此處會顯示原文與翻譯）")
                                .font(.system(size: 13))
                                .foregroundColor(.secondary)
                                .padding(.top, 40)
                                .frame(maxWidth: .infinity, alignment: .center)
                        } else {
                            ForEach(entries) { entry in
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack(alignment: .firstTextBaseline, spacing: 6) {
                                        Text(entry.sourceLanguage.displayTag)
                                            .font(.system(size: 10, weight: .semibold))
                                            .padding(.horizontal, 5).padding(.vertical, 1)
                                            .background(Color.accentColor.opacity(0.15))
                                            .foregroundColor(.accentColor)
                                            .clipShape(Capsule())
                                        Text(entry.source)
                                            .font(.system(size: contentFontSize, weight: .semibold))
                                            .foregroundColor(.primary)
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                    }
                                    if let t = entry.translation, !t.isEmpty {
                                        Text(t)
                                            .font(.system(size: max(11, contentFontSize - 1)))
                                            .foregroundColor(.secondary)
                                            .frame(maxWidth: .infinity, alignment: .leading)
                                    } else if entry.translation == nil {
                                        Text("翻譯中…")
                                            .font(.system(size: max(10, contentFontSize - 2)))
                                            .foregroundColor(Color.secondary.opacity(0.6))
                                    }
                                }
                                .frame(maxWidth: .infinity, alignment: .leading)
                            }
                            if !tempLine.isEmpty {
                                Text(tempLine)
                                    .font(.system(size: contentFontSize))
                                    .foregroundColor(.secondary)
                                    .frame(maxWidth: .infinity, alignment: .leading)
                            }
                        }
                        Color.clear.frame(height: 1).id(scrollID)
                    }
                    .padding(12)
                }
                .onChange(of: entries.count) { _ in
                    withAnimation { proxy.scrollTo(scrollID, anchor: .bottom) }
                }
                .onChange(of: tempLine) { _ in
                    withAnimation { proxy.scrollTo(scrollID, anchor: .bottom) }
                }
            }
            .background(Color(.systemBackground))
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    // MARK: - Control bar

    private var controlBar: some View {
        HStack(spacing: 12) {
            Button {
                if recognizer.isRecording {
                    recognizer.stop()
                } else {
                    recognizer.start { msg in
                        if ASRUsagePolicy.isTimeLimitMessage(msg) {
                            timeLimitAlertMessage = msg
                        } else {
                            translationError = msg
                            showTranslationError = true
                        }
                    }
                }
            } label: {
                        Label(recognizer.isRecording ? L10n.string("停止") : L10n.string("開始"),
                      systemImage: recognizer.isRecording ? "stop.circle.fill" : "mic.circle.fill")
                    .font(.system(size: 16, weight: .semibold))
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 10)
            }
            .buttonStyle(.borderedProminent)
            .tint(recognizer.isRecording ? .red : .accentColor)

            Button {
                prepareConversationExport()
            } label: {
                Image(systemName: "square.and.arrow.down")
                    .frame(width: 44)
                    .padding(.vertical, 10)
            }
            .buttonStyle(.bordered)
            .disabled(!hasConversationContent)
            .accessibilityLabel("儲存對話紀錄")

            Button {
                clearAll()
            } label: {
                Label("清除", systemImage: "trash")
                    .frame(width: 88)
                    .padding(.vertical, 10)
            }
            .buttonStyle(.bordered)
            .disabled(!hasConversationContent)
        }
        .padding(16)
    }

    // MARK: - Settings sheet

    private var settingsSheet: some View {
        if #available(iOS 18.0, *) {
            #if canImport(Translation)
            AnyView(BiDiTranslationSettingsSheetWithDownload(
                isPanelSwapped: $isPanelSwapped,
                leftTargetLanguage: $leftTargetLanguage,
                rightTargetLanguage: $rightTargetLanguage,
                showSettings: $showSettings
            ))
            #else
            AnyView(BiDiTranslationSettingsSheetFallback(
                isPanelSwapped: $isPanelSwapped,
                leftTargetLanguage: $leftTargetLanguage,
                rightTargetLanguage: $rightTargetLanguage,
                showSettings: $showSettings
            ))
            #endif
        } else {
            AnyView(BiDiTranslationSettingsSheetFallback(
                isPanelSwapped: $isPanelSwapped,
                leftTargetLanguage: $leftTargetLanguage,
                rightTargetLanguage: $rightTargetLanguage,
                showSettings: $showSettings
            ))
        }
    }

    // MARK: - Finalized segment handling

    private func handleFinalizedSegments() {
        // Drain finalized segments emitted by the recognizer; for each,
        // split the text into language-homogeneous chunks (any run shorter
        // than `minChunkLength` is fused into a neighbour) and append each
        // chunk to whichever panel matches its language. Translation is
        // queued per-chunk so a wrong-language preamble doesn't poison the
        // translated text.
        let drained = recognizer.takeFinalizedSegments()
        for seg in drained {
            let chunks = splitTextByLanguage(seg.text, fallback: seg.language)
            for chunk in chunks {
                let entry = BidiEntry(
                    id: UUID(),
                    source: chunk.text,
                    translation: nil,
                    sourceLanguage: chunk.language
                )
                switch chunk.language.panelSide {
                case .left:  leftEntries.append(entry)
                case .right: rightEntries.append(entry)
                }
                enqueueTranslation(for: entry)
            }
        }
    }

    private func enqueueTranslation(for entry: BidiEntry) {
        let target: TranslationLanguage = entry.sourceLanguage.panelSide == .left
            ? leftTargetLanguage : rightTargetLanguage
        if target.matches(entry.sourceLanguage) {
            // Echo: source language == target language, no translation needed.
            applyTranslation(id: entry.id, side: entry.sourceLanguage.panelSide,
                             text: entry.source)
            return
        }
        pending.append(PendingTranslation(
            id: entry.id,
            text: entry.source,
            source: entry.sourceLanguage,
            target: target,
            side: entry.sourceLanguage.panelSide
        ))
    }

    private func applyTranslation(id: UUID, side: PanelSide, text: String) {
        switch side {
        case .left:
            if let i = leftEntries.firstIndex(where: { $0.id == id }) {
                leftEntries[i].translation = text
            }
        case .right:
            if let i = rightEntries.firstIndex(where: { $0.id == id }) {
                rightEntries[i].translation = text
            }
        }
    }

    // MARK: - Export

    private func exportSection(title: String, entries: [BidiEntry]) -> String {
        var lines = [title]
        if entries.isEmpty {
              lines.append(L10n.string("（無內容）"))
        } else {
            for (index, entry) in entries.enumerated() {
                lines.append("\(index + 1). [\(entry.sourceLanguage.displayName)] \(entry.source)")
                if let translation = entry.translation?.trimmingCharacters(in: .whitespacesAndNewlines), !translation.isEmpty {
                              lines.append("   " + L10n.format("翻譯：%@", translation))
                } else {
                              lines.append("   " + L10n.string("翻譯：（尚未完成）"))
                }
            }
        }
        return lines.joined(separator: "\n")
    }

    private func prepareConversationExport() {
        guard hasConversationContent else { return }
        let text = conversationExportText
        guard !text.isEmpty else { return }
        let filename = defaultExportFilename()
        pendingTextExport = PendingBiDiTextExport(text: text, filename: filename)
        textExportDocument = BiDiTextExportDocument(text: text)
        textExportFilename = filename
        DispatchQueue.main.async {
            showingTextExporter = true
        }
    }

    private func handleTextExport(_ result: Result<URL, Error>) {
        guard let export = pendingTextExport else { return }
        switch result {
        case .success(let url):
            savedConversationExportText = export.text
            recordGeneratedFile(url: url)
        case .failure(let error):
            let nsError = error as NSError
            if nsError.domain != NSCocoaErrorDomain || nsError.code != NSUserCancelledError {
                exportErrorMessage = error.localizedDescription
            }
        }
        pendingTextExport = nil
    }

    private func recordGeneratedFile(url: URL) {
        let file = ActivityGeneratedFile(
            kind: .translation,
            fileName: url.lastPathComponent,
            url: url
        )
        generatedFiles.removeAll { $0.kind == file.kind && $0.urlString == file.urlString }
        generatedFiles.append(file)
        if let activityID = currentActivityID {
            activityManager.addGeneratedFile(file, to: activityID)
        }
    }

    private func handleBackTapped() {
        requestLeave {
            dismiss()
        }
    }

    private func requestLeave(perform leave: @escaping () -> Void) {
        pendingLeaveAction = leave
        if hasUnsavedConversationExport {
            showingUnsavedLeaveConfirmation = true
        } else {
            stopRecognitionAndLeave()
        }
    }

    private func stopRecognitionAndLeave() {
        recognizer.stop()
        completeLeave()
    }

    private func completeLeave() {
        if let pendingLeaveAction {
            self.pendingLeaveAction = nil
            pendingLeaveAction()
        } else {
            dismiss()
        }
    }

    // MARK: - Save activity

    private func saveActivity(start: Date) {
        let preview = (leftEntries + rightEntries)
            .map { $0.source }
            .joined(separator: " | ")
        guard !preview.isEmpty else { return }
        let item = ActivityItem(
            type: .conversationTranslation,
              title: L10n.format("對話翻譯 — %@", formatted(start)),
            subtitle: "\(leftTargetLanguage.displayName) ↔ \(rightTargetLanguage.displayName)",
            createdAt: start,
            durationSeconds: Date().timeIntervalSince(start),
            generatedFiles: generatedFiles
        )
        currentActivityID = activityManager.add(item)
    }

    private func formatted(_ date: Date) -> String {
        let f = DateFormatter()
        f.dateFormat = "MM/dd HH:mm"
        return f.string(from: date)
    }

    private func defaultExportFilename() -> String {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        let stamp = formatter.string(from: sessionStart ?? Date())
        return "bidi-\(stamp)-conversation.txt"
    }

    private func presentTimeLimitAlertIfNeeded(_ message: String?) {
        guard ASRUsagePolicy.isTimeLimitMessage(message) else { return }
        timeLimitAlertMessage = message
    }

    private func clearAll() {
        leftEntries.removeAll()
        rightEntries.removeAll()
        pending.removeAll()
        timeLimitAlertMessage = nil
        savedConversationExportText = ""
        currentActivityID = nil
        generatedFiles = []
    }
}

// MARK: - BiDi settings sheet wrappers

private struct BiDiTranslationSettingsSheetFallback: View {
    @Binding var isPanelSwapped: Bool
    @Binding var leftTargetLanguage: BiDiRealtimeView.TranslationLanguage
    @Binding var rightTargetLanguage: BiDiRealtimeView.TranslationLanguage
    @Binding var showSettings: Bool

    var body: some View {
        NavigationView {
            Form {
                commonLayoutSections
                Section {
                    Label(L10n.string("Apple Translation 需要 iOS 18 或以上版本。"),
                          systemImage: "exclamationmark.triangle")
                        .font(.footnote)
                        .foregroundColor(.orange)
                } header: {
                    Text(L10n.string("OS 翻譯語言下載"))
                } footer: {
                    Text(L10n.string("請先設定左右面板的目標語言。若需要的語言尚未下載，請開啟 Apple「翻譯」App，點選上方任一語言，進入「可離線使用的語言」/「已下載語言」，分別下載原文與目標語言。部分 iOS 版本也可在「設定 ▸ App ▸ 翻譯 ▸ 已下載語言」管理。"))
                }
            }
            .navigationTitle("對話翻譯設定")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("完成") { showSettings = false }
                }
            }
        }
    }

    @ViewBuilder
    private var commonLayoutSections: some View {
        Section {
            Toggle("交換左右面板", isOn: $isPanelSwapped)
        } header: {
            Text("版面")
        } footer: {
            Text("交換後左欄會顯示日語/英語，右欄會顯示中文/韓文。")
        }

        Section("左側翻譯目標 (中文 / 한국어)") {
            Picker("目標語言",
                   selection: isPanelSwapped ? $rightTargetLanguage : $leftTargetLanguage) {
                ForEach(BiDiRealtimeView.TranslationLanguage.allCases) { lang in
                    Text(lang.displayName).tag(lang)
                }
            }
            .font(.system(size: 13))
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
        }

        Section("右側翻譯目標 (English / 日本語)") {
            Picker("目標語言",
                   selection: isPanelSwapped ? $leftTargetLanguage : $rightTargetLanguage) {
                ForEach(BiDiRealtimeView.TranslationLanguage.allCases) { lang in
                    Text(lang.displayName).tag(lang)
                }
            }
            .font(.system(size: 13))
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
        }
    }
}

#if canImport(Translation)
@available(iOS 18.0, *)
private struct BiDiTranslationSettingsSheetWithDownload: View {
    @Binding var isPanelSwapped: Bool
    @Binding var leftTargetLanguage: BiDiRealtimeView.TranslationLanguage
    @Binding var rightTargetLanguage: BiDiRealtimeView.TranslationLanguage
    @Binding var showSettings: Bool

    var body: some View {
        NavigationView {
            Form {
                commonLayoutSections
                Section {
                    BiDiTranslationDownloadPanel(
                        title: L10n.string("左側面板"),
                        sourceCandidates: isPanelSwapped ? [.en, .ja] : [.zh, .ko],
                        targetLanguage: isPanelSwapped ? $rightTargetLanguage : $leftTargetLanguage
                    )
                    BiDiTranslationDownloadPanel(
                        title: L10n.string("右側面板"),
                        sourceCandidates: isPanelSwapped ? [.zh, .ko] : [.en, .ja],
                        targetLanguage: isPanelSwapped ? $leftTargetLanguage : $rightTargetLanguage
                    )
                } header: {
                    Text(L10n.string("OS 翻譯語言下載"))
                } footer: {
                    Text(L10n.string("請先設定左右面板的目標語言。若需要的語言尚未下載，請開啟 Apple「翻譯」App，點選上方任一語言，進入「可離線使用的語言」/「已下載語言」，分別下載原文與目標語言。部分 iOS 版本也可在「設定 ▸ App ▸ 翻譯 ▸ 已下載語言」管理。"))
                }
            }
            .navigationTitle("對話翻譯設定")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button("完成") { showSettings = false }
                }
            }
        }
    }

    @ViewBuilder
    private var commonLayoutSections: some View {
        Section {
            Toggle("交換左右面板", isOn: $isPanelSwapped)
        } header: {
            Text("版面")
        } footer: {
            Text("交換後左欄會顯示日語/英語，右欄會顯示中文/韓文。")
        }

        Section("左側翻譯目標 (中文 / 한국어)") {
            Picker("目標語言",
                   selection: isPanelSwapped ? $rightTargetLanguage : $leftTargetLanguage) {
                ForEach(BiDiRealtimeView.TranslationLanguage.allCases) { lang in
                    Text(lang.displayName).tag(lang)
                }
            }
            .font(.system(size: 13))
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
        }

        Section("右側翻譯目標 (English / 日本語)") {
            Picker("目標語言",
                   selection: isPanelSwapped ? $leftTargetLanguage : $rightTargetLanguage) {
                ForEach(BiDiRealtimeView.TranslationLanguage.allCases) { lang in
                    Text(lang.displayName).tag(lang)
                }
            }
            .font(.system(size: 13))
            .lineLimit(1)
            .fixedSize(horizontal: true, vertical: false)
        }
    }
}
#endif

// MARK: - BiDi translation setup / OS model download

#if canImport(Translation)
@available(iOS 18.0, *)
private struct BiDiTranslationDownloadPanel: View {
    private enum ModelAvailabilityState {
        case unknown
        case checking
        case installed
        case needsDownload
        case unsupported
    }

    let title: String
    let sourceCandidates: [BiDiRealtimeView.ASRLanguage]
    @Binding var targetLanguage: BiDiRealtimeView.TranslationLanguage

    @State private var sourceLanguage: BiDiRealtimeView.ASRLanguage = .zh
    @State private var statusMessage: String?
    @State private var statusIsError = false
    @State private var availabilityState: ModelAvailabilityState = .unknown

    private var availableSourceLanguages: [BiDiRealtimeView.ASRLanguage] {
        sourceCandidates.filter { !targetLanguage.matches($0) }
    }

    private var normalizedSourceLanguage: BiDiRealtimeView.ASRLanguage? {
        if availableSourceLanguages.contains(sourceLanguage) {
            return sourceLanguage
        }
        return availableSourceLanguages.first
    }

    private var sourceLanguagePickerSelection: Binding<BiDiRealtimeView.ASRLanguage> {
        Binding(
            get: { normalizedSourceLanguage ?? sourceLanguage },
            set: { sourceLanguage = $0 }
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text(title)
                .font(.subheadline.weight(.semibold))

            if !availableSourceLanguages.isEmpty {
                Picker(L10n.string("原文語言"), selection: sourceLanguagePickerSelection) {
                    ForEach(availableSourceLanguages, id: \.rawValue) { language in
                        Text(language.displayName).tag(language)
                    }
                }
            }

            availabilityActionView

            if let statusMessage {
                Label(statusMessage, systemImage: statusIsError ? "exclamationmark.triangle" : "checkmark.circle")
                    .font(.footnote)
                    .foregroundColor(statusIsError ? .orange : .green)
                    .fixedSize(horizontal: false, vertical: true)
            } else if availableSourceLanguages.isEmpty {
                Text(L10n.string("目前目標語言與此面板的原文語言相同，不需要下載翻譯模型。"))
                    .font(.footnote)
                    .foregroundColor(.secondary)
                    .fixedSize(horizontal: false, vertical: true)
            }

            if let source = normalizedSourceLanguage {
                Text(L10n.format("目前語言對：%@ → %@", source.displayName, targetLanguage.displayName))
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
        }
        .padding(.vertical, 4)
        .onAppear {
            normalizeSourceIfNeeded()
            refreshAvailability()
        }
        .onChange(of: sourceLanguage) { _ in
            resetAvailabilityStatus()
            refreshAvailability()
        }
        .onChange(of: targetLanguage) { _ in
            normalizeSourceIfNeeded()
            resetAvailabilityStatus()
            refreshAvailability()
        }
        .onChange(of: sourceCandidates) { _ in
            normalizeSourceIfNeeded()
            resetAvailabilityStatus()
            refreshAvailability()
        }
    }

    @ViewBuilder
    private var availabilityActionView: some View {
        switch availabilityState {
        case .checking:
            HStack {
                ProgressView().controlSize(.small)
                Text(L10n.string("檢查翻譯模型狀態…"))
            }
            .font(.footnote)
            .foregroundColor(.secondary)
        case .installed:
            Label(L10n.string("翻譯模型已下載，可直接使用。"), systemImage: "checkmark.circle.fill")
                .font(.footnote)
                .foregroundColor(.green)
        case .unsupported:
            EmptyView()
        case .needsDownload:
            Text(L10n.string("請手動下載翻譯模型"))
                .font(.footnote.weight(.semibold))
                .foregroundColor(.red)
        case .unknown:
            EmptyView()
        }
    }

    private func normalizeSourceIfNeeded() {
        guard !availableSourceLanguages.contains(sourceLanguage),
              let fallback = availableSourceLanguages.first else { return }
        sourceLanguage = fallback
    }

    private func resetAvailabilityStatus() {
        availabilityState = .unknown
        statusMessage = nil
        statusIsError = false
    }

    private func refreshAvailability() {
        guard let source = normalizedSourceLanguage else {
            logTranslationSetupStep(L10n.string("此面板目前沒有需要翻譯的語言對。"))
            return
        }
        let target = targetLanguage
        availabilityState = .checking
        logTranslationSetupStep(L10n.format("開始檢查 %@ → %@ 的模型狀態。", source.displayName, target.displayName))
        Task { @MainActor in
            let status = await LanguageAvailability().status(from: source.appleLocale, to: target.appleLocale)
            guard normalizedSourceLanguage == source, targetLanguage == target else {
                logTranslationSetupStep(L10n.string("語言對已變更，忽略舊的模型狀態結果。"))
                return
            }
            switch status {
            case .installed:
                availabilityState = .installed
                statusMessage = L10n.format("%@ → %@ 已下載，可直接使用。", source.displayName, target.displayName)
                statusIsError = false
                logTranslationSetupStep(L10n.string("檢查結果：模型已下載。"))
            case .supported:
                availabilityState = .needsDownload
                statusMessage = L10n.format("%@ → %@ 尚未下載。", source.displayName, target.displayName)
                statusIsError = true
                logTranslationSetupStep(L10n.string("檢查結果：支援此語言對，但尚未下載。"))
            case .unsupported:
                availabilityState = .unsupported
                statusMessage = L10n.format("%@ → %@ 目前不支援 OS 翻譯。", source.displayName, target.displayName)
                statusIsError = true
                logTranslationSetupStep(L10n.string("檢查結果：系統不支援此語言對。"))
            @unknown default:
                availabilityState = .unknown
                statusMessage = L10n.string("無法確認翻譯模型狀態。")
                statusIsError = true
                logTranslationSetupStep(L10n.string("檢查結果：收到未知狀態。"))
            }
        }
    }

    private func logTranslationSetupStep(_ message: String) {
        print("[SecureTalk][BiDiTranslationSetup][\(title)] \(message)")
    }
}
#endif

// MARK: - Translation task modifier

/// Drives Apple's Translation framework on iOS 18+. Translates each
/// pending request as a standalone `TranslationSession` (created via the
/// `installedSource:target:` initializer). This avoids the
/// `.translationTask(configuration:)` re-fire problem where the SwiftUI
/// body never re-runs for a second utterance with the same language pair,
/// and lets us preflight model availability via `LanguageAvailability` so
/// we don't hit translationd while the on-device model is missing.
private struct BiDiTranslationTaskModifier: ViewModifier {
    @Binding var pending: [BiDiRealtimeView.PendingTranslation]
    let onTranslated: (UUID, BiDiRealtimeView.PanelSide, String) -> Void

    func body(content: Content) -> some View {
        #if canImport(Translation)
        if #available(iOS 26.0, *) {
            content.modifier(BiDiTranslationTaskModifierImpl(
                pending: $pending,
                onTranslated: onTranslated
            ))
        } else {
            content
        }
        #else
        content
        #endif
    }
}

#if canImport(Translation)
@available(iOS 26.0, *)
private struct BiDiTranslationTaskModifierImpl: ViewModifier {
    @Binding var pending: [BiDiRealtimeView.PendingTranslation]
    let onTranslated: (UUID, BiDiRealtimeView.PanelSide, String) -> Void

    /// IDs already dispatched (or in-flight) so onChange(of: pending) doesn't
    /// re-translate the same item if SwiftUI re-emits the array.
    @State private var inFlight: Set<UUID> = []

    func body(content: Content) -> some View {
        content
            .onChange(of: pending) { _ in drainPending() }
            .onAppear { drainPending() }
    }

    private func drainPending() {
        for req in pending where !inFlight.contains(req.id) {
            inFlight.insert(req.id)
            translate(req)
        }
    }

    private func translate(_ req: BiDiRealtimeView.PendingTranslation) {
        let source = locale(for: req.source)
        let target = locale(for: req.target)
        Task { @MainActor in
            // Always clear bookkeeping for this request before returning,
            // whether translation succeeded, failed, or the model is missing.
            defer {
                pending.removeAll { $0.id == req.id }
                inFlight.remove(req.id)
            }
            do {
                let availability = LanguageAvailability()
                let status = await availability.status(from: source, to: target)
                guard status == .installed else {
                    onTranslated(req.id, req.side,
                                 L10n.string("⚠️ 翻譯模型未安裝。請開啟 Apple「翻譯」App，點選上方任一語言，進入「可離線使用的語言」/「已下載語言」，下載原文與目標語言。"))
                    return
                }
                // Use a fresh session per utterance. Reusing one session
                // across utterances surfaces the
                // "Connection to translationd was interrupted" / Code=4097
                // failure stickiness whenever translationd has crashed
                // (very common on iOS Simulator and on first run before
                // the model is fully resident).
                let session = TranslationSession(
                    installedSource: source, target: target)
                let response = try await session.translate(req.text)
                onTranslated(req.id, req.side, response.targetText)
            } catch {
                onTranslated(req.id, req.side,
                             "❌ \(error.localizedDescription)")
            }
        }
    }

    private func locale(for asr: BiDiRealtimeView.ASRLanguage) -> Locale.Language {
        asr.appleLocale
    }

    private func locale(for tl: BiDiRealtimeView.TranslationLanguage) -> Locale.Language {
        tl.appleLocale
    }
}
#endif

// MARK: - Recognizer (AVAudioEngine + Silero VAD + SenseVoice, simulate-streaming)

/// Reference-typed one-shot flag used by the AVAudioConverter input callback
/// (mirrors the helper in `SenseVoiceStreamingViewModel`). The
/// `AVAudioConverterInputBlock` is `@Sendable` and so cannot capture a
/// mutable local `var`; mutating through a class instance is the
/// idiomatic Swift 6-safe alternative.
private final class BidiOneShotInputFlag: @unchecked Sendable {
    var hasMore: Bool = true
}

/// Drives the BiDi pipeline: mic → 16 kHz mono → Silero VAD + SenseVoice
/// (auto-language). Emits two streams to the SwiftUI view:
///
///   - **Partial** (transition) text via `leftTemp` / `rightTemp`. We tail-
///     decode just the last `partialTailSeconds` of audio every
///     `partialDecodeInterval` (or longer if the previous partial was slow),
///     so cost stays bounded and roughly matches the per-segment final
///     decode budget. The detected `result.lang` chooses which side temp
///     line is updated; the other side is cleared so only one panel shows
///     the transition.
///   - **Final** segments via `pendingFinalized` / `lastFinalized`. Each
///     finalized VAD segment is decoded once with SenseVoice and pushed
///     with its language tag for the view to translate.
///
/// All recognizer/VAD/buffer mutations run on `asrQueue`; UI-bound
/// `@Published` properties are written on main via `DispatchQueue.main.async`.
final class BiDiRealtimeRecognizer: ObservableObject {

    // MARK: - Published (UI) state

    /// `true` while the audio engine is running.
    @Published private(set) var isRecording: Bool = false
    /// Mirrors Silero VAD's `isSpeechDetected` for a live indicator.
    @Published private(set) var isSpeechDetected: Bool = false
    /// In-flight transition text shown beneath the finalized entries.
    @Published private(set) var leftTemp: String = ""
    @Published private(set) var rightTemp: String = ""
    /// Bumped whenever a new finalized segment is queued; the view watches
    /// this and drains via `takeFinalizedSegments`.
    @Published private(set) var lastFinalized: Int = 0
    @Published private(set) var errorMessage: String?

    struct FinalizedSegment {
        let text: String
        let language: BiDiRealtimeView.ASRLanguage
    }

    // MARK: - Recognizer state (touched on `asrQueue`)

    private var audioEngine: AVAudioEngine?
    private var asrRecognizer: SherpaOnnxOfflineRecognizer?
    private var vad: SherpaOnnxVoiceActivityDetectorWrapper?

    private var audioBuffer: [Float] = []
    private var vadOffset: Int = 0
    private var speechStarted: Bool = false
    private var lastDecodeTime: CFAbsoluteTime = 0
    private var lastPartialDecodeCost: CFAbsoluteTime = 0
    private var lastPartialText: String = ""
    private var lastPartialSide: BiDiRealtimeView.PanelSide?
    private var nonMK21RealtimeInputSamples: Int64 = 0
    private var realtimeLimitStopPending: Bool = false
    private var runtimeErrorHandler: ((String) -> Void)?

    /// Final segments awaiting drain by the view (read on main).
    private var pendingFinalized: [FinalizedSegment] = []
    private let pendingLock = NSLock()

    // MARK: - Tunables

    private let asrSampleRate: Int = 16000
    private let vadWindowSize: Int = 512
    /// Minimum gap between partial (tail-decode) updates. Higher values
    /// reduce CPU + UI churn at the cost of a slower transition refresh.
    private let partialDecodeInterval: CFAbsoluteTime = 0.4
    /// Length (s) of the trailing window decoded for each partial. Bounds
    /// partial latency to a constant cost regardless of utterance length.
    private let partialTailSeconds: Double = 3.0
    /// Hard fallback for very long utterances (with tail-decode this rarely
    /// fires; VAD finalize normally happens earlier).
    private let partialDecodeMaxSeconds: Double = 30.0
    /// While we haven't seen speech yet, retain at most this many VAD
    /// windows of pre-roll so the first partial has a bit of context.
    private let preRollWindows: Int = 10

    private let asrQueue = DispatchQueue(
        label: "com.k2fsa.sherpa-onnx.bidi-simulate-streaming",
        qos: .userInteractive
    )

    // MARK: - View-facing API

    /// Drain the queue of finalized segments. Called on main from the View.
    func takeFinalizedSegments() -> [FinalizedSegment] {
        pendingLock.lock()
        let out = pendingFinalized
        pendingFinalized.removeAll()
        pendingLock.unlock()
        return out
    }

    func start(onError: @escaping (String) -> Void) {
        guard !isRecording else { return }
        runtimeErrorHandler = onError
        errorMessage = nil
        // Move the entire start sequence onto `asrQueue`.
        // `AVAudioSession.setActive`, `AVAudioEngine.start`, and the heavy
        // `createSenseVoiceRecognizer()` model load can each take long
        // enough to trip iOS's "should not be called on the main thread"
        // warning — and worse, freeze the UI for a noticeable beat.
        asrQueue.async { [weak self] in
            guard let self = self else { return }

            do {
                try self.setupAudioSession()
            } catch {
                        let msg = L10n.format("無法啟用麥克風: %@", error.localizedDescription)
                DispatchQueue.main.async { onError(msg) }
                return
            }

            if self.asrRecognizer == nil {
                // language="" → SenseVoice auto-detects per segment and
                // exposes the result as `result.lang` (zh/en/ja/ko/yue).
                self.asrRecognizer = createSenseVoiceRecognizer()
            }
            if self.vad == nil {
                self.vad = createSileroVad(bufferSizeInSeconds: 30)
            }
            self.resetSimulateStreamingState()
            self.resetRealtimeInputLimitState()
            _ = MK21MicrophoneMonitor.shared.refresh(
                context: "bidi-realtime-start",
                prepareForInput: true
            )
            self.vad?.reset()

            let engine = AVAudioEngine()
            let input = engine.inputNode
            let bus = 0
            let inputFormat = input.outputFormat(forBus: bus)
            guard inputFormat.sampleRate > 0, inputFormat.channelCount > 0 else {
                DispatchQueue.main.async {
                              onError(L10n.string("無效的麥克風格式，請確認麥克風權限。"))
                }
                return
            }
            guard let outputFormat = AVAudioFormat(
                commonFormat: .pcmFormatFloat32,
                sampleRate: Double(self.asrSampleRate),
                channels: 1, interleaved: false),
                  let converter = AVAudioConverter(from: inputFormat, to: outputFormat)
            else {
                DispatchQueue.main.async {
                              onError(L10n.string("AVAudioConverter 初始化失敗"))
                }
                return
            }

            input.installTap(onBus: bus, bufferSize: 1024, format: inputFormat) {
                [weak self] buffer, _ in
                guard let self = self else { return }
                let flag = BidiOneShotInputFlag()
                let inputBlock: AVAudioConverterInputBlock = { _, outStatus in
                    if flag.hasMore {
                        flag.hasMore = false
                        outStatus.pointee = .haveData
                        return buffer
                    }
                    outStatus.pointee = .noDataNow
                    return nil
                }
                let cap = AVAudioFrameCount(outputFormat.sampleRate)
                    * buffer.frameLength
                    / AVAudioFrameCount(buffer.format.sampleRate)
                guard let converted = AVAudioPCMBuffer(
                    pcmFormat: outputFormat, frameCapacity: cap + 1024) else { return }
                var error: NSError?
                _ = converter.convert(to: converted, error: &error, withInputFrom: inputBlock)
                if error != nil { return }
                let frames = Int(converted.frameLength)
                guard let ch = converted.floatChannelData?[0], frames > 0 else { return }
                let samples = Array(UnsafeBufferPointer(start: ch, count: frames))
                self.asrQueue.async {
                    self.processSimulateStreaming(samples: samples)
                }
            }

            do {
                try engine.start()
            } catch {
                        let msg = L10n.format("audioEngine 無法啟動: %@", error.localizedDescription)
                DispatchQueue.main.async { onError(msg) }
                return
            }
            self.audioEngine = engine
            DispatchQueue.main.async { [weak self] in
                self?.isRecording = true
            }
        }
    }

    func stop() {
        guard isRecording else { return }
        // Optimistically flip the UI state on main; do the heavy
        // engine.stop / setActive(false) on the background queue so we
        // don't trip "should not be called on the main thread".
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            self.leftTemp = ""
            self.rightTemp = ""
            self.isSpeechDetected = false
            self.isRecording = false
        }

        asrQueue.async { [weak self] in
            guard let self = self else { return }

            if let engine = self.audioEngine {
                engine.inputNode.removeTap(onBus: 0)
                engine.stop()
                self.audioEngine = nil
            }

            // Flush any trailing speech: VAD may have a pending segment, and
            // even if not, the most recent partial is meaningful.
            self.vad?.flush()
            self.drainVadSegments()
            if self.speechStarted, !self.lastPartialText.isEmpty,
               let lang = self.lastPartialLanguage() {
                let normalized = Self.normalize(text: self.lastPartialText, language: lang)
                if !normalized.isEmpty {
                    self.pendingLock.lock()
                    self.pendingFinalized.append(FinalizedSegment(text: normalized, language: lang))
                    self.pendingLock.unlock()
                    DispatchQueue.main.async { [weak self] in
                        self?.lastFinalized &+= 1
                    }
                }
            }
            self.resetSimulateStreamingState()

            // Releasing the audio session also can block; keep it off main.
            try? AVAudioSession.sharedInstance().setActive(
                false, options: .notifyOthersOnDeactivation)
        }
    }

    // MARK: - Audio session

    /// Must be called off the main thread. `setActive(true)` is documented
    /// as potentially-blocking and iOS will log a warning when it is
    /// invoked on the main queue.
    private func setupAudioSession() throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playAndRecord, mode: .measurement,
                                options: [.defaultToSpeaker])
        try session.setActive(true)
    }

    // MARK: - Simulate-streaming (asrQueue)

    private func resetSimulateStreamingState() {
        audioBuffer.removeAll(keepingCapacity: true)
        vadOffset = 0
        speechStarted = false
        lastDecodeTime = 0
        lastPartialDecodeCost = 0
        lastPartialText = ""
        lastPartialSide = nil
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
        print("[MK21] BiDi realtime non-MK21 limit reached "
            + "samples=\(nonMK21RealtimeInputSamples) "
            + "limitSamples=\(ASRUsagePolicy.realtimeLimitSamples) "
            + "limitSeconds=\(ASRUsagePolicy.realtimeLimitSeconds)")
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            let message = ASRUsagePolicy.realtimeLimitMessage
            self.errorMessage = message
            self.runtimeErrorHandler?(message)
            self.stop()
        }
        return true
    }

    private func processSimulateStreaming(samples: [Float]) {
        guard let recognizer = asrRecognizer, let vad = vad else { return }
        if shouldStopForRealtimeInputLimit(acceptingSampleCount: samples.count) { return }
        audioBuffer.append(contentsOf: samples)

        // Feed VAD window-by-window so it can finalize segments accurately.
        while vadOffset + vadWindowSize <= audioBuffer.count {
            let chunk = Array(audioBuffer[vadOffset ..< vadOffset + vadWindowSize])
            vad.acceptWaveform(samples: chunk)
            vadOffset += vadWindowSize

            if !speechStarted, vad.isSpeechDetected() {
                speechStarted = true
                lastDecodeTime = CFAbsoluteTimeGetCurrent()
                publishSpeechDetected(true)
            }
        }

        // While silent, retain only a few windows of pre-roll so audioBuffer
        // doesn't grow without bound.
        if !speechStarted {
            let cap = preRollWindows * vadWindowSize
            if audioBuffer.count > cap {
                let drop = audioBuffer.count - cap
                audioBuffer.removeFirst(drop)
                vadOffset = max(0, vadOffset - drop)
            }
        }

        // Periodic partial (transition) decode.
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

                let raw = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
                if !raw.isEmpty, raw != lastPartialText {
                    let langStr = result.lang
                        .replacingOccurrences(of: "<|", with: "")
                        .replacingOccurrences(of: "|>", with: "")
                        .lowercased()
                    let language = BiDiRealtimeView.ASRLanguage(rawValue: langStr)
                        ?? Self.detectLanguageFromText(raw)
                    let normalized = Self.normalize(text: raw, language: language)
                    lastPartialText = raw
                    lastPartialSide = language.panelSide
                    publishPartial(side: language.panelSide, text: normalized)
                }
                lastDecodeTime = now
            } else if !withinPartialBudget, lastDecodeTime != .infinity {
                // Skipping partials; waiting for VAD to finalize.
                lastDecodeTime = .infinity
            }
        }

        drainVadSegments()
    }

    private func drainVadSegments() {
        guard let recognizer = asrRecognizer, let vad = vad else { return }
        var queuedAny = false
        while !vad.isEmpty() {
            let segment = vad.front()
            vad.pop()

            let result = recognizer.decode(samples: segment.samples)
            let raw = result.text.trimmingCharacters(in: .whitespacesAndNewlines)
            guard !raw.isEmpty else {
                resetUtteranceState()
                continue
            }
            let langStr = result.lang
                .replacingOccurrences(of: "<|", with: "")
                .replacingOccurrences(of: "|>", with: "")
                .lowercased()
            let language = BiDiRealtimeView.ASRLanguage(rawValue: langStr)
                ?? Self.detectLanguageFromText(raw)
            let normalized = Self.normalize(text: raw, language: language)

            pendingLock.lock()
            pendingFinalized.append(FinalizedSegment(text: normalized, language: language))
            pendingLock.unlock()
            queuedAny = true

            // Clear the temp line on the side we just finalized into; the
            // other side is left alone so cross-talk transitions aren't lost.
            publishPartial(side: language.panelSide, text: "")
            resetUtteranceState()
        }
        if queuedAny {
            DispatchQueue.main.async { [weak self] in
                self?.lastFinalized &+= 1
            }
        }
    }

    private func resetUtteranceState() {
        audioBuffer.removeAll(keepingCapacity: true)
        vadOffset = 0
        speechStarted = false
        lastPartialText = ""
        lastPartialSide = nil
        lastDecodeTime = 0
        lastPartialDecodeCost = 0
        publishSpeechDetected(false)
    }

    private func lastPartialLanguage() -> BiDiRealtimeView.ASRLanguage? {
        guard !lastPartialText.isEmpty else { return nil }
        return Self.detectLanguageFromText(lastPartialText)
    }

    // MARK: - Main-thread publishers

    private func publishSpeechDetected(_ detected: Bool) {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            if self.isSpeechDetected != detected {
                self.isSpeechDetected = detected
            }
        }
    }

    private func publishPartial(side: BiDiRealtimeView.PanelSide, text: String) {
        DispatchQueue.main.async { [weak self] in
            guard let self = self else { return }
            switch side {
            case .left:
                if self.leftTemp != text { self.leftTemp = text }
                // Clear the opposite side so two transitions don't fight.
                if !text.isEmpty, !self.rightTemp.isEmpty { self.rightTemp = "" }
            case .right:
                if self.rightTemp != text { self.rightTemp = text }
                if !text.isEmpty, !self.leftTemp.isEmpty { self.leftTemp = "" }
            }
        }
    }

    // MARK: - Language helpers

    private static func detectLanguageFromText(_ text: String) -> BiDiRealtimeView.ASRLanguage {
        let recognizer = NLLanguageRecognizer()
        recognizer.processString(text)
        switch recognizer.dominantLanguage {
        case .simplifiedChinese, .traditionalChinese: return .zh
        case .japanese: return .ja
        case .korean:   return .ko
        case .english:  return .en
        default:
            for scalar in text.unicodeScalars {
                switch scalar.value {
                case 0xAC00...0xD7AF: return .ko
                case 0x3040...0x30FF, 0x31F0...0x31FF: return .ja
                case 0x4E00...0x9FFF: return .zh
                default: continue
                }
            }
            return .en
        }
    }

    private static func normalize(text: String,
                                  language: BiDiRealtimeView.ASRLanguage) -> String {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return "" }
        switch language {
        case .zh, .yue:
            return trimmed.applyingTransform(StringTransform("Hans-Hant"), reverse: false) ?? trimmed
        default:
            return trimmed
        }
    }
}


// MARK: - File-scope language splitter (shared with SenseVoiceStreamingViewModel)

/// One language-homogeneous slice produced by `splitTextByLanguage`.
struct LanguageChunk {
    let language: BiDiRealtimeView.ASRLanguage
    let text: String
}

/// Minimum length (in characters) for a homogeneous-language run to be
/// emitted as its own chunk. Shorter runs are fused into the previous
/// chunk (or the next one if they appear at the very start) so stray
/// foreign words / single-character noise don't end up split off.
let minLanguageChunkLength: Int = 3

/// Walks `text` scalar-by-scalar, classifies each scalar by Unicode script,
/// then groups consecutive same-script characters into language chunks.
/// Whitespace / punctuation attaches to the current run rather than
/// splitting it. Han characters are ambiguous between Chinese, Cantonese
/// and Japanese, so they map back to whichever the recognizer's overall
/// `fallback` language was when applicable. Finally, any chunk shorter
/// than `minLanguageChunkLength` is fused into a neighbour and adjacent
/// chunks of the same language are merged.
///
/// Used by both `BiDiRealtimeView` (panel routing) and
/// `SenseVoiceStreamingViewModel` (multi-line sentence splitting in the
/// realtime ASR view).
func splitTextByLanguage(
    _ text: String,
    fallback: BiDiRealtimeView.ASRLanguage
) -> [LanguageChunk] {
    let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return [] }

    enum Script { case han, kana, hangul, latin, neutral }

    func script(for scalar: Unicode.Scalar) -> Script {
        if CharacterSet.whitespacesAndNewlines.contains(scalar) ||
            CharacterSet.punctuationCharacters.contains(scalar) {
            return .neutral
        }
        switch scalar.value {
        case 0xAC00...0xD7AF:
            return .hangul
        case 0x3040...0x309F, 0x30A0...0x30FF, 0x31F0...0x31FF:
            return .kana
        case 0x4E00...0x9FFF, 0x3400...0x4DBF, 0xF900...0xFAFF:
            return .han
        case 0x0030...0x0039,
             0x0041...0x005A,
             0x0061...0x007A,
             0x00C0...0x024F,
             0x1E00...0x1EFF:
            return .latin
        default:
            return .neutral
        }
    }

    func mapScript(_ s: Script) -> BiDiRealtimeView.ASRLanguage {
        switch s {
        case .han:
            // Han is shared between zh / yue / ja; honor the recognizer's
            // detected language for this segment when it disambiguates.
            if fallback == .ja { return .ja }
            if fallback == .yue { return .yue }
            return .zh
        case .kana:    return .ja
        case .hangul:  return .ko
        case .latin:   return .en
        case .neutral: return fallback
        }
    }

    // Pass 1: group by script, letting neutrals extend the current run.
    struct Run { var script: Script; var text: String }
    var runs: [Run] = []
    for scalar in trimmed.unicodeScalars {
        let s = script(for: scalar)
        if let last = runs.last {
            if s == .neutral || last.script == s {
                runs[runs.count - 1].text.unicodeScalars.append(scalar)
            } else {
                runs.append(Run(script: s, text: String(scalar)))
            }
        } else if s != .neutral {
            runs.append(Run(script: s, text: String(scalar)))
        }
    }

    // Pass 2: map script → language and coalesce same-language neighbours.
    var chunks: [LanguageChunk] = []
    for r in runs {
        let lang = mapScript(r.script)
        if let last = chunks.last, last.language == lang {
            chunks[chunks.count - 1] = LanguageChunk(
                language: lang, text: last.text + r.text)
        } else {
            chunks.append(LanguageChunk(language: lang, text: r.text))
        }
    }

    // Pass 3: fuse short runs into a neighbour, repeat until stable.
    var changed = true
    while changed, chunks.count > 1 {
        changed = false
        if let i = chunks.firstIndex(where: { $0.text.count < minLanguageChunkLength }) {
            if i == 0 {
                let next = chunks[1]
                chunks[1] = LanguageChunk(
                    language: next.language,
                    text: chunks[0].text + next.text)
                chunks.remove(at: 0)
            } else {
                let prev = chunks[i - 1]
                chunks[i - 1] = LanguageChunk(
                    language: prev.language,
                    text: prev.text + chunks[i].text)
                chunks.remove(at: i)
                let j = i - 1
                if j + 1 < chunks.count,
                   chunks[j].language == chunks[j + 1].language {
                    chunks[j] = LanguageChunk(
                        language: chunks[j].language,
                        text: chunks[j].text + chunks[j + 1].text)
                    chunks.remove(at: j + 1)
                }
            }
            changed = true
        }
    }

    return chunks
}

/// Parses SenseVoice's `result.lang` (e.g. "<|en|>") into our
/// `BiDiRealtimeView.ASRLanguage`. Falls back to script-based detection
/// from `text` when the tag is missing or unknown.
func parseSenseVoiceLanguage(
    tag: String,
    text: String
) -> BiDiRealtimeView.ASRLanguage {
    let cleaned = tag
        .replacingOccurrences(of: "<|", with: "")
        .replacingOccurrences(of: "|>", with: "")
        .lowercased()
    if let mapped = BiDiRealtimeView.ASRLanguage(rawValue: cleaned) {
        return mapped
    }
    // Script-based fallback (mirrors BiDiRealtimeRecognizer.detectLanguageFromText).
    for scalar in text.unicodeScalars {
        switch scalar.value {
        case 0xAC00...0xD7AF: return .ko
        case 0x3040...0x30FF, 0x31F0...0x31FF: return .ja
        case 0x4E00...0x9FFF: return .zh
        default: continue
        }
    }
    return .en
}
