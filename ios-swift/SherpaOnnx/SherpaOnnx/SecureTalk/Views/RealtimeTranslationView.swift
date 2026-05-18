//
//  RealtimeTranslationView.swift
//  SherpaOnnx (SecureTalk port — ios-swift target)
//
//  Adapted from SecureTalk macOS RealtimeView.swift (single-direction
//  realtime ASR + translation). Uses:
//    - SenseVoiceStreamingViewModel for local ASR + VAD.
//    - LanguageDetector (NLLanguageRecognizer + script heuristics) to
//      auto-detect the source language of each finalized sentence.
//    - Apple Translation framework (`Translation` / `.translationTask`)
//      for on-device translation. Available on iOS 18.0+ — on older OS
//      versions the translation pane shows an availability notice.
//
//  Layout adapts:
//    - regular width (iPad)  → side-by-side transcript / translation.
//    - compact width (iPhone) → stacked vertically.
//

import SwiftUI
import UIKit
import UniformTypeIdentifiers
#if canImport(Translation)
import Translation
#endif

private enum RealtimeResultMode: Hashable {
    case translation
    case summary
}

private func realtimeTranslationDebugLog(_ message: @autoclosure () -> String) {
    #if DEBUG
    print("[RealtimeTranslation] \(message())")
    #endif
}

private func realtimeTranslationPreview(_ text: String, limit: Int = 80) -> String {
    let clean = text
        .replacingOccurrences(of: "\n", with: " ")
        .trimmingCharacters(in: .whitespacesAndNewlines)
    if clean.count <= limit { return clean }
    return String(clean.prefix(limit)) + "…"
}

private enum RealtimeTextExportKind {
    case transcript
    case translation
    case summary
}

private struct PendingRealtimeTextExport {
    let kind: RealtimeTextExportKind
    let text: String
    let filename: String
}

private struct RealtimeTextExportDocument: FileDocument {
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

struct RealtimeTranslationView: View {
    @ObservedObject private var asr: SenseVoiceStreamingViewModel
    @ObservedObject private var summaryViewModel: SummaryViewModel
    @EnvironmentObject var activityManager: ActivityManager
    @EnvironmentObject var appSettings: AppSettings
    @EnvironmentObject private var leaveGuard: SecureTalkLeaveGuardStore
    @Environment(\.dismiss) private var dismiss
    @Environment(\.horizontalSizeClass) private var hSize

    @State private var leaveGuardRegistrationID = UUID()
    @State private var translationEnabled: Bool = true
    @State private var showingTranslationSetup = false
    @State private var resultMode: RealtimeResultMode = .translation
    @State private var sessionStart: Date?
    @State private var summaryLines: [OfflineTranscriptLine] = []
    @State private var summarySentenceCursor = 0
    @State private var translatedText = ""
    @State private var pendingTextExport: PendingRealtimeTextExport?
    @State private var textExportDocument = RealtimeTextExportDocument()
    @State private var textExportFilename = "realtime-export.txt"
    @State private var showingTextExporter = false
    @State private var exportErrorMessage: String?
    @State private var showingUnsavedLeaveConfirmation = false
    @State private var savedTranscriptText = ""
    @State private var savedTranslationText = ""
    @State private var savedSummaryText = ""
    @State private var currentActivityID: UUID?
    @State private var generatedFiles: [ActivityGeneratedFile] = []
    @State private var pendingLeaveAction: (() -> Void)?
    @State private var pulse = false
    @State private var timeLimitAlertMessage: String?

    init(asr: SenseVoiceStreamingViewModel,
         summaryViewModel: SummaryViewModel) {
        self.asr = asr
        self.summaryViewModel = summaryViewModel
    }

    private var showsSummaryPane: Bool {
        resultMode == .summary || !translationEnabled
    }

    private var showsTranslationPane: Bool {
        resultMode == .translation && translationEnabled
    }

    private var targetLanguage: TargetLanguage {
        appSettings.translationTargetLanguage
    }

    private var targetLanguageBinding: Binding<TargetLanguage> {
        Binding(
            get: { appSettings.translationTargetLanguage },
            set: { appSettings.translationTargetLanguage = $0 }
        )
    }

    private var transcriptExportText: String {
        asr.subtitles.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var translationExportText: String {
        translatedText.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var summaryExportText: String {
        summaryViewModel.summaryText.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private var activeResultExportText: String {
        showsSummaryPane ? summaryExportText : translationExportText
    }

    private var activeResultExportKind: RealtimeTextExportKind {
        showsSummaryPane ? .summary : .translation
    }

    private var hasUnsavedTranscript: Bool {
        !transcriptExportText.isEmpty && transcriptExportText != savedTranscriptText
    }

    private var hasUnsavedTranslation: Bool {
        !translationExportText.isEmpty && translationExportText != savedTranslationText
    }

    private var hasUnsavedSummary: Bool {
        !summaryExportText.isEmpty && summaryExportText != savedSummaryText
    }

    private var hasUnsavedExports: Bool {
        hasUnsavedTranscript || hasUnsavedTranslation || hasUnsavedSummary
    }

    private var unsavedLeaveMessage: String {
        var items: [String] = []
        if hasUnsavedTranscript { items.append(L10n.string("逐字稿")) }
        if hasUnsavedTranslation { items.append(L10n.string("翻譯")) }
        if hasUnsavedSummary { items.append(L10n.string("摘要")) }
        let itemText = items.joined(separator: "、")
        return L10n.format("你有尚未儲存的%@。離開前可先使用儲存圖示將檔案存到使用者儲存空間。", itemText)
    }

    var body: some View {
        VStack(spacing: 0) {
            controlBar
                .padding(.horizontal, 16)
                .padding(.vertical, 10)
            Divider()
            content
        }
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
        .onChange(of: translationEnabled) { enabled in
            realtimeTranslationDebugLog("translationEnabled changed -> \(enabled); current resultMode=\(resultMode)")
            if enabled {
                resultMode = .translation
            } else if resultMode == .translation {
                resultMode = .summary
            }
        }
        .onChange(of: asr.sentences.count) { _ in
            realtimeTranslationDebugLog("ASR finalized sentences count=\(asr.sentences.count), last=\"\(realtimeTranslationPreview(asr.sentences.last ?? ""))\"")
            syncSummaryLinesWithRealtimeTranscript()
        }
        .onChange(of: resultMode) { mode in
            realtimeTranslationDebugLog("resultMode changed -> \(mode); showsTranslationPane=\(showsTranslationPane)")
        }
        .onChange(of: appSettings.translationTargetLanguage) { language in
            realtimeTranslationDebugLog("targetLanguage changed -> \(language.displayName)")
        }
        .onChange(of: asr.errorMessage) { message in
            presentTimeLimitAlertIfNeeded(message)
        }
        .sheet(isPresented: $showingTranslationSetup) {
            RealtimeTranslationSetupSheet(
                targetLanguage: targetLanguageBinding,
                translationEnabled: $translationEnabled
            )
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
        .fileExporter(
            isPresented: $showingTextExporter,
            document: textExportDocument,
            contentType: .plainText,
            defaultFilename: textExportFilename
        ) { result in
            handleTextExport(result)
        }
        .alert("尚未儲存檔案", isPresented: $showingUnsavedLeaveConfirmation) {
            Button("留下", role: .cancel) { pendingLeaveAction = nil }
            Button("不儲存並離開", role: .destructive) {
                stopRealtimeWorkAndLeave()
            }
        } message: {
            Text(unsavedLeaveMessage)
        }
    }

    // MARK: - Control bar

    @ViewBuilder
    private var controlBar: some View {
        HStack(spacing: 12) {
            Button {
                if asr.status == .stop {
                    sessionStart = Date()
                    resetRealtimeSummary()
                    asr.start()
                } else {
                    asr.stop()
                    if let s = sessionStart { saveActivity(start: s) }
                }
            } label: {
                        Label(asr.status == .stop ? L10n.string("開始") : L10n.string("停止"),
                      systemImage: asr.status == .stop ? "mic.fill" : "stop.fill")
            }
            .buttonStyle(.borderedProminent)
            .disabled(!asr.isReady)

            Toggle("翻譯", isOn: $translationEnabled)
                .toggleStyle(.switch)
                .fixedSize()

            Button {
                showingTranslationSetup = true
            } label: {
                Label(targetLanguage.displayName, systemImage: "arrow.down.circle")
            }
            .buttonStyle(.bordered)
            .controlSize(.small)
            .disabled(!translationEnabled)
            .accessibilityLabel(L10n.string("翻譯語言設定"))

            Spacer()

            if let err = asr.errorMessage {
                Label(err, systemImage: "exclamationmark.triangle")
                    .font(.footnote).foregroundColor(.red).lineLimit(1)
            }
        }
    }

    // MARK: - Content (transcript + translation panes)

    @ViewBuilder
    private var content: some View {
        if hSize == .regular {
            HStack(spacing: 0) {
                transcriptPane
                Divider()
                resultPane
            }
        } else {
            VStack(spacing: 0) {
                transcriptPane
                Divider()
                resultPane
            }
        }
    }

    private var transcriptPane: some View {
        VStack(spacing: 0) {
            HStack {
                Label("逐字稿", systemImage: "text.alignleft")
                    .font(.system(size: 14, weight: .semibold))
                    .foregroundColor(.secondary)
                Spacer()
                if !transcriptExportText.isEmpty {
                    Button {
                        prepareTextExport(kind: .transcript, text: transcriptExportText)
                    } label: {
                        Image(systemName: "square.and.arrow.down").frame(width: 36, height: 30)
                    }
                    .buttonStyle(.bordered)
                    .accessibilityLabel("儲存逐字稿")
                }
            }
            .padding(.horizontal, 16)
            .padding(.vertical, 8)
            Divider()

            ScrollViewReader { proxy in
                ScrollView {
                    VStack(alignment: .leading, spacing: 4) {
                        if asr.subtitles.isEmpty {
                            placeholder("（按下「開始」開始辨識）", systemImage: "waveform")
                        } else {
                            Text(asr.subtitles)
                                .font(.system(size: 15))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                                .id("transcript-tail")
                        }
                    }
                    .padding(16)
                }
                .onChange(of: asr.subtitles) { _ in
                    withAnimation { proxy.scrollTo("transcript-tail", anchor: .bottom) }
                }
            }
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    @ViewBuilder
    private var resultPane: some View {
        VStack(spacing: 0) {
            resultModeHeader
            Divider()
            resultModeContent
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    @ViewBuilder
    private var resultModeHeader: some View {
        HStack(spacing: 12) {
            if translationEnabled {
                Picker("結果", selection: $resultMode) {
                    Text("翻譯").tag(RealtimeResultMode.translation)
                    Text("摘要").tag(RealtimeResultMode.summary)
                }
                .pickerStyle(.segmented)
                .frame(maxWidth: 280)
            } else {
                Label("AI 摘要", systemImage: "sparkles")
                    .font(.system(size: 15, weight: .semibold))
            }

            Spacer()

            if resultMode == .translation && translationEnabled {
                Text("→ \(targetLanguage.displayName)")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }

            if !activeResultExportText.isEmpty {
                Button {
                    prepareTextExport(kind: activeResultExportKind, text: activeResultExportText)
                } label: {
                    Image(systemName: "square.and.arrow.down").frame(width: 36, height: 30)
                }
                .buttonStyle(.bordered)
                          .accessibilityLabel(showsSummaryPane ? L10n.string("儲存摘要") : L10n.string("儲存翻譯"))
            }
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .onAppear {
            if !translationEnabled {
                resultMode = .summary
            }
        }
    }

    @ViewBuilder
    private var resultModeContent: some View {
        ZStack {
            translationPane
                .opacity(showsTranslationPane ? 1 : 0)
                .allowsHitTesting(showsTranslationPane)
                .accessibilityHidden(!showsTranslationPane)

            summaryPane
                .opacity(showsSummaryPane ? 1 : 0)
                .allowsHitTesting(showsSummaryPane)
                .accessibilityHidden(!showsSummaryPane)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
    }

    @ViewBuilder
    private var translationPane: some View {
        if !translationEnabled {
            placeholder("（翻譯已關閉）", systemImage: "character.bubble")
        } else if #available(iOS 18.0, *) {
            #if canImport(Translation)
            AppleTranslationPane(sentences: asr.sentences,
                                 targetLanguage: targetLanguage,
                                  onTranslatedTextChange: { output in
                                      realtimeTranslationDebugLog("parent received translatedText chars=\(output.count), lines=\(output.split(separator: "\n").count), preview=\"\(realtimeTranslationPreview(output))\"")
                                      translatedText = output
                                  })
            #else
            placeholder("此版本未包含 Translation 框架。",
                        systemImage: "exclamationmark.triangle")
            #endif
        } else {
            placeholder("Apple Translation 需要 iOS 18 或以上版本。",
                        systemImage: "exclamationmark.triangle")
        }
    }

    private var summaryPane: some View {
        SummaryStubInline(
            lines: summaryLines,
            viewModel: summaryViewModel,
            emptyTranscriptMessage: "開始即時辨識後，逐字稿會累積在這裡供摘要使用。",
            minimal: true
        )
    }

    private func placeholder(_ message: String, systemImage: String) -> some View {
        VStack(spacing: 8) {
            Image(systemName: systemImage)
                .font(.system(size: 28)).foregroundColor(.secondary)
          Text(L10n.string(message)).font(.system(size: 13)).foregroundColor(.secondary)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .padding(20)
    }

    private func saveActivity(start: Date) {
        let preview = String(asr.subtitles.prefix(120))
        guard !preview.isEmpty else { return }
        let item = ActivityItem(
            type: .realtimeTranscriptionAndTranslation,
              title: L10n.format("即時翻譯 — %@", formatted(start)),
            subtitle: "→ \(targetLanguage.displayName)",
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

    private func resetRealtimeSummary() {
        summaryLines = []
        summarySentenceCursor = 0
        translatedText = ""
        savedTranscriptText = ""
        savedTranslationText = ""
        savedSummaryText = ""
        currentActivityID = nil
        generatedFiles = []
        summaryViewModel.clear()
        if !translationEnabled {
            resultMode = .summary
        }
    }

    private func syncSummaryLinesWithRealtimeTranscript() {
        let sentences = asr.sentences
        if sentences.count < summarySentenceCursor {
            resetRealtimeSummary()
        }
        guard summarySentenceCursor < sentences.count else { return }

        let startIndex = summarySentenceCursor
        let newLines = (startIndex..<sentences.count).compactMap { index -> OfflineTranscriptLine? in
            let text = sentences[index].trimmingCharacters(in: .whitespacesAndNewlines)
            guard !text.isEmpty else { return nil }
            return OfflineTranscriptLine(
                startSeconds: Double(index),
                endSeconds: Double(index + 1),
                text: text
            )
        }
        summarySentenceCursor = sentences.count
        guard !newLines.isEmpty else { return }
        summaryLines.append(contentsOf: newLines)
    }

    private func prepareTextExport(kind: RealtimeTextExportKind, text: String) {
        let cleanText = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !cleanText.isEmpty else { return }
        let filename = defaultFilename(for: kind)
        pendingTextExport = PendingRealtimeTextExport(kind: kind, text: cleanText, filename: filename)
        textExportDocument = RealtimeTextExportDocument(text: cleanText)
        textExportFilename = filename
        DispatchQueue.main.async {
            showingTextExporter = true
        }
    }

    private func handleTextExport(_ result: Result<URL, Error>) {
        guard let export = pendingTextExport else { return }
        switch result {
        case .success(let url):
            switch export.kind {
            case .transcript:
                savedTranscriptText = export.text
            case .translation:
                savedTranslationText = export.text
            case .summary:
                savedSummaryText = export.text
            }
            recordGeneratedFile(for: export.kind, url: url)
        case .failure(let error):
            let nsError = error as NSError
            if nsError.domain != NSCocoaErrorDomain || nsError.code != NSUserCancelledError {
                exportErrorMessage = error.localizedDescription
            }
        }
        pendingTextExport = nil
    }

    private func handleBackTapped() {
        requestLeave {
            dismiss()
        }
    }

    private func requestLeave(perform leave: @escaping () -> Void) {
        pendingLeaveAction = leave
        if hasUnsavedExports {
            showingUnsavedLeaveConfirmation = true
        } else {
            stopRealtimeWorkAndLeave()
        }
    }

    private func stopRealtimeWorkAndLeave() {
        asr.stop()
        summaryViewModel.cancel()
        completeLeave()
    }

    private func presentTimeLimitAlertIfNeeded(_ message: String?) {
        guard ASRUsagePolicy.isTimeLimitMessage(message) else { return }
        timeLimitAlertMessage = message
    }

    private func completeLeave() {
        if let pendingLeaveAction {
            self.pendingLeaveAction = nil
            pendingLeaveAction()
        } else {
            dismiss()
        }
    }

    private func defaultFilename(for kind: RealtimeTextExportKind) -> String {
        let stamp = exportDateFormatter.string(from: sessionStart ?? Date())
        switch kind {
        case .transcript:
            return "realtime-\(stamp)-transcription.txt"
        case .translation:
            return "realtime-\(stamp)-translation.txt"
        case .summary:
            return "realtime-\(stamp)-summary.txt"
        }
    }

    private var exportDateFormatter: DateFormatter {
        let formatter = DateFormatter()
        formatter.dateFormat = "yyyyMMdd-HHmmss"
        return formatter
    }

    private func recordGeneratedFile(for kind: RealtimeTextExportKind, url: URL) {
        let fileKind: ActivityGeneratedFileKind
        switch kind {
        case .transcript:
            fileKind = .transcript
        case .translation:
            fileKind = .translation
        case .summary:
            fileKind = .summary
        }

        let file = ActivityGeneratedFile(
            kind: fileKind,
            fileName: url.lastPathComponent,
            url: url
        )
        generatedFiles.removeAll { $0.kind == file.kind && $0.urlString == file.urlString }
        generatedFiles.append(file)
        if let activityID = currentActivityID {
            activityManager.addGeneratedFile(file, to: activityID)
        }
    }
}

// MARK: - Realtime translation setup

private struct RealtimeTranslationSetupSheet: View {
    @Binding var targetLanguage: TargetLanguage
    @Binding var translationEnabled: Bool

    var body: some View {
        if #available(iOS 18.0, *) {
            #if canImport(Translation)
            RealtimeTranslationSetupSheetWithDownload(
                targetLanguage: $targetLanguage,
                translationEnabled: $translationEnabled
            )
            #else
            RealtimeTranslationSetupSheetFallback(
                targetLanguage: $targetLanguage,
                translationEnabled: $translationEnabled
            )
            #endif
        } else {
            RealtimeTranslationSetupSheetFallback(
                targetLanguage: $targetLanguage,
                translationEnabled: $translationEnabled
            )
        }
    }
}

private struct RealtimeTranslationSetupSheetFallback: View {
    @Environment(\.dismiss) private var dismiss

    @Binding var targetLanguage: TargetLanguage
    @Binding var translationEnabled: Bool

    var body: some View {
        NavigationView {
            Form {
                Section {
                    Toggle(L10n.string("啟用翻譯"), isOn: $translationEnabled)
                    Picker(L10n.string("目標語言"), selection: $targetLanguage) {
                        ForEach(TargetLanguage.allCases) { language in
                            Text(language.displayName).tag(language)
                        }
                    }
                } header: {
                    Text(L10n.string("即時 ASR 翻譯"))
                } footer: {
                    Text(L10n.string("此目標語言會套用到即時辨識翻譯，並在下次開啟 App 時保留。"))
                }

                Section {
                    Label(L10n.string("Apple Translation 需要 iOS 18 或以上版本。"),
                          systemImage: "exclamationmark.triangle")
                        .font(.footnote)
                        .foregroundColor(.orange)
                } header: {
                    Text(L10n.string("OS 翻譯語言下載"))
                } footer: {
                    Text(L10n.string("請開啟 Apple「翻譯」App，點選上方任一語言，進入「可離線使用的語言」/「已下載語言」，分別下載原文與目標語言。部分 iOS 版本也可在「設定 ▸ App ▸ 翻譯 ▸ 已下載語言」管理。"))
                }
            }
            .navigationTitle(L10n.string("翻譯設定"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button(L10n.string("完成")) { dismiss() }
                }
            }
        }
    }
}

#if canImport(Translation)
@available(iOS 18.0, *)
private struct RealtimeTranslationSetupSheetWithDownload: View {
    @Environment(\.dismiss) private var dismiss

    @Binding var targetLanguage: TargetLanguage
    @Binding var translationEnabled: Bool

    @State private var translationDownloadCoordinator = RealtimeTranslationDownloadCoordinator()

    var body: some View {
        NavigationView {
            Form {
                Section {
                    Toggle(L10n.string("啟用翻譯"), isOn: $translationEnabled)
                    Picker(L10n.string("目標語言"), selection: $targetLanguage) {
                        ForEach(TargetLanguage.allCases) { language in
                            Text(language.displayName).tag(language)
                        }
                    }
                } header: {
                    Text(L10n.string("即時 ASR 翻譯"))
                } footer: {
                    Text(L10n.string("此目標語言會套用到即時辨識翻譯，並在下次開啟 App 時保留。"))
                }

                Section {
                    if #available(iOS 18.0, *) {
                        #if canImport(Translation)
                        RealtimeTranslationDownloadPanel(
                            targetLanguage: $targetLanguage,
                            coordinator: translationDownloadCoordinator
                        )
                        #else
                        Label(L10n.string("此版本未包含 Translation framework，無法從 App 內觸發 OS 翻譯模型下載。"),
                              systemImage: "exclamationmark.triangle")
                            .font(.footnote)
                            .foregroundColor(.orange)
                        #endif
                    } else {
                        Label(L10n.string("Apple Translation 需要 iOS 18 或以上版本。"),
                              systemImage: "exclamationmark.triangle")
                            .font(.footnote)
                            .foregroundColor(.orange)
                    }
                } header: {
                    Text(L10n.string("OS 翻譯語言下載"))
                } footer: {
                    Text(L10n.string("請開啟 Apple「翻譯」App，點選上方任一語言，進入「可離線使用的語言」/「已下載語言」，分別下載原文與目標語言。部分 iOS 版本也可在「設定 ▸ App ▸ 翻譯 ▸ 已下載語言」管理。"))
                }
            }
            .navigationTitle(L10n.string("翻譯設定"))
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .navigationBarTrailing) {
                    Button(L10n.string("完成")) { dismiss() }
                }
            }
        }
    }
}

@available(iOS 18.0, *)
private enum RealtimeModelAvailabilityState {
    case unknown
    case checking
    case installed
    case needsDownload
    case unsupported
}

@available(iOS 18.0, *)
@MainActor
private final class RealtimeTranslationDownloadCoordinator: ObservableObject {
    @Published var sourceLanguage: TargetLanguage = .chinese
    @Published var statusMessage: String?
    @Published var statusIsError = false
    @Published var availabilityState: RealtimeModelAvailabilityState = .unknown

    func normalizedSourceLanguage(targetLanguage: TargetLanguage) -> TargetLanguage {
        let available = availableSourceLanguages(targetLanguage: targetLanguage)
        if sourceLanguage == targetLanguage || !available.contains(sourceLanguage) {
            return available.first ?? .english
        }
        return sourceLanguage
    }

    func availableSourceLanguages(targetLanguage: TargetLanguage) -> [TargetLanguage] {
        TargetLanguage.allCases.filter { $0 != targetLanguage }
    }

    func normalizeSourceIfNeeded(targetLanguage: TargetLanguage) {
        let available = availableSourceLanguages(targetLanguage: targetLanguage)
        if !available.contains(sourceLanguage), let fallback = available.first {
            sourceLanguage = fallback
        }
    }

    func resetAvailabilityStatus() {
        availabilityState = .unknown
        statusMessage = nil
        statusIsError = false
    }

    func refreshAvailability(targetLanguage: TargetLanguage) {
        let source = normalizedSourceLanguage(targetLanguage: targetLanguage)
        let target = targetLanguage
        availabilityState = .checking
        logTranslationSetupStep(L10n.format("開始檢查 %@ → %@ 的模型狀態。", source.displayName, target.displayName))
        Task { @MainActor in
            let status = await LanguageAvailability().status(from: source.appleLocale, to: target.appleLocale)
            guard source == normalizedSourceLanguage(targetLanguage: targetLanguage), target == targetLanguage else {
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
        print("[SecureTalk][RealtimeTranslationSetup] \(message)")
    }
}

@available(iOS 18.0, *)
private struct RealtimeTranslationDownloadPanel: View {
    @Binding var targetLanguage: TargetLanguage
    @ObservedObject var coordinator: RealtimeTranslationDownloadCoordinator

    private var availableSourceLanguages: [TargetLanguage] {
        coordinator.availableSourceLanguages(targetLanguage: targetLanguage)
    }

    private var normalizedSourceLanguage: TargetLanguage {
        coordinator.normalizedSourceLanguage(targetLanguage: targetLanguage)
    }

    private var sourceLanguagePickerSelection: Binding<TargetLanguage> {
        Binding(
            get: { normalizedSourceLanguage },
            set: { coordinator.sourceLanguage = $0 }
        )
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Picker(L10n.string("原文語言"), selection: sourceLanguagePickerSelection) {
                ForEach(availableSourceLanguages) { language in
                    Text(language.displayName).tag(language)
                }
            }

            availabilityActionView

            if let statusMessage = coordinator.statusMessage {
                Label(statusMessage, systemImage: coordinator.statusIsError ? "exclamationmark.triangle" : "checkmark.circle")
                    .font(.footnote)
                    .foregroundColor(coordinator.statusIsError ? .orange : .green)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Text(L10n.format("目前語言對：%@ → %@", normalizedSourceLanguage.displayName, targetLanguage.displayName))
                .font(.caption)
                .foregroundColor(.secondary)
        }
        .onAppear {
            coordinator.normalizeSourceIfNeeded(targetLanguage: targetLanguage)
            coordinator.refreshAvailability(targetLanguage: targetLanguage)
        }
        .onChange(of: coordinator.sourceLanguage) { _ in
            coordinator.resetAvailabilityStatus()
            coordinator.refreshAvailability(targetLanguage: targetLanguage)
        }
        .onChange(of: targetLanguage) { _ in
            coordinator.normalizeSourceIfNeeded(targetLanguage: targetLanguage)
            coordinator.resetAvailabilityStatus()
            coordinator.refreshAvailability(targetLanguage: targetLanguage)
        }
    }

    @ViewBuilder
    private var availabilityActionView: some View {
        switch coordinator.availabilityState {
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
}
#endif

// MARK: - Apple Translation pane (iOS 18.0+)
//
// Streams new finalized ASR sentences through Apple's Translation framework.
// Source language is auto-detected per sentence; we keep one configuration
// per detected source so we can hop languages without rebuilding state.
//
// Translation framework on iOS 18.0 only exposes the SwiftUI `.translationTask`
// modifier — there is no public programmatic `TranslationSession` initializer.
// The pattern below uses one `TranslationSession.Configuration` and bumps it
// (via `invalidate()`) every time a new sentence is enqueued, which retriggers
// the action closure with a live session for that pair.

#if canImport(Translation)
@available(iOS 18.0, *)
private struct AppleTranslationPane: View {
    @Environment(\.scenePhase) private var scenePhase

    let sentences: [String]
    let targetLanguage: TargetLanguage
    let onTranslatedTextChange: (String) -> Void

    @State private var configuration: TranslationSession.Configuration?
    @State private var pending: [String] = []
    @State private var translatedLines: [String] = []
    @State private var nextIndex: Int = 0
    @State private var lastDetectedSource: DetectedLanguage = .unknown
    @State private var unsupportedNotice: String?

    private var isApplicationActive: Bool {
        UIApplication.shared.applicationState == .active
    }

    var body: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 8) {
                    if let notice = unsupportedNotice {
                        Label(notice, systemImage: "exclamationmark.triangle")
                            .font(.footnote)
                            .foregroundColor(.orange)
                            .padding(10)
                            .background(Color.orange.opacity(0.1))
                            .clipShape(RoundedRectangle(cornerRadius: 8))
                    }
                    if translatedLines.isEmpty && pending.isEmpty {
                        Text("（翻譯結果會在此處顯示）")
                            .font(.system(size: 13)).foregroundColor(.secondary)
                            .frame(maxWidth: .infinity, alignment: .center)
                            .padding(.top, 40)
                    } else {
                        ForEach(Array(translatedLines.enumerated()), id: \.offset) { _, line in
                            Text(line)
                                .font(.system(size: 15))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        if !pending.isEmpty {
                            HStack(spacing: 6) {
                                ProgressView().controlSize(.small)
                                Text("翻譯中…").font(.footnote).foregroundColor(.secondary)
                            }
                        }
                    }
                }
                .padding(16)
                .id("translated")
            }
            .onChange(of: translatedLines.count) { _ in
                withAnimation { proxy.scrollTo("translated", anchor: .bottom) }
            }
        }
        // Watch for newly finalized ASR sentences and enqueue them.
        .onAppear {
            realtimeTranslationDebugLog("AppleTranslationPane appear; sentences=\(sentences.count), pending=\(pending.count), translated=\(translatedLines.count), target=\(targetLanguage.displayName), scenePhase=\(scenePhase), appState=\(UIApplication.shared.applicationState.rawValue)")
            enqueueNew(from: sentences)
            refreshTranslationConfigurationIfActive()
        }
        .onChange(of: sentences) { newSentences in
            realtimeTranslationDebugLog("AppleTranslationPane sentences changed; newCount=\(newSentences.count), capturedCount=\(sentences.count), nextIndex=\(nextIndex), pending=\(pending.count)")
            if newSentences.count < nextIndex {
                realtimeTranslationDebugLog("sentences shrank from nextIndex=\(nextIndex) to newCount=\(newSentences.count); resetting translations")
                resetTranslations()
            }
            enqueueNew(from: newSentences)
        }
        .onReceive(NotificationCenter.default.publisher(for: UIApplication.didBecomeActiveNotification)) { _ in
            realtimeTranslationDebugLog("UIApplication.didBecomeActive; retry translation; pending=\(pending.count), sentences=\(sentences.count)")
            enqueueNew(from: sentences)
            refreshTranslationConfigurationIfActive()
        }
        .onChange(of: scenePhase) { phase in
            realtimeTranslationDebugLog("scenePhase changed -> \(phase); appState=\(UIApplication.shared.applicationState.rawValue), pending=\(pending.count)")
            if isApplicationActive {
                enqueueNew(from: sentences)
                refreshTranslationConfigurationIfActive()
            } else {
                configuration = nil
            }
        }
        .onChange(of: translatedLines) { lines in
            realtimeTranslationDebugLog("translatedLines changed; count=\(lines.count), chars=\(lines.joined(separator: "\n").count), last=\"\(realtimeTranslationPreview(lines.last ?? ""))\"")
            onTranslatedTextChange(lines.joined(separator: "\n"))
        }
        .onChange(of: targetLanguage) { _ in
            // Target changed → drop translations and replay all sentences.
            realtimeTranslationDebugLog("AppleTranslationPane target changed -> \(targetLanguage.displayName); reset and replay sentences=\(sentences.count)")
            resetTranslations()
            enqueueNew(from: sentences)
        }
        .translationTask(configuration) { session in
            realtimeTranslationDebugLog("translationTask fired; pending=\(pending.count), target=\(targetLanguage.displayName)")
            await runPending(session: session)
        }
    }

    private func enqueueNew(from sourceSentences: [String]) {
        guard nextIndex < sourceSentences.count else {
            realtimeTranslationDebugLog("enqueueNew: no new sentences; sourceCount=\(sourceSentences.count), capturedCount=\(sentences.count), nextIndex=\(nextIndex), pending=\(pending.count)")
            return
        }
        let newOnes = Array(sourceSentences[nextIndex ..< sourceSentences.count])
        nextIndex = sourceSentences.count
        pending.append(contentsOf: newOnes)
        realtimeTranslationDebugLog("enqueueNew: added=\(newOnes.count), pending=\(pending.count), last=\"\(realtimeTranslationPreview(newOnes.last ?? ""))\"")

        refreshTranslationConfigurationIfActive()
    }

    private func refreshTranslationConfigurationIfActive() {
        guard isApplicationActive else {
            realtimeTranslationDebugLog("refreshConfig skipped: app inactive; scenePhase=\(scenePhase), appState=\(UIApplication.shared.applicationState.rawValue), pending=\(pending.count)")
            configuration = nil
            return
        }
        guard let lastPending = pending.last else {
            realtimeTranslationDebugLog("refreshConfig skipped: no pending text")
            return
        }

        // Update the configuration so `.translationTask` re-runs. We pick
        // the source from the last enqueued sentence; if unchanged we just
        // invalidate the current config.
        let detected = LanguageDetector.detect(lastPending)
        realtimeTranslationDebugLog("refreshConfig: detected=\(detected.displayName), target=\(targetLanguage.displayName), pending=\(pending.count), preview=\"\(realtimeTranslationPreview(lastPending))\"")
        if detected != .unknown,
           let sourceLocale = detected.appleLocale,
           detected.asTarget != targetLanguage {
            if detected != lastDetectedSource || configuration == nil {
                lastDetectedSource = detected
                realtimeTranslationDebugLog("refreshConfig: create TranslationSession.Configuration source=\(detected.displayName) -> target=\(targetLanguage.displayName)")
                configuration = TranslationSession.Configuration(
                    source: sourceLocale,
                    target: targetLanguage.appleLocale
                )
            } else {
                realtimeTranslationDebugLog("refreshConfig: invalidate existing configuration for source=\(detected.displayName) -> target=\(targetLanguage.displayName)")
                configuration?.invalidate()
            }
        } else if detected.asTarget == targetLanguage {
            // Source equals target — pass through verbatim.
            realtimeTranslationDebugLog("refreshConfig: source equals target; pass-through pending=\(pending.count)")
            translatedLines.append(contentsOf: pending)
            pending.removeAll()
        } else if detected == .unknown, configuration == nil {
            // Do not leave the pane stuck forever on "翻譯中…" for text the
            // detector cannot classify, e.g. numbers or punctuation-only ASR.
            realtimeTranslationDebugLog("refreshConfig: unknown source and no config; pass-through pending=\(pending.count)")
            translatedLines.append(contentsOf: pending)
            pending.removeAll()
        } else {
            // Cannot detect language — try the current configuration if any.
            realtimeTranslationDebugLog("refreshConfig: unknown source; invalidating existing configuration")
            configuration?.invalidate()
        }
    }

    private func resetTranslations() {
        realtimeTranslationDebugLog("resetTranslations; translated=\(translatedLines.count), pending=\(pending.count), nextIndex=\(nextIndex)")
        translatedLines.removeAll()
        nextIndex = 0
        unsupportedNotice = nil
        pending.removeAll()
        configuration = nil
        onTranslatedTextChange("")
    }

    private func runPending(session: TranslationSession) async {
        guard !pending.isEmpty else {
            realtimeTranslationDebugLog("runPending: no pending text")
            return
        }
        let toTranslate = pending
        pending.removeAll()
        realtimeTranslationDebugLog("runPending: starting batch count=\(toTranslate.count), target=\(targetLanguage.displayName)")
        for (index, text) in toTranslate.enumerated() {
            let canRun = await MainActor.run {
                isApplicationActive
            }
            guard canRun else {
                let remaining = Array(toTranslate[index...])
                await MainActor.run {
                    realtimeTranslationDebugLog("runPending: defer because inactive; remaining=\(remaining.count), scenePhase=\(scenePhase), appState=\(UIApplication.shared.applicationState.rawValue)")
                    pending.insert(contentsOf: remaining, at: 0)
                    configuration = nil
                }
                return
            }
            do {
                realtimeTranslationDebugLog("runPending: request index=\(index + 1)/\(toTranslate.count), chars=\(text.count), preview=\"\(realtimeTranslationPreview(text))\"")
                let r = try await session.translate(text)
                await MainActor.run {
                    realtimeTranslationDebugLog("runPending: output index=\(index + 1)/\(toTranslate.count), chars=\(r.targetText.count), preview=\"\(realtimeTranslationPreview(r.targetText))\"")
                    translatedLines.append(r.targetText)
                }
            } catch {
                if Self.isBackgroundExecutionError(error) {
                    let remaining = Array(toTranslate[index...])
                    await MainActor.run {
                        realtimeTranslationDebugLog("runPending: background/GPU error; will retry remaining=\(remaining.count); error=\(error.localizedDescription)")
                        pending.insert(contentsOf: remaining, at: 0)
                        configuration = nil
                    }
                    return
                }
                let nsErr = error as NSError
                if nsErr.localizedDescription.lowercased().contains("unsupport")
                    || nsErr.localizedDescription.lowercased().contains("not installed") {
                    await MainActor.run {
                                    unsupportedNotice = L10n.string("目前語言對未安裝。請開啟 Apple「翻譯」App，點選上方任一語言，進入「可離線使用的語言」/「已下載語言」，下載原文與目標語言。")
                        realtimeTranslationDebugLog("runPending: unsupported/not-installed language model; error=\(error.localizedDescription)")
                    }
                }
                realtimeTranslationDebugLog("runPending: Apple Translation failed; error=\(error.localizedDescription); fallback source preview=\"\(realtimeTranslationPreview(text))\"")
                await MainActor.run { translatedLines.append("⚠️ \(text)") }
            }
        }
    }

    private static func isBackgroundExecutionError(_ error: Error) -> Bool {
        let message = String(describing: error).lowercased()
        return message.contains("backgroundexecutionnotpermitted")
            || message.contains("insufficient permission")
            || message.contains("submit gpu work from background")
    }
}
#endif
