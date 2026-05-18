//
//  AudioFileASRView.swift
//  SherpaOnnx (SecureTalk port — ios-swift target)
//
//  Real offline transcription via OfflineSenseVoiceService — uses the same
//  local ASR + VAD model config as the realtime pipeline, so behavior is
//  consistent.
//
//  The Summary tab uses the native Qwen3 summary C API when bundled model
//  assets are present as root App Bundle resources: small.bin*.
//

import Foundation
import SwiftUI
import UniformTypeIdentifiers

private enum TextExportKind {
    case transcript
    case summary
}

private struct PendingTextExport: Identifiable {
    let id = UUID()
    let kind: TextExportKind
    let text: String
    let filename: String
}

private struct TextExportDocument: FileDocument {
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

struct AudioFileASRView: View {
    @Environment(\.dismiss) private var dismiss
    @EnvironmentObject var activityManager: ActivityManager
    @EnvironmentObject var appSettings: AppSettings
    @EnvironmentObject private var leaveGuard: SecureTalkLeaveGuardStore

    @State private var leaveGuardRegistrationID = UUID()
    @State private var pickedURL: URL?
    @State private var pickedFileName: String?
    @State private var showingPicker = false
    @State private var selectedTab = 0
    @StateObject private var summaryViewModel = SummaryViewModel()
    @State private var showingLeaveConfirmation = false
    @State private var showingUnsavedLeaveConfirmation = false

    @State private var isProcessing = false
    @State private var progress: Double = 0
    @State private var lines: [OfflineTranscriptLine] = []
    @State private var errorMessage: String?
    @State private var timeLimitAlertMessage: String?
    @State private var pendingTextExport: PendingTextExport?
    @State private var textExportDocument = TextExportDocument()
    @State private var textExportFilename = "export.txt"
    @State private var showingTextExporter = false
    @State private var savedTranscriptText = ""
    @State private var savedSummaryText = ""
    @State private var exportErrorMessage: String?
    @State private var currentActivityID: UUID?
    @State private var pendingLeaveAction: (() -> Void)?

    private let service = OfflineSenseVoiceService()

    private var hasOngoingWork: Bool {
        isProcessing || summaryViewModel.isWorking
    }

    private var transcriptExportText: String {
        lines.map { line in
            if appSettings.isTimestampEnabled {
                return "[\(line.timestampLabel)] \(line.text)"
            } else {
                return line.text
            }
        }.joined(separator: "\n")
    }

    private var summaryExportText: String {
        summaryViewModel.summaryText
    }

    private var hasUnsavedTranscript: Bool {
        !transcriptExportText.isEmpty && transcriptExportText != savedTranscriptText
    }

    private var hasUnsavedSummary: Bool {
        !summaryExportText.isEmpty && summaryExportText != savedSummaryText
    }

    private var hasUnsavedExports: Bool {
        hasUnsavedTranscript || hasUnsavedSummary
    }

    private var unsavedLeaveMessage: String {
        var items: [String] = []
        if hasUnsavedTranscript { items.append(L10n.string("逐字稿")) }
        if hasUnsavedSummary { items.append(L10n.string("摘要")) }
        let itemText = items.joined(separator: "、")
        return L10n.format("你有尚未儲存的%@。離開後這些文字不會自動存成檔案。", itemText)
    }

    private var exportBaseName: String {
        let fallback = "audio"
        let rawName = pickedFileName.map { URL(fileURLWithPath: $0).deletingPathExtension().lastPathComponent } ?? fallback
        let invalidCharacters = CharacterSet(charactersIn: "/\\?%*|\"<>:")
        let sanitizedName = rawName
            .components(separatedBy: invalidCharacters)
            .joined(separator: "-")
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return sanitizedName.isEmpty ? fallback : sanitizedName
    }

    private var transcriptDefaultFilename: String {
        "\(exportBaseName)-transcription.txt"
    }

    private var summaryDefaultFilename: String {
        "\(exportBaseName)-summary.txt"
    }

    var body: some View {
        VStack(spacing: 0) {
            topBar
            Divider()
            tabs
            Divider()
            content
            Divider()
            bottomBar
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
        .alert("離開會中止處理", isPresented: $showingLeaveConfirmation) {
            Button("留下", role: .cancel) { pendingLeaveAction = nil }
            Button("離開並中止", role: .destructive) {
                abortOngoingWorkAndLeave()
            }
        } message: {
            Text("目前正在轉文字或產生摘要。離開此頁會中止進行中的處理。")
        }
        .alert("尚未儲存檔案", isPresented: $showingUnsavedLeaveConfirmation) {
            Button("留下", role: .cancel) { pendingLeaveAction = nil }
            Button("不儲存並離開", role: .destructive) {
                completeLeave()
            }
        } message: {
            Text(unsavedLeaveMessage)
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
        .fileImporter(
            isPresented: $showingPicker,
            allowedContentTypes: [
                .audio,
                .mpeg4Audio,
                .mpeg4Movie,
                .movie,
                .quickTimeMovie,
                .mp3,
                .wav,
                .aiff
            ],
            allowsMultipleSelection: false
        ) { result in
            if case .success(let urls) = result, let url = urls.first {
                pickedURL = url
                pickedFileName = url.lastPathComponent
                progress = 0
                errorMessage = nil
                timeLimitAlertMessage = nil
            }
        }
    }

    // MARK: - Sections

    private var topBar: some View {
        HStack(spacing: 12) {
            Button {
                showingPicker = true
            } label: {
                Label("選擇音檔", systemImage: "folder")
            }
            .secureTalkButtonStyle()

            if let name = pickedFileName {
                Text(name).font(.system(size: 13)).lineLimit(1)
            } else {
                Text("尚未選擇音檔").font(.system(size: 13)).foregroundColor(.secondary)
            }

            Spacer()

                  Toggle(isOn: $appSettings.isTimestampEnabled) {
                    Label("時間軸", systemImage: "clock")
                      .labelStyle(.iconOnly)
                  }
                .toggleStyle(.switch)
                .fixedSize(horizontal: true, vertical: false)
                    .accessibilityLabel("時間軸")
        }
        .padding(.horizontal, 16).padding(.vertical, 10)
    }

    private var tabs: some View {
        Picker("", selection: $selectedTab) {
            Text("逐字稿").tag(0)
            Text("摘要").tag(1)
        }
        .pickerStyle(.segmented)
        .padding(.horizontal, 16).padding(.vertical, 8)
    }

    @ViewBuilder
    private var content: some View {
        if selectedTab == 0 { transcriptList }
        else { SummaryStubInline(lines: lines, viewModel: summaryViewModel) }
    }

    private var transcriptList: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: 12) {
                if let err = errorMessage {
                    Text(err)
                        .font(.system(size: 14))
                        .foregroundColor(.red)
                        .padding(16)
                } else if pickedURL == nil {
                    placeholder("請先選擇音檔，再執行轉文字。", systemImage: "waveform.badge.plus")
                } else if isProcessing && lines.isEmpty {
                    VStack(spacing: 12) {
                        ProgressView(value: progress)
                                    Text(L10n.format("處理中… %lld%%", Int(progress * 100)))
                            .font(.footnote).foregroundColor(.secondary)
                    }
                    .padding(20)
                } else if lines.isEmpty && !isProcessing {
                    placeholder("按下「開始轉文字」即可進行本機離線辨識。",
                                systemImage: "play.circle")
                } else {
                    if isProcessing {
                        ProgressView(value: progress)
                            .padding(.horizontal, 16)
                    }
                    ForEach(lines) { line in
                        VStack(alignment: .leading, spacing: 4) {
                            if appSettings.isTimestampEnabled {
                                Text("[\(line.timestampLabel)]")
                                    .font(.system(size: 12, weight: .medium, design: .monospaced))
                                    .foregroundColor(.accentColor)
                            }
                            Text(line.text)
                                .font(.system(size: 15))
                                .textSelection(.enabled)
                                .frame(maxWidth: .infinity, alignment: .leading)
                        }
                        .padding(.horizontal, 16).padding(.vertical, 6)
                        Divider()
                    }
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
        }
    }

    private var bottomBar: some View {
        HStack(spacing: 12) {
            Button { startTranscription() } label: {
                Label("開始轉文字", systemImage: "play.fill")
                    .frame(maxWidth: .infinity).padding(.vertical, 8)
            }
            .buttonStyle(.borderedProminent)
            .disabled(pickedURL == nil || isProcessing)

            if !lines.isEmpty {
                Button {
                    UIPasteboard.general.string = lines.map { $0.text }.joined(separator: "\n")
                } label: {
                    Image(systemName: "doc.on.doc").frame(width: 44, height: 36)
                }
                .buttonStyle(.bordered)
            }

            if selectedTab == 0 && !lines.isEmpty {
                Button {
                    prepareTranscriptExport()
                } label: {
                    Image(systemName: "square.and.arrow.down").frame(width: 44, height: 36)
                }
                .buttonStyle(.bordered)
                .accessibilityLabel("儲存逐字稿")
            }

            if selectedTab == 1 && !summaryViewModel.summaryText.isEmpty {
                Button {
                    prepareSummaryExport()
                } label: {
                    Image(systemName: "square.and.arrow.down").frame(width: 44, height: 36)
                }
                .buttonStyle(.bordered)
                .accessibilityLabel("儲存摘要")
            }

            Button {
                pickedURL = nil; pickedFileName = nil
                lines = []; progress = 0; errorMessage = nil
                timeLimitAlertMessage = nil
                summaryViewModel.clear()
                savedTranscriptText = ""
                savedSummaryText = ""
                currentActivityID = nil
            } label: {
                Image(systemName: "trash").frame(width: 44, height: 36)
            }
            .buttonStyle(.bordered)
            .disabled(pickedURL == nil || isProcessing)
        }
        .padding(16)
    }

    private func placeholder(_ message: String, systemImage: String) -> some View {
        VStack(spacing: 10) {
            Image(systemName: systemImage)
                .font(.system(size: 40)).foregroundColor(.secondary)
                  Text(L10n.string(message)).font(.system(size: 14)).foregroundColor(.secondary)
                .multilineTextAlignment(.center)
        }
        .frame(maxWidth: .infinity).padding(.top, 60)
    }

    private func startTranscription() {
        guard let url = pickedURL else { return }
        isProcessing = true
        progress = 0
        lines = []
        summaryViewModel.clear()
        savedTranscriptText = ""
        savedSummaryText = ""
        currentActivityID = nil
        errorMessage = nil
        timeLimitAlertMessage = nil

        service.transcribe(
            url: url,
            onProgress: { p in self.progress = p },
            onPartial: { line in self.lines.append(line) },
            completion: { result in
                self.isProcessing = false
                switch result {
                case .success(let all):
                    self.lines = all
                    self.recordActivity()
                case .failure(let err):
                    if case .cancelled = err {
                        self.errorMessage = nil
                    } else {
                        self.errorMessage = err.localizedDescription
                        if case .overDurationLimitWithoutMK21 = err {
                            self.timeLimitAlertMessage = err.localizedDescription
                        }
                    }
                }
            }
        )
    }

    private func handleBackTapped() {
        requestLeave {
            dismiss()
        }
    }

    private func requestLeave(perform leave: @escaping () -> Void) {
        pendingLeaveAction = leave
        if hasOngoingWork {
            showingLeaveConfirmation = true
        } else if hasUnsavedExports {
            showingUnsavedLeaveConfirmation = true
        } else {
            completeLeave()
        }
    }

    private func abortOngoingWorkAndLeave() {
        if isProcessing {
            service.cancel()
            isProcessing = false
        }
        if summaryViewModel.isWorking {
            summaryViewModel.cancel()
        }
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

    private func prepareTranscriptExport() {
        let text = transcriptExportText
        guard !text.isEmpty else { return }
        prepareTextExport(kind: .transcript, text: text, filename: transcriptDefaultFilename)
    }

    private func prepareSummaryExport() {
        let text = summaryExportText
        guard !text.isEmpty else { return }
        prepareTextExport(kind: .summary, text: text, filename: summaryDefaultFilename)
    }

    private func prepareTextExport(kind: TextExportKind, text: String, filename: String) {
        pendingTextExport = PendingTextExport(kind: kind, text: text, filename: filename)
        textExportDocument = TextExportDocument(text: text)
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

    private func recordActivity() {
        let item = ActivityItem(
            type: .offlineTranscription,
          title: pickedFileName ?? L10n.string("音檔轉文字")
        )
        currentActivityID = activityManager.add(item)
    }

    private func recordGeneratedFile(for kind: TextExportKind, url: URL) {
        guard let activityID = currentActivityID else { return }
        let fileKind: ActivityGeneratedFileKind
        switch kind {
        case .transcript:
            fileKind = .transcript
        case .summary:
            fileKind = .summary
        }
        let file = ActivityGeneratedFile(
            kind: fileKind,
            fileName: url.lastPathComponent,
            url: url
        )
        activityManager.addGeneratedFile(file, to: activityID)
    }
}
