import SwiftUI
import UIKit

struct SummaryStubView: View {
    @StateObject private var viewModel = SummaryViewModel()

    var body: some View {
        SummaryPanel(viewModel: viewModel, lines: [])
    }
}

/// Smaller inline summary used by AudioFileASRView's "摘要" tab.
struct SummaryStubInline: View {
    let lines: [OfflineTranscriptLine]
    @ObservedObject var viewModel: SummaryViewModel
    var emptyTranscriptMessage: String?
    var minimal: Bool

    init(
        lines: [OfflineTranscriptLine] = [],
        viewModel: SummaryViewModel = SummaryViewModel(),
        emptyTranscriptMessage: String? = nil,
        minimal: Bool = false
    ) {
        self.lines = lines
        self.viewModel = viewModel
        self.emptyTranscriptMessage = emptyTranscriptMessage
        self.minimal = minimal
    }

    var body: some View {
        SummaryPanel(
            viewModel: viewModel,
            lines: lines,
            compact: true,
            emptyTranscriptMessage: emptyTranscriptMessage,
            minimal: minimal
        )
    }
}

private struct SummaryPanel: View {
    @ObservedObject var viewModel: SummaryViewModel
    let lines: [OfflineTranscriptLine]
    var compact = false
    var emptyTranscriptMessage: String?
    var minimal = false

    var body: some View {
        ScrollView {
            VStack(alignment: .leading, spacing: panelSpacing) {
                if !minimal {
                    header
                }
                modelStateBanner
                if !minimal || lines.isEmpty {
                    transcriptState
                }
                controls
                prefillProgressView
                summarySection
                compressedTranscriptSection
            }
            .padding(panelPadding)
            .frame(maxWidth: .infinity, alignment: .leading)
        }
        .background(Color(.systemBackground))
        .onAppear {
            SecureTalkSummaryLog.info("summary panel appeared; compact=\(compact), lines=\(lines.count)")
            viewModel.updateTranscript(lines)
        }
        .onChange(of: lines) { newValue in
            SecureTalkSummaryLog.info("summary panel lines changed; compact=\(compact), newLines=\(newValue.count)")
            viewModel.updateTranscript(newValue)
        }
    }

    private var panelSpacing: CGFloat {
        if minimal { return 8 }
        return compact ? 12 : 16
    }

    private var panelPadding: CGFloat {
        if minimal { return 10 }
        return compact ? 16 : 20
    }

    private var header: some View {
        HStack(spacing: 10) {
            Image(systemName: "sparkles")
                .foregroundColor(.accentColor)
            VStack(alignment: .leading, spacing: 2) {
                Text("AI 摘要")
                    .font(.system(size: compact ? 16 : 20, weight: .semibold))
                Text(viewModel.phase.statusText)
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
            Spacer()
            if viewModel.phase.isWorking {
                ProgressView().controlSize(.small)
            }
        }
    }

    @ViewBuilder
    private var modelStateBanner: some View {
        switch viewModel.phase {
        case .unsupportedDevice(let message):
            callout(
                systemImage: "cpu",
                title: "此裝置已停用本機摘要",
                message: message,
                tint: .orange
            )
        case .missingModel(let details):
            callout(
                systemImage: "externaldrive.badge.exclamationmark",
                title: "需要加入 Qwen3 模型資源",
                message: L10n.format("請將 small.bin、small.bin.tokenizer、small.bin.template、small.bin.template.with-system 直接加入 App Bundle。\n缺少：%@", details),
                tint: .orange
            )
        case .failed(let message):
            callout(systemImage: "exclamationmark.triangle", title: "摘要失敗", message: message, tint: .red)
        default:
            EmptyView()
        }
    }

    @ViewBuilder
    private var transcriptState: some View {
        if lines.isEmpty {
            callout(
                systemImage: "doc.text.magnifyingglass",
                title: "尚無逐字稿",
                        message: emptyTranscriptMessage ?? (compact ? "請先在「逐字稿」分頁完成音檔轉文字，再回到摘要分頁產生摘要。" : "目前沒有可摘要的逐字稿。請先使用音檔轉文字服務產生逐字稿。"),
                tint: .secondary
            )
        } else {
            HStack {
                        Label(L10n.format("逐字稿：%lld 行", viewModel.transcriptLineCount), systemImage: "text.alignleft")
                    .font(.footnote)
                    .foregroundColor(.secondary)
                Spacer()
                if !viewModel.metadataText.isEmpty {
                    Text(viewModel.metadataText)
                        .font(.caption2.monospaced())
                        .foregroundColor(.secondary)
                        .lineLimit(1)
                }
            }
        }
    }

    private var controls: some View {
        HStack(spacing: 10) {
            Button {
                SecureTalkSummaryLog.info("summary generate button tapped; compact=\(compact), lines=\(lines.count)")
                viewModel.generate()
            } label: {
                Label(summaryButtonTitle, systemImage: "wand.and.stars")
            }
            .buttonStyle(.borderedProminent)
            .disabled(!viewModel.canGenerate)

            if viewModel.canCancel || viewModel.phase == .cancelling {
                Button(role: .cancel) {
                    SecureTalkSummaryLog.info("summary cancel button tapped; compact=\(compact)")
                    viewModel.cancel()
                } label: {
                    Label("取消", systemImage: "stop.circle")
                }
                .buttonStyle(.bordered)
                .disabled(viewModel.phase == .cancelling)
            }

            if !viewModel.summaryText.isEmpty {
                Button {
                    SecureTalkSummaryLog.info("summary copy button tapped; compact=\(compact), summaryChars=\(viewModel.summaryText.count)")
                    UIPasteboard.general.string = viewModel.summaryText
                } label: {
                    Label("複製", systemImage: "doc.on.doc")
                }
                .buttonStyle(.bordered)

                Button(role: .destructive) {
                    SecureTalkSummaryLog.info("summary clear button tapped; compact=\(compact), summaryChars=\(viewModel.summaryText.count)")
                    viewModel.clear()
                } label: {
                    Label("清除", systemImage: "trash")
                }
                .buttonStyle(.bordered)
            }
        }
        .font(.system(size: 14, weight: .medium))
    }

    private var summaryButtonTitle: String {
        switch viewModel.phase {
        case .completed, .failed:
                  return L10n.string("重新產生")
        default:
                  return L10n.string("產生摘要")
        }
    }

    @ViewBuilder
    private var prefillProgressView: some View {
        if viewModel.phase.isWorking, let progress = viewModel.prefillProgress {
            VStack(alignment: .leading, spacing: 6) {
                HStack {
                    Label("摘要預填進度", systemImage: "cpu")
                        .font(.footnote.weight(.medium))
                    Spacer()
                    Text("\(Int((progress * 100).rounded()))%")
                        .font(.caption.monospacedDigit())
                        .foregroundColor(.secondary)
                }
                ProgressView(value: progress, total: 1.0)
                    .progressViewStyle(.linear)
            }
            .padding(12)
            .background(RoundedRectangle(cornerRadius: 12).fill(Color(.secondarySystemBackground)))
        }
    }

    @ViewBuilder
    private var summarySection: some View {
        if viewModel.summaryText.isEmpty {
            if viewModel.phase == .generating || viewModel.phase == .cancelling {
                Text("模型載入與第一個 token 可能需要一些時間…")
                    .font(.footnote)
                    .foregroundColor(.secondary)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
                    .background(RoundedRectangle(cornerRadius: 12).fill(Color(.secondarySystemBackground)))
            }
        } else {
            if minimal {
                Text(viewModel.summaryText)
                    .font(.system(size: 15))
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .padding(12)
                    .background(RoundedRectangle(cornerRadius: 12).fill(Color(.secondarySystemBackground)))
            } else {
                section(title: "摘要結果") {
                    Text(viewModel.summaryText)
                        .font(.system(size: 15))
                        .textSelection(.enabled)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }
            }
        }
    }

    @ViewBuilder
    private var compressedTranscriptSection: some View {
        if !viewModel.compressedTranscript.isEmpty && !compact {
            section(title: "送入模型的逐字稿") {
                Text(viewModel.compressedTranscript)
                    .font(.system(size: 13, design: .monospaced))
                    .foregroundColor(.secondary)
                    .textSelection(.enabled)
                    .frame(maxWidth: .infinity, alignment: .leading)
            }
        }
    }

    private func section<Content: View>(title: String, @ViewBuilder content: () -> Content) -> some View {
        VStack(alignment: .leading, spacing: 8) {
          Text(L10n.string(title)).font(.system(size: 14, weight: .semibold))
            content()
                .padding(12)
                .background(RoundedRectangle(cornerRadius: 12).fill(Color(.secondarySystemBackground)))
        }
    }

    private func callout(systemImage: String, title: String, message: String, tint: Color) -> some View {
        HStack(alignment: .top, spacing: 10) {
            Image(systemName: systemImage)
                .foregroundColor(tint)
                .frame(width: 20)
            VStack(alignment: .leading, spacing: 4) {
                    Text(L10n.string(title)).font(.system(size: 14, weight: .semibold))
                    Text(L10n.string(message)).font(.footnote).foregroundColor(.secondary)
            }
            Spacer(minLength: 0)
        }
        .padding(12)
        .background(RoundedRectangle(cornerRadius: 12).fill(tint.opacity(0.12)))
    }
}
