//
//  SummaryViewModel.swift
//  SherpaOnnx (SecureTalk port)
//

import Combine
import Foundation

enum SummaryGenerationPhase: Equatable {
    case idle
    case missingModel(String)
    case ready
    case generating
    case cancelling
    case completed
    case failed(String)
    case unsupportedDevice(String)

    var isWorking: Bool {
        switch self {
        case .generating, .cancelling: return true
        default: return false
        }
    }

    var statusText: String {
        switch self {
        case .idle: return L10n.string("等待逐字稿")
        case .missingModel: return L10n.string("缺少模型資源")
        case .ready: return L10n.string("準備產生摘要")
        case .generating: return L10n.string("正在產生摘要…")
        case .cancelling: return L10n.string("正在取消…")
        case .completed: return L10n.string("摘要完成")
        case .failed: return L10n.string("摘要失敗")
        case .unsupportedDevice: return L10n.string("此裝置不支援本機摘要")
        }
    }
}

private extension SummaryGenerationPhase {
    var logLabel: String {
        switch self {
        case .idle: return "idle"
        case .missingModel(let details): return "missingModel(\(details))"
        case .ready: return "ready"
        case .generating: return "generating"
        case .cancelling: return "cancelling"
        case .completed: return "completed"
        case .failed(let message): return "failed(\(message))"
        case .unsupportedDevice(let message): return "unsupportedDevice(\(message))"
        }
    }
}

final class SummaryViewModel: ObservableObject {
    @Published private(set) var phase: SummaryGenerationPhase = .idle {
        didSet {
            if oldValue != phase {
                SecureTalkSummaryLog.info("summary view model phase changed: \(oldValue.logLabel) -> \(phase.logLabel)")
            }
        }
    }
    @Published private(set) var summaryText: String = ""
    @Published private(set) var compressedTranscript: String = ""
    @Published private(set) var metadataText: String = ""
    @Published private(set) var prefillProgress: Double?
    @Published private(set) var missingAssets: [String] = []

    private let service: Qwen3SummaryService
    private let compressor: TranscriptCompressor
    private let devicePolicy: DeviceCapabilityPolicy
    private var lines: [OfflineTranscriptLine] = []
    private var generationID = 0

    init(
        service: Qwen3SummaryService = Qwen3SummaryService(),
        compressor: TranscriptCompressor = TranscriptCompressor(),
        devicePolicy: DeviceCapabilityPolicy = .current
    ) {
        self.service = service
        self.compressor = compressor
        self.devicePolicy = devicePolicy
        refreshModelState()
    }

    var canGenerate: Bool {
        devicePolicy.isLocalSummaryCapable && !lines.isEmpty && missingAssets.isEmpty && !phase.isWorking
    }

    var localSummaryUnsupportedMessage: String? {
        devicePolicy.isLocalSummaryCapable ? nil : devicePolicy.localSummaryUnavailableMessage
    }

    var canCancel: Bool {
        if case .generating = phase { return true }
        return false
    }

    var isWorking: Bool { phase.isWorking }

    var transcriptLineCount: Int { lines.count }

    func updateTranscript(_ newLines: [OfflineTranscriptLine]) {
        SecureTalkSummaryLog.info("summary transcript updated; oldLines=\(lines.count), newLines=\(newLines.count)")
        lines = newLines
        refreshModelState()
        if newLines.isEmpty {
            if summaryText.isEmpty && !phase.isWorking {
                phase = missingAssets.isEmpty ? .idle : .missingModel(missingAssets.joined(separator: ", "))
            }
        } else if !phase.isWorking && summaryText.isEmpty {
            phase = missingAssets.isEmpty ? .ready : .missingModel(missingAssets.joined(separator: ", "))
        }
    }

    func refreshModelState() {
        if !devicePolicy.isLocalSummaryCapable {
            missingAssets = []
            if !phase.isWorking {
                phase = .unsupportedDevice(devicePolicy.localSummaryUnavailableMessage)
            }
            return
        }

        missingAssets = service.missingAssetNames()
        if missingAssets.isEmpty {
            SecureTalkSummaryLog.info("summary model asset check passed")
        } else {
            SecureTalkSummaryLog.warning("summary model asset check missing=\(missingAssets.joined(separator: ","))")
        }
        if !missingAssets.isEmpty && !phase.isWorking {
            phase = .missingModel(missingAssets.joined(separator: ", "))
        } else if missingAssets.isEmpty && !phase.isWorking {
            phase = lines.isEmpty ? .idle : .ready
        }
    }

    func generate() {
        SecureTalkSummaryLog.info("summary generate tapped; lines=\(lines.count), canGenerate=\(canGenerate)")
        guard devicePolicy.isLocalSummaryCapable else {
            SecureTalkSummaryLog.warning("summary generate aborted in view model: unsupported device=\(devicePolicy.modelIdentifier)")
            phase = .unsupportedDevice(devicePolicy.localSummaryUnavailableMessage)
            return
        }

        guard !lines.isEmpty else {
            SecureTalkSummaryLog.warning("summary generate aborted in view model: no transcript lines")
            phase = .failed(Qwen3SummaryServiceError.emptyTranscript.localizedDescription)
            return
        }

        refreshModelState()
        guard missingAssets.isEmpty else {
            SecureTalkSummaryLog.warning("summary generate aborted in view model: missing assets=\(missingAssets.joined(separator: ","))")
            phase = .missingModel(missingAssets.joined(separator: ", "))
            return
        }

        generationID += 1
        let currentID = generationID
        let transcript = compressor.compress(lines)
        SecureTalkSummaryLog.info("summary transcript compressed; generationID=\(currentID), inputLines=\(lines.count), compressedChars=\(transcript.count)")
        compressedTranscript = transcript
        summaryText = ""
        metadataText = ""
        prefillProgress = 0.0
        phase = .generating

        service.generate(
            transcript: transcript,
            onPiece: { [weak self] piece in
                guard let self = self else { return }
                guard self.generationID == currentID else {
                    SecureTalkSummaryLog.warning("ignored stale summary stream piece; callbackID=\(currentID), activeID=\(self.generationID), pieceChars=\(piece.count)")
                    return
                }
                self.prefillProgress = 1.0
                self.summaryText += piece
            },
            onPrefillProgress: { [weak self] progress in
                guard let self = self else { return }
                guard self.generationID == currentID else {
                    SecureTalkSummaryLog.warning("ignored stale summary prefill progress; callbackID=\(currentID), activeID=\(self.generationID), progress=\(String(format: "%.2f", progress))")
                    return
                }
                self.prefillProgress = min(1.0, max(0.0, progress))
            },
            completion: { [weak self] result in
                guard let self = self else { return }
                guard self.generationID == currentID else {
                    SecureTalkSummaryLog.warning("ignored stale summary completion; callbackID=\(currentID), activeID=\(self.generationID)")
                    return
                }
                switch result {
                case .success(let output):
                    self.prefillProgress = nil
                    self.summaryText = output.text.isEmpty ? self.summaryText : output.text
                    self.metadataText = "prompt=\(output.promptTokens), generated=\(output.generatedTokens), finish=\(output.finishReason.label), elapsed=\(String(format: "%.0f", output.elapsedMilliseconds)) ms"
                    SecureTalkSummaryLog.info("summary generation completed in view model; generationID=\(currentID), outputChars=\(self.summaryText.count), \(self.metadataText)")
                    self.phase = .completed
                case .failure(let error):
                    self.prefillProgress = nil
                    SecureTalkSummaryLog.warning("summary generation failed in view model; generationID=\(currentID), error=\(error.localizedDescription)")
                    if error == .cancelled {
                        self.phase = .idle
                    } else if case .missingAssets(let names) = error {
                        self.missingAssets = names
                        self.phase = .missingModel(names.joined(separator: ", "))
                    } else {
                        self.phase = .failed(error.localizedDescription)
                    }
                }
            }
        )
    }

    func cancel() {
        guard canCancel else { return }
        SecureTalkSummaryLog.info("summary cancel tapped; generationID=\(generationID)")
        phase = .cancelling
        service.cancel()
    }

    func clear() {
        SecureTalkSummaryLog.info("summary clear tapped; oldGenerationID=\(generationID), summaryChars=\(summaryText.count)")
        generationID += 1
        service.cancel()
        summaryText = ""
        compressedTranscript = ""
        metadataText = ""
        prefillProgress = nil
        refreshModelState()
    }
}
