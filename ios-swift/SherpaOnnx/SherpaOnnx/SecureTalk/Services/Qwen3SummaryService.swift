//
//  Qwen3SummaryService.swift
//  SherpaOnnx (SecureTalk port)
//
//  Swift wrapper around the native sherpa-onnx Qwen3 summary C API.
//  The app is expected to bundle:
//    small.bin
//    small.bin.tokenizer
//    small.bin.template
//    small.bin.template.with-system
//

import Foundation
import OSLog

enum SecureTalkSummaryLog {
    private static let logger = Logger(
        subsystem: Bundle.main.bundleIdentifier ?? "com.k2fsa.sherpa-onnx",
        category: "Qwen3Summary"
    )

    static func info(_ message: String) {
        logger.info("\(message, privacy: .public)")
    }

    static func warning(_ message: String) {
        logger.warning("\(message, privacy: .public)")
    }

    static func error(_ message: String) {
        logger.error("\(message, privacy: .public)")
    }
}

enum Qwen3SummaryFinishReason: Int32 {
    case eos = 0
    case maxTokens = 1
    case cancelled = 2
    case error = 3

    var label: String {
        switch self {
        case .eos: return "EOS"
        case .maxTokens: return "MAX_TOKENS"
        case .cancelled: return "CANCELLED"
        case .error: return "ERROR"
        }
    }
}

private enum Qwen3SummaryNativePhase {
    static let renderPrompt = Int32(SHERPA_ONNX_QWEN3_SUMMARY_PHASE_RENDER_PROMPT)
    static let tokenize = Int32(SHERPA_ONNX_QWEN3_SUMMARY_PHASE_TOKENIZE)
    static let prefill = Int32(SHERPA_ONNX_QWEN3_SUMMARY_PHASE_PREFILL)
    static let generate = Int32(SHERPA_ONNX_QWEN3_SUMMARY_PHASE_GENERATE)
    static let finish = Int32(SHERPA_ONNX_QWEN3_SUMMARY_PHASE_FINISH)

    static func label(_ phase: Int32) -> String {
        switch phase {
        case renderPrompt: return "render_prompt"
        case tokenize: return "tokenize"
        case prefill: return "prefill"
        case generate: return "generate"
        case finish: return "finish"
        default: return "unknown(\(phase))"
        }
    }
}

struct Qwen3SummaryOptions {
    var contextLength: Int32 = 4_096
    var maxNewTokens: Int32 = 512
    var numThreads: Int32 = Int32(max(1, min(ProcessInfo.processInfo.activeProcessorCount, 4)))
    var temperature: Float = 0.0
    var topP: Float = 1.0
    var seed: UInt64 = 0
    var enableThinking: Bool = false
    var debug: Bool = false
    var maxTranscriptCharacters: Int = 2_400

    static let `default` = Qwen3SummaryOptions()
}

struct Qwen3SummaryOutput {
    let text: String
    let finishReason: Qwen3SummaryFinishReason
    let promptTokens: Int
    let generatedTokens: Int
    let elapsedMilliseconds: Double
}

enum Qwen3SummaryServiceError: LocalizedError, Equatable {
    case missingAssets([String])
    case emptyTranscript
    case createFailed(String)
    case generateFailed(String)
    case cancelled

    var errorDescription: String? {
        switch self {
        case .missingAssets(let names):
          return L10n.format("找不到 Qwen3 摘要模型資源：%@。請將 small.bin 與相關 tokenizer/template 檔案直接加入 App Bundle。", names.joined(separator: ", "))
        case .emptyTranscript:
          return L10n.string("尚無可摘要的逐字稿。")
        case .createFailed(let message):
          return L10n.format("建立 Qwen3 摘要模型失敗：%@", message)
        case .generateFailed(let message):
          return L10n.format("Qwen3 摘要生成失敗：%@", message)
        case .cancelled:
          return L10n.string("摘要生成已取消。")
        }
    }
}

private final class Qwen3SummaryCallbackBox {
    private let lock = NSLock()
    private var cancelled = false
    private var pieceCount = 0
    private var streamedCharacters = 0
    private var firstPieceLogged = false
    private var lastProgressPhase: Int32 = -1
    private var lastProgressCurrent = -1
    let onPiece: (String) -> Void
    let onPrefillProgress: ((Double) -> Void)?

    init(
        onPiece: @escaping (String) -> Void,
        onPrefillProgress: ((Double) -> Void)? = nil
    ) {
        self.onPiece = onPiece
        self.onPrefillProgress = onPrefillProgress
    }

    func cancel() {
        lock.lock()
        cancelled = true
        let pieces = pieceCount
        let characters = streamedCharacters
        lock.unlock()
        SecureTalkSummaryLog.info("cancel requested for active summary stream; pieces=\(pieces), chars=\(characters)")
    }

    func recordPiece(_ text: String) {
        lock.lock()
        pieceCount += 1
        streamedCharacters += text.count
        let shouldLogFirst = !firstPieceLogged
        if shouldLogFirst { firstPieceLogged = true }
        let pieces = pieceCount
        let characters = streamedCharacters
        let shouldLogProgress = pieces % 25 == 0 || characters % 1_000 < text.count
        lock.unlock()

        if shouldLogFirst {
            SecureTalkSummaryLog.info("first summary stream piece received; chars=\(text.count)")
        } else if shouldLogProgress {
            SecureTalkSummaryLog.info("summary streaming progress; pieces=\(pieces), chars=\(characters)")
        }
    }

    func recordProgress(phase: Int32, current: Int32, total: Int32) {
        lock.lock()
        let shouldLogPhase = phase != lastProgressPhase
        let shouldLogProgress = Int(current) != lastProgressCurrent
        lastProgressPhase = phase
        lastProgressCurrent = Int(current)
        lock.unlock()

        guard shouldLogPhase || shouldLogProgress else { return }

        if phase == Qwen3SummaryNativePhase.renderPrompt {
            SecureTalkSummaryLog.info("native progress: rendering prompt")
        } else if phase == Qwen3SummaryNativePhase.tokenize {
            if current == 0 {
                SecureTalkSummaryLog.info("native progress: tokenizing prompt; tokenCapacity=\(total)")
            } else {
                SecureTalkSummaryLog.info("native progress: tokenized prompt; promptTokens=\(current), context=\(total)")
            }
        } else if phase == Qwen3SummaryNativePhase.prefill {
            let percent = total > 0 ? Double(current) / Double(total) * 100.0 : 0.0
            SecureTalkSummaryLog.info("native progress: prefill \(current)/\(total) (\(String(format: "%.0f", percent))%)")
            let progress = total > 0 ? min(1.0, max(0.0, Double(current) / Double(total))) : 0.0
            if let onPrefillProgress {
                DispatchQueue.main.async { onPrefillProgress(progress) }
            }
        } else if phase == Qwen3SummaryNativePhase.finish {
            SecureTalkSummaryLog.info("native progress: finished; generated=\(current)/\(total)")
        } else if phase != Qwen3SummaryNativePhase.generate {
            SecureTalkSummaryLog.info("native progress: phase=\(Qwen3SummaryNativePhase.label(phase)), current=\(current), total=\(total)")
        }
    }

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }
}

private let qwen3SummaryCallback: SherpaOnnxQwen3SummaryCallback = { piece, userData in
    guard let userData else { return 0 }
    let box = Unmanaged<Qwen3SummaryCallbackBox>
        .fromOpaque(userData)
        .takeUnretainedValue()

    if let piece, let text = String(validatingUTF8: piece), !text.isEmpty {
        box.recordPiece(text)
        DispatchQueue.main.async { box.onPiece(text) }
    }
    return box.isCancelled ? 1 : 0
}

private let qwen3SummaryProgressCallback: SherpaOnnxQwen3SummaryProgressCallback = { phase, current, total, piece, userData in
    guard let userData else { return 0 }
    let box = Unmanaged<Qwen3SummaryCallbackBox>
        .fromOpaque(userData)
        .takeUnretainedValue()

    if phase == Qwen3SummaryNativePhase.generate,
       let piece,
       let text = String(validatingUTF8: piece),
       !text.isEmpty {
        box.recordPiece(text)
        DispatchQueue.main.async { box.onPiece(text) }
    } else {
        box.recordProgress(phase: phase, current: current, total: total)
    }

    return box.isCancelled ? 1 : 0
}

final class Qwen3SummaryService {
    private let queue = DispatchQueue(label: "com.k2fsa.sherpa-onnx.qwen3-summary", qos: .userInitiated)
    private let lock = NSLock()
    private var summary: OpaquePointer?
    private var currentCallbackBox: Qwen3SummaryCallbackBox?
    private var loadedOptions = Qwen3SummaryOptions.default

    deinit {
        if let summary { SherpaOnnxDestroyQwen3Summary(summary) }
    }

    func missingAssetNames(options: Qwen3SummaryOptions = .default) -> [String] {
        let required = requiredAssetRelativePaths(enableThinking: options.enableThinking)
        return required.filter { Bundle.main.path(forResource: $0, ofType: nil) == nil }
    }

    func isReadyToLoad(options: Qwen3SummaryOptions = .default) -> Bool {
        missingAssetNames(options: options).isEmpty
    }

    func generate(
        transcript: String,
        options: Qwen3SummaryOptions = .default,
        onPiece: @escaping (String) -> Void,
        onPrefillProgress: ((Double) -> Void)? = nil,
        completion: @escaping (Result<Qwen3SummaryOutput, Qwen3SummaryServiceError>) -> Void
    ) {
        let transcript = transcript.trimmingCharacters(in: .whitespacesAndNewlines)
        SecureTalkSummaryLog.info("summary generate requested; transcriptChars=\(transcript.count), maxNewTokens=\(options.maxNewTokens), contextLength=\(options.contextLength), threads=\(options.numThreads), thinking=\(options.enableThinking)")
        guard !transcript.isEmpty else {
            SecureTalkSummaryLog.warning("summary generate rejected: empty transcript")
            DispatchQueue.main.async { completion(.failure(.emptyTranscript)) }
            return
        }

        let computeTranscript = Self.limitTranscriptForCompute(
            transcript,
            maxCharacters: options.maxTranscriptCharacters
        )
        if computeTranscript.count < transcript.count {
            SecureTalkSummaryLog.info("summary transcript capped for faster prefill; originalChars=\(transcript.count), computeChars=\(computeTranscript.count)")
        }

        let missing = missingAssetNames(options: options)
        guard missing.isEmpty else {
            SecureTalkSummaryLog.error("summary generate rejected: missing assets=\(missing.joined(separator: ","))")
            DispatchQueue.main.async { completion(.failure(.missingAssets(missing))) }
            return
        }

        queue.async { [weak self] in
            guard let self = self else { return }
            let startedAt = Date()
            SecureTalkSummaryLog.info("summary worker started")
            do {
                let handle = try self.ensureSummaryLoaded(options: options)
                let output = try self.runGenerate(
                    handle: handle,
                    transcript: computeTranscript,
                    options: options,
                    onPiece: onPiece,
                    onPrefillProgress: onPrefillProgress
                )
                let wallMs = Date().timeIntervalSince(startedAt) * 1000.0
                SecureTalkSummaryLog.info("summary worker completed; finish=\(output.finishReason.label), promptTokens=\(output.promptTokens), generatedTokens=\(output.generatedTokens), nativeMs=\(String(format: "%.0f", output.elapsedMilliseconds)), wallMs=\(String(format: "%.0f", wallMs))")
                DispatchQueue.main.async { completion(.success(output)) }
            } catch let error as Qwen3SummaryServiceError {
                SecureTalkSummaryLog.error("summary worker failed: \(error.localizedDescription)")
                DispatchQueue.main.async { completion(.failure(error)) }
            } catch {
                SecureTalkSummaryLog.error("summary worker failed with unexpected error: \(error.localizedDescription)")
                DispatchQueue.main.async { completion(.failure(.generateFailed(error.localizedDescription))) }
            }
        }
    }

    func cancel() {
        SecureTalkSummaryLog.info("summary service cancel invoked")
        lock.lock()
        let handle = summary
        currentCallbackBox?.cancel()
        lock.unlock()

        if let handle { SherpaOnnxQwen3SummaryCancel(handle) }
    }

    private func requiredAssetRelativePaths(enableThinking: Bool) -> [String] {
        var files = [
            "small.bin",
            "small.bin.tokenizer",
            "small.bin.template",
            "small.bin.template.with-system"
        ]
        if enableThinking {
            files.append("small.bin.template.with-thinking")
            files.append("small.bin.template.with-system-and-thinking")
        }
        return files
    }

    private func modelPath() throws -> String {
        if let path = Bundle.main.path(forResource: "small", ofType: "bin") {
            return path
        }
        throw Qwen3SummaryServiceError.missingAssets(["small.bin"])
    }

    private func ensureSummaryLoaded(options: Qwen3SummaryOptions) throws -> OpaquePointer {
        lock.lock()
        if let summary, loadedOptions.compatibleForLoadedModel(with: options) {
            lock.unlock()
            SecureTalkSummaryLog.info("reusing loaded Qwen3 summary model")
            return summary
        }
        let oldSummary = summary
        summary = nil
        lock.unlock()

        if let oldSummary {
            SecureTalkSummaryLog.info("destroying previous Qwen3 summary model because load options changed")
            SherpaOnnxDestroyQwen3Summary(oldSummary)
        }

        let path = try modelPath()
        let loadStartedAt = Date()
        SecureTalkSummaryLog.info("loading Qwen3 summary model; file=\((path as NSString).lastPathComponent), contextLength=\(options.contextLength), maxNewTokens=\(options.maxNewTokens), threads=\(options.numThreads), temperature=\(options.temperature), topP=\(options.topP), thinking=\(options.enableThinking)")
        let created = path.withCString { modelPtr -> OpaquePointer? in
            var config = SherpaOnnxQwen3SummaryConfig()
            config.model_path = modelPtr
            config.tokenizer_path = nil
            config.template_base_path = nil
            config.context_length = options.contextLength
            config.max_new_tokens = options.maxNewTokens
            config.num_threads = options.numThreads
            config.temperature = options.temperature
            config.top_p = options.topP
            config.seed = options.seed
            config.enable_thinking = options.enableThinking ? 1 : 0
            config.debug = options.debug ? 1 : 0
            return SherpaOnnxCreateQwen3Summary(&config)
        }

        guard let created else {
            SecureTalkSummaryLog.error("Qwen3 summary model creation failed")
            throw Qwen3SummaryServiceError.createFailed("請確認 small.bin、tokenizer 與 template 檔案均已加入 Copy Bundle Resources。")
        }

        lock.lock()
        summary = created
        loadedOptions = options
        lock.unlock()
        SecureTalkSummaryLog.info("Qwen3 summary model loaded; elapsedMs=\(String(format: "%.0f", Date().timeIntervalSince(loadStartedAt) * 1000.0))")
        return created
    }

    private func runGenerate(
        handle: OpaquePointer,
        transcript: String,
        options: Qwen3SummaryOptions,
        onPiece: @escaping (String) -> Void,
        onPrefillProgress: ((Double) -> Void)?
    ) throws -> Qwen3SummaryOutput {
        let instruction = Self.defaultInstruction
        let systemPrompt = Self.defaultSystemPrompt
        let callbackBox = Qwen3SummaryCallbackBox(
            onPiece: onPiece,
            onPrefillProgress: onPrefillProgress
        )
        let unmanaged = Unmanaged.passRetained(callbackBox)
        defer { unmanaged.release() }
        SecureTalkSummaryLog.info("native summary generation starting; transcriptChars=\(transcript.count), instructionChars=\(instruction.count), systemPromptChars=\(systemPrompt.count)")

        lock.lock()
        currentCallbackBox = callbackBox
        lock.unlock()

        defer {
            lock.lock()
            if currentCallbackBox === callbackBox { currentCallbackBox = nil }
            lock.unlock()
        }

        let resultPtr = transcript.withCString { textPtr in
            systemPrompt.withCString { systemPtr in
                instruction.withCString { instructionPtr -> UnsafePointer<SherpaOnnxQwen3SummaryResult>? in
                    var request = SherpaOnnxQwen3SummaryRequest()
                    request.text = textPtr
                    request.system_prompt = systemPtr
                    request.instruction = instructionPtr
                    request.max_new_tokens = options.maxNewTokens
                    request.temperature = options.temperature
                    request.top_p = options.topP
                    request.seed = options.seed
                    request.enable_streaming = 1
                    return SherpaOnnxQwen3SummaryGenerateWithProgressCallback(
                        handle,
                        &request,
                        qwen3SummaryProgressCallback,
                        unmanaged.toOpaque()
                    )
                }
            }
        }

        guard let resultPtr else {
            SecureTalkSummaryLog.error("native summary generation returned nil result")
            throw Qwen3SummaryServiceError.generateFailed("C API returned nil result")
        }
        defer { SherpaOnnxDestroyQwen3SummaryResult(resultPtr) }

        let result = resultPtr.pointee
        let text = result.text.map { String(cString: $0) } ?? ""
        let message = result.error_message.map { String(cString: $0) } ?? ""
        let reason = Qwen3SummaryFinishReason(rawValue: result.finish_reason) ?? .error
        SecureTalkSummaryLog.info("native summary generation finished; finish=\(reason.label), errorCode=\(result.error_code), promptTokens=\(result.prompt_tokens), generatedTokens=\(result.generated_tokens), elapsedMs=\(String(format: "%.0f", result.elapsed_ms)), outputChars=\(text.count)")

        if reason == .cancelled {
            SecureTalkSummaryLog.warning("native summary generation cancelled")
            throw Qwen3SummaryServiceError.cancelled
        }
        if result.error_code != 0 || reason == .error {
            SecureTalkSummaryLog.error("native summary generation failed; errorCode=\(result.error_code), message=\(message)")
            throw Qwen3SummaryServiceError.generateFailed(message.isEmpty ? "unknown error" : message)
        }

        return Qwen3SummaryOutput(
            text: text.trimmingCharacters(in: .whitespacesAndNewlines),
            finishReason: reason,
            promptTokens: Int(result.prompt_tokens),
            generatedTokens: Int(result.generated_tokens),
            elapsedMilliseconds: result.elapsed_ms
        )
    }

    private static let defaultSystemPrompt = ""

    private static let defaultInstruction = "你是一個中文語音紀錄總結專家，用繁體中文生成總結以及摘要，內容意義必須通順能了解，不需結尾提示進一步動作。以下是語音記錄的逐字稿:"

    private static func limitTranscriptForCompute(_ transcript: String, maxCharacters: Int) -> String {
        guard maxCharacters > 0, transcript.count > maxCharacters else { return transcript }

        let headCount = max(1, Int(Double(maxCharacters) * 0.65))
        let tailCount = max(1, maxCharacters - headCount)
        let headEnd = transcript.index(transcript.startIndex, offsetBy: headCount)
        let tailStart = transcript.index(transcript.endIndex, offsetBy: -tailCount)
        return String(transcript[..<headEnd])
            + "\n…（中間逐字稿已省略以加速本機摘要）…\n"
            + String(transcript[tailStart...])
    }
}

private extension Qwen3SummaryOptions {
    func compatibleForLoadedModel(with other: Qwen3SummaryOptions) -> Bool {
        contextLength == other.contextLength &&
        numThreads == other.numThreads &&
        enableThinking == other.enableThinking &&
        debug == other.debug
    }
}
