//
//  OfflineSenseVoiceService.swift
//  SherpaOnnx (SecureTalk port — ios-swift target)
//
//  Transcribes a finite audio file with SenseVoice Small + Silero VAD,
//  reusing the exact same model config as the realtime simulate-streaming
//  pipeline (see SenseVoiceStreamingViewModel.swift).
//
//  Strategy:
//    1. Convert popular non-WAV media files (m4a/mp4/mov/mp3/caf/…) to a
//       temporary 16 kHz mono PCM WAV file, then load WAV samples
//       (sherpa-onnx requires 16 kHz).
//    2. Feed the buffer to Silero VAD in 512-sample windows.
//    3. For each finalized speech segment, decode it with the offline
//       SenseVoice recognizer and emit a transcript line. Optionally
//       prefix with [mm:ss] timestamps.
//
//  This is the iOS equivalent of SecureTalk macOS' `vad-with-offline-asr`
//  CLI tool — but now in-process, on-device, with the exact same model.
//

import AVFoundation
import Foundation

struct OfflineTranscriptLine: Identifiable, Equatable {
    let id = UUID()
    let startSeconds: Double
    let endSeconds: Double
    let text: String

    var timestampLabel: String {
        let s = Int(startSeconds)
        return String(format: "%02d:%02d", s / 60, s % 60)
    }
}

enum OfflineASRError: LocalizedError {
    case unsupportedFile
    case decodingFailed(String)
    case overDurationLimitWithoutMK21
    case cancelled

    var errorDescription: String? {
        switch self {
        case .unsupportedFile:
            return "Unable to read the selected audio file."
        case .decodingFailed(let why):
            return "Audio decoding failed: \(why)"
        case .overDurationLimitWithoutMK21:
            return ASRUsagePolicy.offlineLimitMessage
        case .cancelled:
            return "Transcription cancelled."
        }
    }
}

/// Off-main-thread, callback-driven offline transcriber.
final class OfflineSenseVoiceService {

    private let queue = DispatchQueue(
        label: "com.k2fsa.sherpa-onnx.offline-sensevoice",
        qos: .userInitiated
    )
    private let asrSampleRate: Double = 16000
    private let vadWindowSize: Int = 512
    private let cancelLock = NSLock()
    private var cancelled = false

    /// Lazily-built recognizer + VAD. Built on first use, then reused.
    /// We rebuild VAD between calls (cheap) but keep the recognizer.
    private var recognizer: SherpaOnnxOfflineRecognizer?

    func cancel() {
        cancelLock.lock()
        cancelled = true
        cancelLock.unlock()
    }

    private func resetCancellation() {
        cancelLock.lock()
        cancelled = false
        cancelLock.unlock()
    }

    private var isCancelled: Bool {
        cancelLock.lock()
        defer { cancelLock.unlock() }
        return cancelled
    }

    func transcribe(
        url: URL,
        onProgress: @escaping (Double) -> Void = { _ in },
        onPartial: @escaping (OfflineTranscriptLine) -> Void = { _ in },
        completion: @escaping (Result<[OfflineTranscriptLine], OfflineASRError>) -> Void
    ) {
        resetCancellation()
        queue.async { [weak self] in
            guard let self = self else { return }
            do {
                try self.preflightOfflineLimitIfNeeded(url: url)
                let samples = try self.load16kMonoFloat(url: url)
                if self.isCancelled { throw OfflineASRError.cancelled }
                let mk21Attached = MK21MicrophoneMonitor.shared.refresh(
                    context: "offline-post-decode",
                    prepareForInput: true
                )
                if !mk21Attached, ASRUsagePolicy.exceedsOfflineLimit(sampleCount: samples.count) {
                    throw OfflineASRError.overDurationLimitWithoutMK21
                }
                let lines = try self.runVADAndDecode(
                    samples: samples,
                    onProgress: onProgress,
                    onPartial: onPartial
                )
                DispatchQueue.main.async { completion(.success(lines)) }
            } catch let e as OfflineASRError {
                DispatchQueue.main.async { completion(.failure(e)) }
            } catch {
                DispatchQueue.main.async {
                    completion(.failure(.decodingFailed(error.localizedDescription)))
                }
            }
        }
    }

    // MARK: - Audio loading

    /// Fast metadata preflight for obvious over-limit media. The decoded
    /// 16 kHz sample count check in `transcribe` remains authoritative because
    /// some containers report missing or inaccurate durations.
    private func preflightOfflineLimitIfNeeded(url: URL) throws {
        guard !MK21MicrophoneMonitor.shared.refresh(
            context: "offline-preflight",
            prepareForInput: true
        ) else { return }
        let secured = url.startAccessingSecurityScopedResource()
        defer { if secured { url.stopAccessingSecurityScopedResource() } }

        let asset = AVURLAsset(url: url)
        guard let seconds = loadDurationSecondsIfAvailable(for: asset) else { return }
        if seconds.isFinite, seconds > ASRUsagePolicy.offlineLimitSeconds {
            throw OfflineASRError.overDurationLimitWithoutMK21
        }
    }

    private func loadDurationSecondsIfAvailable(for asset: AVURLAsset) -> Double? {
        let semaphore = DispatchSemaphore(value: 0)
        var seconds: Double?

        Task {
            if let duration = try? await asset.load(.duration) {
                seconds = CMTimeGetSeconds(duration)
            }
            semaphore.signal()
        }
        semaphore.wait()
        return seconds
    }

    /// Reads any audio file and returns 16 kHz mono Float32 samples in [-1, 1].
    ///
    /// Strategy:
    ///   1. Slurp the file into memory (more reliable than `AVAudioFile`'s
    ///      streaming reader on the iOS Simulator, which sometimes throws an
    ///      empty `_GenericObjCError` for perfectly valid WAV files).
    ///   2. If the bytes look like a RIFF/WAVE container, parse the header
    ///      and extract samples ourselves — handles 8/16/24/32-bit PCM and
    ///      32-bit IEEE float, mono or multi-channel, at any sample rate.
    ///   3. Otherwise (mp3, m4a/mp4, mov, caf, …), decode with AVFoundation,
    ///      write a temporary 16 kHz mono PCM WAV, then parse that WAV. This
    ///      gives the offline ASR pipeline one predictable input format while
    ///      still accepting iPhone/iPad recordings such as Voice Memos.
    private func load16kMonoFloat(url: URL) throws -> [Float] {
        let secured = url.startAccessingSecurityScopedResource()
        defer { if secured { url.stopAccessingSecurityScopedResource() } }

        let data: Data
        do { data = try Data(contentsOf: url, options: .mappedIfSafe) }
        catch {
            throw OfflineASRError.decodingFailed("read file: \(error.localizedDescription)")
        }

        if let wav = try Self.decodeWavToFloat(data: data) {
            return Self.toMono16k(
                samples: wav.samples,
                channels: wav.channels,
                sampleRate: wav.sampleRate,
                target: asrSampleRate
            )
        }

        let temporaryWavURL = try convertToTemporaryWav16kMono(url: url)
        defer { try? FileManager.default.removeItem(at: temporaryWavURL) }

        let wavData: Data
        do { wavData = try Data(contentsOf: temporaryWavURL, options: .mappedIfSafe) }
        catch {
            throw OfflineASRError.decodingFailed(
                "read temporary WAV: \(error.localizedDescription)"
            )
        }
        guard let wav = try Self.decodeWavToFloat(data: wavData) else {
            throw OfflineASRError.decodingFailed("temporary WAV is not a RIFF/WAVE file")
        }
        return Self.toMono16k(
            samples: wav.samples,
            channels: wav.channels,
            sampleRate: wav.sampleRate,
            target: asrSampleRate
        )
    }

    /// Converts a popular audio/movie container to a temporary 16 kHz mono
    /// 16-bit PCM WAV file. The caller owns and removes the returned URL.
    private func convertToTemporaryWav16kMono(url: URL) throws -> URL {
        if isCancelled { throw OfflineASRError.cancelled }

        let temporaryWavURL = FileManager.default.temporaryDirectory
            .appendingPathComponent("sherpa-onnx-offline-asr-\(UUID().uuidString)")
            .appendingPathExtension("wav")

        do {
            let samples = try decodePopularAudioTo16kMono(url: url)
            if isCancelled { throw OfflineASRError.cancelled }
            guard !samples.isEmpty else {
                throw OfflineASRError.decodingFailed("no audio samples decoded")
            }
            try Self.writePcm16Wav(
                samples: samples,
                sampleRate: Int(asrSampleRate),
                to: temporaryWavURL
            )
            return temporaryWavURL
        } catch {
            try? FileManager.default.removeItem(at: temporaryWavURL)
            throw error
        }
    }

    private func decodePopularAudioTo16kMono(url: URL) throws -> [Float] {
        do {
            return try decodeViaAVAudioFile(url: url)
        } catch {
            let avAudioFileError = error.localizedDescription
            do {
                return try decodeViaAVAssetReader(url: url)
            } catch {
                throw OfflineASRError.decodingFailed(
                    "unsupported audio format. AVAudioFile: \(avAudioFileError); " +
                    "AVAssetReader: \(error.localizedDescription)"
                )
            }
        }
    }

    /// AVAudioFile-backed fallback for compressed audio (mp3, m4a, caf, …).
    private func decodeViaAVAudioFile(url: URL) throws -> [Float] {
        let file: AVAudioFile
        do { file = try AVAudioFile(forReading: url) }
        catch {
            throw OfflineASRError.decodingFailed("AVAudioFile open: \(error.localizedDescription)")
        }

        let inputFormat = file.processingFormat
        guard let outputFormat = AVAudioFormat(
            commonFormat: .pcmFormatFloat32,
            sampleRate: asrSampleRate,
            channels: 1,
            interleaved: false
        ) else {
            throw OfflineASRError.decodingFailed("cannot construct 16k mono format")
        }
        guard let converter = AVAudioConverter(from: inputFormat, to: outputFormat) else {
            throw OfflineASRError.decodingFailed("AVAudioConverter init failed")
        }

        let frameCapacity: AVAudioFrameCount = 16384
        guard let inputBuffer = AVAudioPCMBuffer(
            pcmFormat: inputFormat, frameCapacity: frameCapacity
        ) else { throw OfflineASRError.unsupportedFile }

        var output: [Float] = []
        output.reserveCapacity(
            Int(Double(file.length) * (asrSampleRate / inputFormat.sampleRate)) + 16384
        )

        while true {
            if isCancelled { throw OfflineASRError.cancelled }
            do { try file.read(into: inputBuffer) }
            catch {
                throw OfflineASRError.decodingFailed(
                    "AVAudioFile read: \(error.localizedDescription)"
                )
            }
            if inputBuffer.frameLength == 0 { break }

            let outCapacity = AVAudioFrameCount(
                Double(inputBuffer.frameLength) * (asrSampleRate / inputFormat.sampleRate) + 1024
            )
            guard let outputBuffer = AVAudioPCMBuffer(
                pcmFormat: outputFormat, frameCapacity: outCapacity
            ) else { throw OfflineASRError.decodingFailed("output buffer alloc") }

            var consumed = false
            let inputBlock: AVAudioConverterInputBlock = { _, outStatus in
                if consumed {
                    outStatus.pointee = .noDataNow
                    return nil
                }
                consumed = true
                outStatus.pointee = .haveData
                return inputBuffer
            }
            var error: NSError?
            _ = converter.convert(to: outputBuffer, error: &error, withInputFrom: inputBlock)
            if let e = error {
                throw OfflineASRError.decodingFailed("AVAudioConverter: \(e.localizedDescription)")
            }
            let frames = Int(outputBuffer.frameLength)
            if frames > 0, let ch = outputBuffer.floatChannelData?[0] {
                output.append(contentsOf: UnsafeBufferPointer(start: ch, count: frames))
            }
        }
        return output
    }

    /// AVAssetReader fallback for movie containers with an audio track (mp4,
    /// mov, etc.) that `AVAudioFile` may not open directly.
    private func decodeViaAVAssetReader(url: URL) throws -> [Float] {
        let asset = AVURLAsset(url: url)
        let tracks = try loadAudioTracks(for: asset)
        guard let audioTrack = tracks.first else {
            throw OfflineASRError.decodingFailed("no audio track found")
        }

        let outputSettings: [String: Any] = [
            AVFormatIDKey: kAudioFormatLinearPCM,
            AVSampleRateKey: asrSampleRate,
            AVNumberOfChannelsKey: 1,
            AVLinearPCMBitDepthKey: 32,
            AVLinearPCMIsFloatKey: true,
            AVLinearPCMIsBigEndianKey: false,
            AVLinearPCMIsNonInterleaved: false
        ]

        let reader: AVAssetReader
        do { reader = try AVAssetReader(asset: asset) }
        catch {
            throw OfflineASRError.decodingFailed("AVAssetReader init: \(error.localizedDescription)")
        }

        let output = AVAssetReaderTrackOutput(track: audioTrack, outputSettings: outputSettings)
        output.alwaysCopiesSampleData = false
        guard reader.canAdd(output) else {
            throw OfflineASRError.decodingFailed("AVAssetReader cannot decode audio track")
        }
        reader.add(output)
        guard reader.startReading() else {
            throw OfflineASRError.decodingFailed(
                "AVAssetReader start: \(reader.error?.localizedDescription ?? "unknown error")"
            )
        }

        var samples: [Float] = []
        while reader.status == .reading {
            if isCancelled {
                reader.cancelReading()
                throw OfflineASRError.cancelled
            }
            guard let sampleBuffer = output.copyNextSampleBuffer() else { break }
            try appendFloat32Samples(from: sampleBuffer, to: &samples)
        }

        switch reader.status {
        case .completed, .reading:
            return samples
        case .cancelled:
            throw OfflineASRError.cancelled
        case .failed:
            throw OfflineASRError.decodingFailed(
                "AVAssetReader read: \(reader.error?.localizedDescription ?? "unknown error")"
            )
        default:
            throw OfflineASRError.decodingFailed("AVAssetReader ended unexpectedly")
        }
    }

    private func loadAudioTracks(for asset: AVURLAsset) throws -> [AVAssetTrack] {
        let semaphore = DispatchSemaphore(value: 0)
        var loadResult: Result<[AVAssetTrack], Error>?

        Task {
            do { loadResult = .success(try await asset.loadTracks(withMediaType: .audio)) }
            catch { loadResult = .failure(error) }
            semaphore.signal()
        }
        semaphore.wait()

        switch loadResult {
        case .success(let tracks):
            return tracks
        case .failure(let error):
            throw OfflineASRError.decodingFailed(
                "load audio tracks: \(error.localizedDescription)"
            )
        case .none:
            throw OfflineASRError.decodingFailed("load audio tracks: no result")
        }
    }

    private func appendFloat32Samples(
        from sampleBuffer: CMSampleBuffer,
        to samples: inout [Float]
    ) throws {
        guard let blockBuffer = CMSampleBufferGetDataBuffer(sampleBuffer) else { return }
        let byteCount = CMBlockBufferGetDataLength(blockBuffer)
        guard byteCount > 0 else { return }

        var bytes = [UInt8](repeating: 0, count: byteCount)
        let copyStatus = CMBlockBufferCopyDataBytes(
            blockBuffer,
            atOffset: 0,
            dataLength: byteCount,
            destination: &bytes
        )
        guard copyStatus == noErr else {
            throw OfflineASRError.decodingFailed("copy decoded audio bytes: OSStatus \(copyStatus)")
        }

        let formatDescription = CMSampleBufferGetFormatDescription(sampleBuffer)
        let streamDescription = formatDescription.flatMap {
            CMAudioFormatDescriptionGetStreamBasicDescription($0)?.pointee
        }
        let channelCount = max(Int(streamDescription?.mChannelsPerFrame ?? 1), 1)
        let bitsPerChannel = Int(streamDescription?.mBitsPerChannel ?? 32)
        let isFloat = streamDescription.map {
            ($0.mFormatFlags & kAudioFormatFlagIsFloat) != 0
        } ?? true

        if isFloat && bitsPerChannel == 32 {
            bytes.withUnsafeBytes { raw in
                let decoded = raw.bindMemory(to: Float.self)
                appendInterleaved(decoded, channels: channelCount, to: &samples)
            }
        } else if !isFloat && bitsPerChannel == 16 {
            bytes.withUnsafeBytes { raw in
                let decoded = raw.bindMemory(to: Int16.self)
                appendInterleaved(decoded, channels: channelCount, to: &samples)
            }
        } else {
            throw OfflineASRError.decodingFailed(
                "unsupported AVAssetReader PCM format: \(bitsPerChannel)-bit " +
                "\(isFloat ? "float" : "integer")"
            )
        }
    }

    private func appendInterleaved(
        _ decoded: UnsafeBufferPointer<Float>,
        channels: Int,
        to samples: inout [Float]
    ) {
        if channels <= 1 {
            samples.append(contentsOf: decoded)
        } else {
            let frames = decoded.count / channels
            let inv = 1.0 / Float(channels)
            for frame in 0..<frames {
                let base = frame * channels
                var sum: Float = 0
                for channel in 0..<channels { sum += decoded[base + channel] }
                samples.append(sum * inv)
            }
        }
    }

    private func appendInterleaved(
        _ decoded: UnsafeBufferPointer<Int16>,
        channels: Int,
        to samples: inout [Float]
    ) {
        let scale: Float = 1.0 / 32768.0
        if channels <= 1 {
            for sample in decoded { samples.append(Float(sample) * scale) }
        } else {
            let frames = decoded.count / channels
            let inv = scale / Float(channels)
            for frame in 0..<frames {
                let base = frame * channels
                var sum: Float = 0
                for channel in 0..<channels { sum += Float(decoded[base + channel]) }
                samples.append(sum * inv)
            }
        }
    }

    private static func writePcm16Wav(samples: [Float], sampleRate: Int, to url: URL) throws {
        let channelCount = 1
        let bitsPerSample = 16
        let bytesPerSample = bitsPerSample / 8
        let byteRate = sampleRate * channelCount * bytesPerSample
        let blockAlign = channelCount * bytesPerSample
        let dataByteCount = samples.count * bytesPerSample

        var data = Data()
        data.reserveCapacity(44 + dataByteCount)
        data.appendASCII("RIFF")
        data.appendLE32(UInt32(36 + dataByteCount))
        data.appendASCII("WAVE")
        data.appendASCII("fmt ")
        data.appendLE32(16)
        data.appendLE16(1)
        data.appendLE16(UInt16(channelCount))
        data.appendLE32(UInt32(sampleRate))
        data.appendLE32(UInt32(byteRate))
        data.appendLE16(UInt16(blockAlign))
        data.appendLE16(UInt16(bitsPerSample))
        data.appendASCII("data")
        data.appendLE32(UInt32(dataByteCount))

        for sample in samples {
            let clamped = min(max(sample, -1.0), 1.0)
            let scaled = clamped < 0 ? clamped * 32768.0 : clamped * 32767.0
            data.appendLE16(UInt16(bitPattern: Int16(scaled.rounded())))
        }

        do { try data.write(to: url, options: .atomic) }
        catch {
            throw OfflineASRError.decodingFailed(
                "write temporary WAV: \(error.localizedDescription)"
            )
        }
    }

    // MARK: - WAV decoding (RIFF/WAVE, no AVFoundation)

    private struct DecodedPCM {
        var samples: [Float]   // interleaved
        var channels: Int
        var sampleRate: Double
    }

    /// Returns nil if `data` is not a RIFF/WAVE file.
    /// Throws `OfflineASRError.decodingFailed` if it is WAVE but malformed.
    private static func decodeWavToFloat(data: Data) throws -> DecodedPCM? {
        guard data.count >= 44 else { return nil }
        let riff = data.prefix(4)
        let wave = data.subdata(in: 8..<12)
        guard
            riff == Data([0x52, 0x49, 0x46, 0x46]) /* "RIFF" */,
            wave == Data([0x57, 0x41, 0x56, 0x45]) /* "WAVE" */
        else { return nil }

        var offset = 12
        var fmtTag: UInt16 = 0
        var channels: UInt16 = 0
        var sampleRate: UInt32 = 0
        var bitsPerSample: UInt16 = 0
        var dataStart = -1
        var dataLength = 0
        var subFormatIsFloat = false

        while offset + 8 <= data.count {
            let id = data.subdata(in: offset ..< offset + 4)
            let size = data.readLE32(at: offset + 4)
            let bodyStart = offset + 8
            let bodyEnd = bodyStart + Int(size)
            if bodyEnd > data.count { break }

            if id == Data([0x66, 0x6d, 0x74, 0x20]) /* "fmt " */ {
                guard size >= 16 else {
                    throw OfflineASRError.decodingFailed("WAV fmt chunk too small")
                }
                fmtTag = data.readLE16(at: bodyStart + 0)
                channels = data.readLE16(at: bodyStart + 2)
                sampleRate = data.readLE32(at: bodyStart + 4)
                bitsPerSample = data.readLE16(at: bodyStart + 14)
                if fmtTag == 0xFFFE, size >= 40 {
                    let sub = data.readLE16(at: bodyStart + 24)
                    fmtTag = sub
                }
                subFormatIsFloat = (fmtTag == 3)
            } else if id == Data([0x64, 0x61, 0x74, 0x61]) /* "data" */ {
                dataStart = bodyStart
                dataLength = Int(size)
                break
            }
            offset = bodyEnd + (Int(size) & 1)
        }

        guard dataStart > 0, channels > 0, sampleRate > 0, bitsPerSample > 0 else {
            throw OfflineASRError.decodingFailed("WAV missing fmt/data chunk")
        }

        let bytesPerSample = Int(bitsPerSample) / 8
        let totalSamples = dataLength / bytesPerSample
        var floats = [Float](repeating: 0, count: totalSamples)

        try data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
            guard let base = raw.baseAddress else {
                throw OfflineASRError.decodingFailed("WAV buffer base nil")
            }
            let p = base.advanced(by: dataStart)

            switch (bitsPerSample, subFormatIsFloat) {
            case (16, false):
                let src = p.assumingMemoryBound(to: Int16.self)
                let scale: Float = 1.0 / 32768.0
                for i in 0..<totalSamples {
                    floats[i] = Float(src[i]) * scale
                }
            case (32, true):
                let src = p.assumingMemoryBound(to: Float.self)
                for i in 0..<totalSamples {
                    floats[i] = src[i]
                }
            case (32, false):
                let src = p.assumingMemoryBound(to: Int32.self)
                let scale: Float = 1.0 / Float(Int32.max)
                for i in 0..<totalSamples {
                    floats[i] = Float(src[i]) * scale
                }
            case (24, false):
                let src = p.assumingMemoryBound(to: UInt8.self)
                let scale: Float = 1.0 / Float(1 << 23)
                for i in 0..<totalSamples {
                    let b0 = Int32(src[i * 3 + 0])
                    let b1 = Int32(src[i * 3 + 1])
                    let b2 = Int32(src[i * 3 + 2])
                    var v = (b2 << 16) | (b1 << 8) | b0
                    if (v & 0x800000) != 0 { v |= ~0xFFFFFF }
                    floats[i] = Float(v) * scale
                }
            case (8, false):
                let src = p.assumingMemoryBound(to: UInt8.self)
                for i in 0..<totalSamples {
                    floats[i] = (Float(src[i]) - 128.0) / 128.0
                }
            default:
                throw OfflineASRError.decodingFailed(
                    "Unsupported WAV: \(bitsPerSample)-bit \(subFormatIsFloat ? "float" : "PCM")"
                )
            }
        }

        return DecodedPCM(
            samples: floats,
            channels: Int(channels),
            sampleRate: Double(sampleRate)
        )
    }

    /// Down-mix to mono and resample (linear) to the target sample rate.
    private static func toMono16k(
        samples: [Float],
        channels: Int,
        sampleRate: Double,
        target: Double
    ) -> [Float] {
        let mono: [Float]
        if channels <= 1 {
            mono = samples
        } else {
            let frames = samples.count / channels
            var out = [Float](repeating: 0, count: frames)
            let inv = 1.0 / Float(channels)
            for f in 0..<frames {
                var acc: Float = 0
                let base = f * channels
                for c in 0..<channels { acc += samples[base + c] }
                out[f] = acc * inv
            }
            mono = out
        }
        if abs(sampleRate - target) < 0.5 { return mono }
        let ratio = target / sampleRate
        let outCount = Int(Double(mono.count) * ratio)
        guard outCount > 1, mono.count > 1 else { return mono }
        var resampled = [Float](repeating: 0, count: outCount)
        let step = sampleRate / target
        for i in 0..<outCount {
            let pos = Double(i) * step
            let i0 = Int(pos)
            let frac = Float(pos - Double(i0))
            let i1 = min(i0 + 1, mono.count - 1)
            resampled[i] = mono[i0] * (1 - frac) + mono[i1] * frac
        }
        return resampled
    }

    // MARK: - VAD + decode

    private func runVADAndDecode(
        samples: [Float],
        onProgress: @escaping (Double) -> Void,
        onPartial: @escaping (OfflineTranscriptLine) -> Void
    ) throws -> [OfflineTranscriptLine] {
        if recognizer == nil { recognizer = createSenseVoiceRecognizer() }
        guard let recognizer = recognizer else {
            throw OfflineASRError.decodingFailed("recognizer init")
        }
        let vad = createSileroVad(bufferSizeInSeconds: 30)

        var offset = 0
        var lines: [OfflineTranscriptLine] = []

        while offset + vadWindowSize <= samples.count {
            if isCancelled { throw OfflineASRError.cancelled }
            let chunk = Array(samples[offset ..< offset + vadWindowSize])
            vad.acceptWaveform(samples: chunk)
            offset += vadWindowSize

            // Drain any ready segments to keep the VAD buffer bounded.
            while !vad.isEmpty() {
                if isCancelled { throw OfflineASRError.cancelled }
                let segment = vad.front()
                vad.pop()
                let line = decodeSegment(segment, recognizer: recognizer)
                if let line = line {
                    lines.append(line)
                    DispatchQueue.main.async { onPartial(line) }
                }
            }

            if offset % (vadWindowSize * 32) == 0 {
                let p = Double(offset) / Double(samples.count)
                DispatchQueue.main.async { onProgress(p) }
            }
        }

        // Flush any remaining audio so trailing speech is finalized.
        if isCancelled { throw OfflineASRError.cancelled }
        vad.flush()
        while !vad.isEmpty() {
            if isCancelled { throw OfflineASRError.cancelled }
            let segment = vad.front()
            vad.pop()
            if let line = decodeSegment(segment, recognizer: recognizer) {
                lines.append(line)
                DispatchQueue.main.async { onPartial(line) }
            }
        }
        DispatchQueue.main.async { onProgress(1.0) }
        return lines
    }

    private func decodeSegment(
        _ segment: SherpaOnnxSpeechSegmentWrapper,
        recognizer: SherpaOnnxOfflineRecognizer
    ) -> OfflineTranscriptLine? {
        let result = recognizer.decode(samples: segment.samples)
        let text = result.text
        guard !text.isEmpty else { return nil }
        let converted = Self.toTraditionalChinese(text)
        let start = Double(segment.start) / asrSampleRate
        let end = start + Double(segment.samples.count) / asrSampleRate
        return OfflineTranscriptLine(startSeconds: start, endSeconds: end, text: converted)
    }

    /// Convert any Simplified Chinese characters to Traditional Chinese using
    /// Foundation's built-in Hans→Hant transform. Non-Chinese characters
    /// pass through unchanged.
    private static func toTraditionalChinese(_ s: String) -> String {
        guard !s.isEmpty else { return s }
        return s.applyingTransform(StringTransform("Hans-Hant"), reverse: false) ?? s
    }
}

// MARK: - Little-endian Data accessors used by the WAV parser.

private extension Data {
    mutating func appendASCII(_ value: String) {
        append(contentsOf: value.utf8)
    }

    mutating func appendLE16(_ value: UInt16) {
        var littleEndian = value.littleEndian
        Swift.withUnsafeBytes(of: &littleEndian) { append(contentsOf: $0) }
    }

    mutating func appendLE32(_ value: UInt32) {
        var littleEndian = value.littleEndian
        Swift.withUnsafeBytes(of: &littleEndian) { append(contentsOf: $0) }
    }

    func readLE16(at offset: Int) -> UInt16 {
        let lo = UInt16(self[self.startIndex + offset])
        let hi = UInt16(self[self.startIndex + offset + 1])
        return lo | (hi << 8)
    }
    func readLE32(at offset: Int) -> UInt32 {
        let b0 = UInt32(self[self.startIndex + offset])
        let b1 = UInt32(self[self.startIndex + offset + 1])
        let b2 = UInt32(self[self.startIndex + offset + 2])
        let b3 = UInt32(self[self.startIndex + offset + 3])
        return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
    }
}
