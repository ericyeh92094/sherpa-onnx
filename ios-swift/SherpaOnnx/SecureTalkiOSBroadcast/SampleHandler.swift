//
//  SampleHandler.swift
//  SherpaOnnxBroadcast (Broadcast Upload Extension target)
//
//  Receives every audio frame the system mixes for foreground apps
//  (`.audioApp`) — YouTube, Safari, Music, etc. — converts to mono 16 kHz
//  Float32, and pushes into the App-Group ring buffer for the main app to
//  consume and transcribe in real time.
//
//  Notes / constraints:
//    * Extensions get a hard 50 MB memory cap. We avoid allocations on the
//      hot path (a single AVAudioConverter + reusable PCM buffers).
//    * `processSampleBuffer(.audioApp)` already arrives at hardware rate
//      (typically 44.1 / 48 kHz, stereo Float32). We resample once with
//      AVAudioConverter and downmix to mono.
//    * Mic samples (`.audioMic`) are intentionally ignored here — the
//      main app's "Microphone" mode handles those via its own AVAudioEngine.
//    * No video frames are processed; we don't need them for ASR.
//

import Foundation
import ReplayKit
import AVFoundation
import os.log

private let log = OSLog(subsystem: "com.securetalk-ios.app.SecureTalkiOSBroadcast",
                        category: "broadcast")

class SampleHandler: RPBroadcastSampleHandler {

    private var ring: SharedAudioRing?
    private var converter: AVAudioConverter?
    private var convertedBuffer: AVAudioPCMBuffer?
    private var lastInputFormat: AVAudioFormat?

    // Throttled logging counters.
    private var totalAudioApp: Int = 0
    private var totalDropped: Int = 0
    private var totalFramesWritten: Int = 0
    private var lastLogTime: CFAbsoluteTime = 0

    // Heartbeat audio-level tracking (gets reset every print).
    private var heartbeatPeakAcc: Float = 0
    private var heartbeatRMSSqSum: Float = 0
    private var heartbeatFrameCount: Int = 0

    private lazy var outputFormat: AVAudioFormat = {
        // SenseVoice expects 16 kHz mono Float32 (matching the mic path).
        return AVAudioFormat(commonFormat: .pcmFormatFloat32,
                             sampleRate: Double(SystemAudioConstants.ringSampleRate),
                             channels: 1,
                             interleaved: false)!
    }()

    // MARK: - Lifecycle

    override func broadcastStarted(withSetupInfo setupInfo: [String: NSObject]?) {
        os_log("broadcastStarted", log: log, type: .info)
        do {
            ring = try SharedAudioRing.openOrCreate()
            ring?.resetForNewSession()
            os_log("ring opened (group=%{public}@)", log: log, type: .info,
                   SystemAudioConstants.appGroupIdentifier)
            CFNotificationCenterPostNotification(
                CFNotificationCenterGetDarwinNotifyCenter(),
                CFNotificationName(SystemAudioConstants.darwinNotificationStateChanged as CFString),
                nil, nil, true)
        } catch {
            os_log("broadcastStarted FAILED to open ring: %{public}@",
                   log: log, type: .error, String(describing: error))
            finishBroadcastWithError(error)
            return
        }
    }

    override func broadcastPaused() {
        // System-imposed pause (incoming call etc.). Nothing to do — we
        // simply stop receiving sample buffers until `broadcastResumed`.
    }

    override func broadcastResumed() {
        // Same as above; mmap'd ring is still valid.
    }

    override func broadcastFinished() {
        os_log("broadcastFinished total app=%{public}d dropped=%{public}d wrote=%{public}d",
               log: log, type: .info,
               totalAudioApp, totalDropped, totalFramesWritten)
        ring = nil
        converter = nil
        convertedBuffer = nil
        CFNotificationCenterPostNotification(
            CFNotificationCenterGetDarwinNotifyCenter(),
            CFNotificationName(SystemAudioConstants.darwinNotificationStateChanged as CFString),
            nil, nil, true)
    }

    // MARK: - Hot path

    override func processSampleBuffer(_ sampleBuffer: CMSampleBuffer,
                                      with sampleBufferType: RPSampleBufferType) {
        guard sampleBufferType == .audioApp else { return }
        totalAudioApp += 1
        guard let ring = ring,
              CMSampleBufferGetNumSamples(sampleBuffer) > 0 else {
            totalDropped += 1
            return
        }
        guard let inputBuffer = makeInputPCMBuffer(from: sampleBuffer) else {
            totalDropped += 1
            logThrottled(reason: "makeInputPCMBuffer returned nil")
            return
        }

        // (Re)build the converter when the input format changes (rare —
        // happens on first call and on route change).
        if converter == nil || lastInputFormat == nil
            || lastInputFormat! != inputBuffer.format {
            converter = AVAudioConverter(from: inputBuffer.format,
                                         to: outputFormat)
            lastInputFormat = inputBuffer.format
            convertedBuffer = nil
            os_log("converter (re)built: in=%{public}@ -> out=%{public}@",
                   log: log, type: .info,
                   String(describing: inputBuffer.format),
                   String(describing: outputFormat))
        }
        guard let converter = converter else {
            totalDropped += 1
            return
        }

        // Allocate / resize the converted output buffer if needed. The
        // ratio between input rate and 16 kHz determines the maximum
        // possible frame count; we round up for safety.
        let ratio = outputFormat.sampleRate / inputBuffer.format.sampleRate
        let outFrameCap = AVAudioFrameCount(
            Double(inputBuffer.frameLength) * ratio + 16)
        if convertedBuffer == nil
            || convertedBuffer!.frameCapacity < outFrameCap {
            convertedBuffer = AVAudioPCMBuffer(pcmFormat: outputFormat,
                                               frameCapacity: outFrameCap)
        }
        guard let outBuffer = convertedBuffer else {
            totalDropped += 1
            return
        }

        var fed = false
        let inputBlock: AVAudioConverterInputBlock = { _, status in
            if fed {
                status.pointee = .noDataNow
                return nil
            }
            fed = true
            status.pointee = .haveData
            return inputBuffer
        }

        var error: NSError?
        _ = converter.convert(to: outBuffer, error: &error, withInputFrom: inputBlock)
        guard error == nil,
              let channelData = outBuffer.floatChannelData?[0],
              outBuffer.frameLength > 0 else {
            totalDropped += 1
            if let error = error {
                logThrottled(reason: "converter error: \(error.localizedDescription)")
            }
            return
        }

        ring.write(channelData, count: Int(outBuffer.frameLength))
        totalFramesWritten += Int(outBuffer.frameLength)

        // Compute peak/rms of what we just wrote so we can tell whether
        // the AVAudioConverter is actually producing audio (vs. silently
        // emitting zeros for an unusual input format like 16-bit big-
        // endian PCM).
        let n = Int(outBuffer.frameLength)
        if n > 0 {
            var peak: Float = 0
            var sumSq: Float = 0
            for i in 0..<n {
                let v = channelData[i]
                let a = abs(v)
                if a > peak { peak = a }
                sumSq += v * v
            }
            heartbeatPeakAcc = max(heartbeatPeakAcc, peak)
            heartbeatRMSSqSum += sumSq
            heartbeatFrameCount += n
        }

        logHeartbeat()
    }

    // MARK: - Diagnostics

    private func logHeartbeat() {
        let now = CFAbsoluteTimeGetCurrent()
        if now - lastLogTime >= 2.0 {
            lastLogTime = now
            // Convert peak/rms to dBFS for human readability. Float32
            // PCM is normalized to [-1, 1], so peak=1.0 == 0 dBFS.
            let rms = heartbeatFrameCount > 0
                ? sqrt(heartbeatRMSSqSum / Float(heartbeatFrameCount))
                : 0
            let peakDBFS = heartbeatPeakAcc > 0
                ? 20 * log10(heartbeatPeakAcc) : -160
            let rmsDBFS = rms > 0 ? 20 * log10(rms) : -160
            os_log("heartbeat audioApp=%{public}d dropped=%{public}d wrote=%{public}d frames peak=%{public}.1fdBFS rms=%{public}.1fdBFS",
                   log: log, type: .info,
                   totalAudioApp, totalDropped, totalFramesWritten,
                   Double(peakDBFS), Double(rmsDBFS))
            heartbeatPeakAcc = 0
            heartbeatRMSSqSum = 0
            heartbeatFrameCount = 0
        }
    }

    private func logThrottled(reason: String) {
        let now = CFAbsoluteTimeGetCurrent()
        if now - lastLogTime >= 1.0 {
            lastLogTime = now
            os_log("drop: %{public}@", log: log, type: .error, reason)
        }
    }

    // MARK: - CMSampleBuffer → AVAudioPCMBuffer

    /// Build an AVAudioPCMBuffer mirroring the sample buffer's format and copy
    /// the audio into it. We *first* ask Core Media how many bytes the
    /// `AudioBufferList` actually needs (which depends on whether the stream
    /// is interleaved or planar and on the channel count) — passing a
    /// fixed-size ABL produces `kCMSampleBufferError_ArrayTooSmall` (-12737)
    /// for some routes (e.g. stereo Float32 non-interleaved).
    private func makeInputPCMBuffer(from sampleBuffer: CMSampleBuffer) -> AVAudioPCMBuffer? {
        guard let formatDesc = CMSampleBufferGetFormatDescription(sampleBuffer),
              let asbdPtr = CMAudioFormatDescriptionGetStreamBasicDescription(formatDesc) else {
            return nil
        }
        var streamDesc = asbdPtr.pointee
        guard let avFormat = AVAudioFormat(streamDescription: &streamDesc) else {
            return nil
        }
        let frames = AVAudioFrameCount(CMSampleBufferGetNumSamples(sampleBuffer))
        guard frames > 0,
              let pcm = AVAudioPCMBuffer(pcmFormat: avFormat, frameCapacity: frames) else {
            return nil
        }
        pcm.frameLength = frames

        // 1) Ask Core Media for the exact ABL size required.
        var sizeNeeded: Int = 0
        var status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: &sizeNeeded,
            bufferListOut: nil,
            bufferListSize: 0,
            blockBufferAllocator: nil,
            blockBufferMemoryAllocator: nil,
            flags: 0,
            blockBufferOut: nil)
        guard status == noErr, sizeNeeded > 0 else {
            os_log("getABL size query failed: %{public}d", log: log, type: .error, Int(status))
            return nil
        }

        // 2) Allocate an ABL of exactly the requested size and fetch it.
        let ablRaw = UnsafeMutableRawPointer.allocate(
            byteCount: sizeNeeded,
            alignment: MemoryLayout<AudioBufferList>.alignment)
        defer { ablRaw.deallocate() }
        let ablPtr = ablRaw.assumingMemoryBound(to: AudioBufferList.self)

        var blockBuffer: CMBlockBuffer?
        status = CMSampleBufferGetAudioBufferListWithRetainedBlockBuffer(
            sampleBuffer,
            bufferListSizeNeededOut: nil,
            bufferListOut: ablPtr,
            bufferListSize: sizeNeeded,
            blockBufferAllocator: kCFAllocatorDefault,
            blockBufferMemoryAllocator: kCFAllocatorDefault,
            flags: kCMSampleBufferFlag_AudioBufferList_Assure16ByteAlignment,
            blockBufferOut: &blockBuffer)
        guard status == noErr else {
            os_log("getABL fetch failed: %{public}d", log: log, type: .error, Int(status))
            return nil
        }
        _ = blockBuffer  // retain through scope

        // 3) Copy bytes from the fetched ABL into the pcm buffer's backing
        // storage. Both are sized for the same format, so per-buffer
        // mDataByteSize will match (within the limits of frameCapacity).
        let src = UnsafeMutableAudioBufferListPointer(ablPtr)
        let dst = UnsafeMutableAudioBufferListPointer(pcm.mutableAudioBufferList)
        let count = min(src.count, dst.count)
        for i in 0..<count {
            let srcBuf = src[i]
            var dstBuf = dst[i]
            let bytes = min(Int(srcBuf.mDataByteSize), Int(dstBuf.mDataByteSize))
            if bytes > 0, let s = srcBuf.mData, let d = dstBuf.mData {
                memcpy(d, s, bytes)
                dstBuf.mDataByteSize = UInt32(bytes)
                dst[i] = dstBuf
            }
        }
        return pcm
    }
}
