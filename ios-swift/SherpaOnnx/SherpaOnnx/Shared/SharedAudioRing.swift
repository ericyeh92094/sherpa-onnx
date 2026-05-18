//
//  SharedAudioRing.swift
//  SherpaOnnx (SecureTalk port)
//
//  SPSC (single-producer / single-consumer) ring buffer for Float32 mono
//  PCM audio, backed by a memory-mapped file inside an App-Group container.
//
//      Producer: Broadcast Upload Extension (`SampleHandler`)
//      Consumer: Main app (`SystemAudioReader`)
//
//  Layout (all little-endian):
//      offset  size  field
//      0       4     magic       (0x53415552 "SAUR")
//      4       4     version
//      8       4     capacity    (Float32 slots)
//      12      4     sampleRate  (Hz)
//      16      8     writeIdx    (monotonic UInt64; producer writes)
//      24      8     readIdx     (monotonic UInt64; consumer writes)
//      32      32    reserved / cache-line pad
//      64      4*N   samples
//
//  Memory ordering: SPSC with `OSMemoryBarrier()` between sample writes
//  and the producer's index publish. Consumer reads producer's index
//  before reading samples (acquire). This is sufficient on both x86_64
//  (TSO) and arm64 (where `OSMemoryBarrier` issues `dmb ish`).
//
//  Add this file to BOTH the main-app target and the broadcast-extension
//  target.
//

import Foundation
import Darwin

final class SharedAudioRing {

    // MARK: - Layout constants

    private static let headerSize: Int = 64
    private static let offMagic      = 0
    private static let offVersion    = 4
    private static let offCapacity   = 8
    private static let offSampleRate = 12
    private static let offWriteIdx   = 16
    private static let offReadIdx    = 24

    // MARK: - State

    private let fd: Int32
    private let mapped: UnsafeMutableRawPointer
    private let totalSize: Int
    let capacity: Int
    let sampleRate: Int

    // MARK: - Open / create

    /// Open (creating if necessary) the shared ring inside the App Group
    /// container.
    static func openOrCreate(appGroup: String = SystemAudioConstants.appGroupIdentifier,
                             fileName: String = SystemAudioConstants.ringFileName,
                             capacity: Int = SystemAudioConstants.ringCapacitySamples,
                             sampleRate: Int = SystemAudioConstants.ringSampleRate) throws -> SharedAudioRing {

        guard let url = FileManager.default
                .containerURL(forSecurityApplicationGroupIdentifier: appGroup)?
                .appendingPathComponent(fileName) else {
            throw NSError(domain: "SharedAudioRing", code: -1, userInfo: [
                NSLocalizedDescriptionKey:
                    "App Group '\(appGroup)' container not available. "
                  + "Both the app and the broadcast extension targets must "
                  + "have the App Groups capability enabled with this id."
            ])
        }

        let path = url.path
        let totalSize = headerSize + capacity * MemoryLayout<Float>.size

        // Create file if missing, then size it.
        if !FileManager.default.fileExists(atPath: path) {
            FileManager.default.createFile(atPath: path, contents: nil)
        }
        let fd = open(path, O_RDWR | O_CREAT, 0o644)
        guard fd >= 0 else {
            throw NSError(domain: "SharedAudioRing", code: Int(errno), userInfo: [
                NSLocalizedDescriptionKey: "open() failed: \(String(cString: strerror(errno)))"
            ])
        }
        if ftruncate(fd, off_t(totalSize)) != 0 {
            close(fd)
            throw NSError(domain: "SharedAudioRing", code: Int(errno), userInfo: [
                NSLocalizedDescriptionKey: "ftruncate() failed: \(String(cString: strerror(errno)))"
            ])
        }

        guard let mapped = mmap(nil, totalSize, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0),
              mapped != MAP_FAILED else {
            let err = errno
            close(fd)
            throw NSError(domain: "SharedAudioRing", code: Int(err), userInfo: [
                NSLocalizedDescriptionKey: "mmap() failed: \(String(cString: strerror(err)))"
            ])
        }

        let ring = SharedAudioRing(fd: fd,
                                   mapped: mapped,
                                   totalSize: totalSize,
                                   capacity: capacity,
                                   sampleRate: sampleRate)
        ring.initializeHeaderIfNeeded()
        return ring
    }

    private init(fd: Int32,
                 mapped: UnsafeMutableRawPointer,
                 totalSize: Int,
                 capacity: Int,
                 sampleRate: Int) {
        self.fd = fd
        self.mapped = mapped
        self.totalSize = totalSize
        self.capacity = capacity
        self.sampleRate = sampleRate
    }

    deinit {
        munmap(mapped, totalSize)
        close(fd)
    }

    // MARK: - Header bookkeeping

    private func initializeHeaderIfNeeded() {
        let magicPtr = (mapped + Self.offMagic).bindMemory(to: UInt32.self, capacity: 1)
        if magicPtr.pointee != SystemAudioConstants.ringMagic {
            // Fresh file (or previous version) — write a clean header and
            // zero out the indexes.
            magicPtr.pointee = SystemAudioConstants.ringMagic
            (mapped + Self.offVersion).bindMemory(to: UInt32.self, capacity: 1).pointee
                = SystemAudioConstants.ringVersion
            (mapped + Self.offCapacity).bindMemory(to: UInt32.self, capacity: 1).pointee
                = UInt32(capacity)
            (mapped + Self.offSampleRate).bindMemory(to: UInt32.self, capacity: 1).pointee
                = UInt32(sampleRate)
            (mapped + Self.offWriteIdx).bindMemory(to: UInt64.self, capacity: 1).pointee = 0
            (mapped + Self.offReadIdx).bindMemory(to: UInt64.self, capacity: 1).pointee = 0
            OSMemoryBarrier()
        }
    }

    private var samplesBase: UnsafeMutablePointer<Float> {
        return (mapped + Self.headerSize).bindMemory(
            to: Float.self, capacity: capacity)
    }

    private var writeIdxPtr: UnsafeMutablePointer<UInt64> {
        return (mapped + Self.offWriteIdx).bindMemory(to: UInt64.self, capacity: 1)
    }
    private var readIdxPtr: UnsafeMutablePointer<UInt64> {
        return (mapped + Self.offReadIdx).bindMemory(to: UInt64.self, capacity: 1)
    }

    // MARK: - Producer-side API

    /// Reset both indexes to 0. Producer should call this on session start
    /// so the consumer doesn't replay stale samples from the prior session.
    func resetForNewSession() {
        writeIdxPtr.pointee = 0
        readIdxPtr.pointee = 0
        OSMemoryBarrier()
    }

    /// Append `samples` to the ring. If the consumer has fallen behind by
    /// more than `capacity`, the oldest samples are overwritten and the
    /// consumer's `readIdx` is bumped forward (loss-tolerant for ASR — we
    /// would rather drop a few hundred ms than stall the broadcast).
    /// Returns the number of samples actually committed.
    @discardableResult
    func write(_ samples: UnsafePointer<Float>, count: Int) -> Int {
        guard count > 0, capacity > 0 else { return 0 }

        var w = writeIdxPtr.pointee
        var r = readIdxPtr.pointee
        let cap = UInt64(capacity)

        // If incoming exceeds capacity, only keep the trailing `capacity`
        // samples — there's no point writing samples that will be
        // overwritten before the consumer can possibly read them.
        var produced = 0
        var srcOff = max(0, count - capacity)
        while srcOff < count {
            let slot = Int(w % cap)
            samplesBase[slot] = samples[srcOff]
            w &+= 1
            srcOff += 1
            produced += 1
            // Advance read cursor if producer caught up to it.
            if w &- r > cap {
                r = w &- cap
            }
        }

        // Make samples globally visible BEFORE publishing the new write
        // index — the consumer keys off of writeIdx, so any sample index
        // it observes after this barrier must be valid.
        OSMemoryBarrier()
        writeIdxPtr.pointee = w
        if r != readIdxPtr.pointee {
            readIdxPtr.pointee = r
        }
        OSMemoryBarrier()
        return produced
    }

    @discardableResult
    func write(_ samples: [Float]) -> Int {
        return samples.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else { return 0 }
            return write(base, count: buf.count)
        }
    }

    // MARK: - Consumer-side API

    /// Pulls all currently-available samples out of the ring, advancing
    /// the read cursor. Safe to call from any thread, but only one
    /// consumer at a time.
    func readAvailable() -> [Float] {
        OSMemoryBarrier()
        let w = writeIdxPtr.pointee
        let r = readIdxPtr.pointee
        guard w > r else { return [] }
        let cap = UInt64(capacity)
        let avail = Int(w - r)
        let take = min(avail, capacity)            // never more than one full lap
        var out = [Float](repeating: 0, count: take)
        let firstSlot = Int(r % cap)
        let firstChunk = min(take, capacity - firstSlot)
        out.withUnsafeMutableBufferPointer { dst in
            memcpy(dst.baseAddress, samplesBase + firstSlot,
                   firstChunk * MemoryLayout<Float>.size)
            if take > firstChunk {
                memcpy(dst.baseAddress! + firstChunk, samplesBase,
                       (take - firstChunk) * MemoryLayout<Float>.size)
            }
        }
        readIdxPtr.pointee = r &+ UInt64(take)
        OSMemoryBarrier()
        return out
    }
}
