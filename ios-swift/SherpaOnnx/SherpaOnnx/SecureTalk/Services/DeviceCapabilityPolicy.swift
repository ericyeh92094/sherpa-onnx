//
//  DeviceCapabilityPolicy.swift
//  SherpaOnnx (SecureTalk port)
//
//  Centralizes local on-device workload gating for the bundled iOS models.
//

import Darwin
import Foundation

struct DeviceCapabilityPolicy {
    struct LaunchWarning: Identifiable, Equatable {
        let id = UUID()
        let title: String
        let message: String
    }

    static let current = DeviceCapabilityPolicy(modelIdentifier: currentModelIdentifier())

    let modelIdentifier: String
    let modelName: String
    let isSimulator: Bool
    let isASRCapable: Bool
    let isLocalSummaryCapable: Bool

    init(modelIdentifier: String) {
        self.modelIdentifier = modelIdentifier
        self.modelName = Self.friendlyName(for: modelIdentifier)
        #if targetEnvironment(simulator)
        self.isSimulator = true
        #else
        self.isSimulator = false
        #endif

        let support = Self.classify(modelIdentifier: modelIdentifier)
        self.isASRCapable = support.asr
        self.isLocalSummaryCapable = support.summary
    }

    var launchWarning: LaunchWarning? {
        guard !isASRCapable else { return nil }
        return LaunchWarning(
            title: "裝置效能可能不足",
            message: "目前裝置：\(modelName)（\(modelIdentifier)）。\n\n本機 ASR 的最低建議為 iPhone 12 / A14、iPad Air 4 / iPad 10th gen / iPad mini 6，或更新機型。此裝置可能無法穩定即時辨識，可能出現延遲、發熱或中斷。"
        )
    }

    var localSummaryUnavailableMessage: String {
        "目前裝置：\(modelName)（\(modelIdentifier)）。\n\n本機摘要會載入約 1.7 GB 的 Qwen3 模型；最低合理建議為 iPhone 13 Pro、iPhone 14、iPad mini 6、A16 iPad、M1 iPad，或更新機型。此裝置已停用本機摘要產生，以避免記憶體壓力與過長等待時間。"
    }

    private static func currentModelIdentifier() -> String {
        #if targetEnvironment(simulator)
        if let simulated = ProcessInfo.processInfo.environment["SIMULATOR_MODEL_IDENTIFIER"],
           !simulated.isEmpty {
            return simulated
        }
        #endif

        var systemInfo = utsname()
        uname(&systemInfo)
        let mirror = Mirror(reflecting: systemInfo.machine)
        return mirror.children.reduce(into: "") { identifier, element in
            guard let value = element.value as? Int8, value != 0 else { return }
            identifier.append(Character(UnicodeScalar(UInt8(value))))
        }
    }

    private static func classify(modelIdentifier: String) -> (asr: Bool, summary: Bool) {
        if let iphone = parsedModelNumber(modelIdentifier, prefix: "iPhone") {
            return classifyIPhone(major: iphone.major, minor: iphone.minor)
        }

        if let ipad = parsedModelNumber(modelIdentifier, prefix: "iPad") {
            return classifyIPad(major: ipad.major, minor: ipad.minor)
        }

        // Simulator hosts sometimes report x86_64/arm64 if no simulated model
        // identifier is available. Keep development machines unblocked.
        if ["x86_64", "arm64", "i386"].contains(modelIdentifier) {
            return (asr: true, summary: true)
        }

        // Unknown future Apple devices should not be blocked.
        return (asr: true, summary: true)
    }

    private static func classifyIPhone(major: Int, minor: Int) -> (asr: Bool, summary: Bool) {
        // ASR minimum: iPhone 12 family / A14 => iPhone13,*.
        guard major >= 13 else { return (asr: false, summary: false) }

        // Summary minimum: iPhone 13 Pro/Pro Max, iPhone 14/Plus, or newer.
        if major == 13 {
            return (asr: true, summary: false) // iPhone 12 family.
        }

        if major == 14 {
            // iPhone14,2/3 = iPhone 13 Pro/Pro Max.
            // iPhone14,7/8 = iPhone 14/Plus.
            // iPhone14,4/5 = iPhone 13 mini/13, iPhone14,6 = SE 3.
            return (asr: true, summary: [2, 3, 7, 8].contains(minor))
        }

        return (asr: true, summary: true) // iPhone 14 Pro / iPhone 15+ and newer.
    }

    private static func classifyIPad(major: Int, minor: Int) -> (asr: Bool, summary: Bool) {
        // ASR minimum: A14 iPads (iPad13,1/2 Air 4, iPad13,18/19 iPad 10),
        // A15 iPad mini 6, M1 iPads, or newer.
        guard major >= 13 else { return (asr: false, summary: false) }

        if major == 13 {
            let isA14Air4 = [1, 2].contains(minor)
            let isM1IPad = (4...17).contains(minor)
            let isA14IPad10 = [18, 19].contains(minor)

            if isM1IPad { return (asr: true, summary: true) }
            if isA14Air4 || isA14IPad10 { return (asr: true, summary: false) }
            return (asr: true, summary: false)
        }

        // iPad14,* includes iPad mini 6 / A15, M2 iPad Pro, M2 iPad Air.
        // iPad15,* and iPad16,* cover A16/A17 Pro/M3/M4 class iPads.
        return (asr: true, summary: true)
    }

    private static func parsedModelNumber(_ identifier: String, prefix: String) -> (major: Int, minor: Int)? {
        guard identifier.hasPrefix(prefix) else { return nil }
        let suffix = identifier.dropFirst(prefix.count)
        let parts = suffix.split(separator: ",")
        guard parts.count == 2,
              let major = Int(parts[0]),
              let minor = Int(parts[1]) else { return nil }
        return (major, minor)
    }

    private static func friendlyName(for identifier: String) -> String {
        let knownNames: [String: String] = [
            "iPhone11,2": "iPhone XS",
            "iPhone11,4": "iPhone XS Max",
            "iPhone11,6": "iPhone XS Max",
            "iPhone11,8": "iPhone XR",
            "iPhone12,1": "iPhone 11",
            "iPhone12,3": "iPhone 11 Pro",
            "iPhone12,5": "iPhone 11 Pro Max",
            "iPhone12,8": "iPhone SE 2",
            "iPhone13,1": "iPhone 12 mini",
            "iPhone13,2": "iPhone 12",
            "iPhone13,3": "iPhone 12 Pro",
            "iPhone13,4": "iPhone 12 Pro Max",
            "iPhone14,2": "iPhone 13 Pro",
            "iPhone14,3": "iPhone 13 Pro Max",
            "iPhone14,4": "iPhone 13 mini",
            "iPhone14,5": "iPhone 13",
            "iPhone14,6": "iPhone SE 3",
            "iPhone14,7": "iPhone 14",
            "iPhone14,8": "iPhone 14 Plus",
            "iPhone15,2": "iPhone 14 Pro",
            "iPhone15,3": "iPhone 14 Pro Max",
            "iPhone15,4": "iPhone 15",
            "iPhone15,5": "iPhone 15 Plus",
            "iPhone16,1": "iPhone 15 Pro",
            "iPhone16,2": "iPhone 15 Pro Max",
            "iPhone17,1": "iPhone 16 Pro",
            "iPhone17,2": "iPhone 16 Pro Max",
            "iPhone17,3": "iPhone 16",
            "iPhone17,4": "iPhone 16 Plus",
            "iPhone17,5": "iPhone 16e",
            "iPad13,1": "iPad Air 4",
            "iPad13,2": "iPad Air 4",
            "iPad13,4": "iPad Pro 11-inch M1",
            "iPad13,5": "iPad Pro 11-inch M1",
            "iPad13,6": "iPad Pro 11-inch M1",
            "iPad13,7": "iPad Pro 11-inch M1",
            "iPad13,8": "iPad Pro 12.9-inch M1",
            "iPad13,9": "iPad Pro 12.9-inch M1",
            "iPad13,10": "iPad Pro 12.9-inch M1",
            "iPad13,11": "iPad Pro 12.9-inch M1",
            "iPad13,16": "iPad Air 5 M1",
            "iPad13,17": "iPad Air 5 M1",
            "iPad13,18": "iPad 10th gen",
            "iPad13,19": "iPad 10th gen",
            "iPad14,1": "iPad mini 6",
            "iPad14,2": "iPad mini 6",
            "iPad14,3": "iPad Pro 11-inch M2",
            "iPad14,4": "iPad Pro 11-inch M2",
            "iPad14,5": "iPad Pro 12.9-inch M2",
            "iPad14,6": "iPad Pro 12.9-inch M2",
            "iPad16,1": "iPad mini A17 Pro",
            "iPad16,2": "iPad mini A17 Pro",
            "iPad16,3": "iPad Pro 11-inch M4",
            "iPad16,4": "iPad Pro 11-inch M4",
            "iPad16,5": "iPad Pro 13-inch M4",
            "iPad16,6": "iPad Pro 13-inch M4"
        ]
        return knownNames[identifier] ?? identifier
    }
}
