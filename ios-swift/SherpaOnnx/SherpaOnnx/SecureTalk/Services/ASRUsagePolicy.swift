//
//  ASRUsagePolicy.swift
//  SherpaOnnx (SecureTalk port — ios-swift target)
//
//  Central policy for SecureTalk-device-gated ASR limits.
//

import AVFoundation
import Foundation

/// Detects whether a required SecureTalk USB microphone (MK-21 or
/// SecureTalk Mic) is currently visible to AVAudioSession. The cached value is
/// refreshed on route changes and can also be refreshed synchronously before
/// starting ASR work.
final class MK21MicrophoneMonitor: NSObject {
    static let shared = MK21MicrophoneMonitor()

    private let lock = NSLock()
    private var cachedAttached = false

    var isMK21Attached: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cachedAttached
    }

    private override init() {
        super.init()
        _ = refresh(context: "init")
        let center = NotificationCenter.default
        center.addObserver(
            self,
            selector: #selector(handleAudioRouteChanged(_:)),
            name: AVAudioSession.routeChangeNotification,
            object: AVAudioSession.sharedInstance()
        )
        center.addObserver(
            self,
            selector: #selector(handleAudioRouteChanged(_:)),
            name: AVAudioSession.mediaServicesWereResetNotification,
            object: AVAudioSession.sharedInstance()
        )
    }

    deinit {
        NotificationCenter.default.removeObserver(self)
    }

    @discardableResult
    func refresh(context: String = "refresh", prepareForInput: Bool = false) -> Bool {
        let session = AVAudioSession.sharedInstance()

        let restoreAudioSession = prepareForInput
            ? Self.prepareSessionForInputEnumeration(session, context: context)
            : nil
        defer { restoreAudioSession?() }

        let currentRoute = session.currentRoute
        let availableInputs = session.availableInputs ?? []
        let attached = Self.routeContainsMK21(currentRoute)
            || Self.inputsContainMK21(availableInputs)
        lock.lock()
        cachedAttached = attached
        lock.unlock()
        Self.logEnumeration(
            context: context,
            session: session,
            preparedForInput: prepareForInput,
            currentRoute: currentRoute,
            availableInputs: availableInputs,
            detected: attached
        )
        return attached
    }

    @objc private func handleAudioRouteChanged(_ notification: Notification) {
        let reason = Self.routeChangeReasonDescription(notification)
        _ = refresh(context: reason)
    }

    private static func routeContainsMK21(_ route: AVAudioSessionRouteDescription) -> Bool {
        route.inputs.contains(where: isMK21Input)
    }

    private static func inputsContainMK21(_ inputs: [AVAudioSessionPortDescription]) -> Bool {
        inputs.contains(where: isMK21Input)
    }

    private static func prepareSessionForInputEnumeration(
        _ session: AVAudioSession,
        context: String
    ) -> (() -> Void)? {
        let originalCategory = session.category
        let originalMode = session.mode
        let originalOptions = session.categoryOptions
        let shouldRestoreCategory = !categoryCanExposeInputs(originalCategory)

        do {
            if shouldRestoreCategory {
                try session.setCategory(
                    .playAndRecord,
                    mode: .measurement,
                    options: inputEnumerationOptions()
                )
            }
            try session.setActive(true, options: .notifyOthersOnDeactivation)
        } catch {
            print("[MK21] input enumeration prepare failed context=\(context) "
                + "category=\(session.category.rawValue) mode=\(session.mode.rawValue) "
                + "error=\(error.localizedDescription)")
            return nil
        }

        guard shouldRestoreCategory else { return nil }
        return {
            do {
                try session.setActive(false, options: .notifyOthersOnDeactivation)
                try session.setCategory(
                    originalCategory,
                    mode: originalMode,
                    options: originalOptions
                )
            } catch {
                print("[MK21] input enumeration restore failed context=\(context) "
                    + "targetCategory=\(originalCategory.rawValue) "
                    + "targetMode=\(originalMode.rawValue) "
                    + "error=\(error.localizedDescription)")
            }
        }
    }

    private static func categoryCanExposeInputs(_ category: AVAudioSession.Category) -> Bool {
        category == .record || category == .playAndRecord || category == .multiRoute
    }

    private static func inputEnumerationOptions() -> AVAudioSession.CategoryOptions {
        var options: AVAudioSession.CategoryOptions = [
            .defaultToSpeaker,
            .mixWithOthers,
        ]
        if #available(iOS 14.5, *) {
            options.insert(.allowBluetoothA2DP)
        }
        options.insert(.allowBluetoothHFP)
        return options
    }

    private static func isMK21Input(_ input: AVAudioSessionPortDescription) -> Bool {
        guard supportedDeviceNameMatches(input.portName) else { return false }

        // iOS usually reports USB microphones as `.usbAudio`. Keep the rawValue
        // fallback for vendor-specific route strings while still requiring the
        // supported SecureTalk product name match above.
        return input.portType == .usbAudio
            || input.portType.rawValue.localizedCaseInsensitiveContains("usb")
    }

    private static func isUSBInput(_ input: AVAudioSessionPortDescription) -> Bool {
        input.portType == .usbAudio
            || input.portType.rawValue.localizedCaseInsensitiveContains("usb")
    }

    private static func logEnumeration(
        context: String,
        session: AVAudioSession,
        preparedForInput: Bool,
        currentRoute: AVAudioSessionRouteDescription,
        availableInputs: [AVAudioSessionPortDescription],
        detected: Bool
    ) {
        let outputs = currentRoute.outputs
            .map { "\($0.portType.rawValue)(\($0.portName))" }
            .joined(separator: ",")
        print("[MK21] USB mic enumeration context=\(context) "
            + "preparedForInput=\(preparedForInput) "
            + "detected=\(detected) category=\(session.category.rawValue) "
            + "mode=\(session.mode.rawValue) sampleRate=\(session.sampleRate) "
            + "currentInputs=\(currentRoute.inputs.count) "
            + "availableInputs=\(availableInputs.count) "
            + "outputs=\(outputs)")

        if currentRoute.inputs.isEmpty {
            print("[MK21] currentRoute.inputs: none")
        } else {
            for (index, input) in currentRoute.inputs.enumerated() {
                print("[MK21] currentRoute.inputs[\(index)] \(inputLogDescription(input))")
            }
        }

        if availableInputs.isEmpty {
            print("[MK21] availableInputs: none")
        } else {
            for (index, input) in availableInputs.enumerated() {
                print("[MK21] availableInputs[\(index)] \(inputLogDescription(input))")
            }
        }
    }

    private static func inputLogDescription(_ input: AVAudioSessionPortDescription) -> String {
        let normalizedName = normalizedDeviceName(input.portName)
        let nameMatchesMK21 = normalizedName.contains("mk21")
        let nameMatchesSecureTalkMic = normalizedName.contains("securetalkmic")
        let nameMatchesSupportedDevice = supportedDeviceNameMatches(input.portName)
        let usb = isUSBInput(input)
        let supportedSecureTalkMic = isMK21Input(input)
        let channels = input.channels?.map { channel in
            "#\(channel.channelNumber):\(channel.channelName)"
        }.joined(separator: ",") ?? "none"
        let dataSources = input.dataSources?.map { source in
            "\(source.dataSourceName)#\(source.dataSourceID)"
        }.joined(separator: ",") ?? "none"
        let selectedDataSource = input.selectedDataSource.map {
            "\($0.dataSourceName)#\($0.dataSourceID)"
        } ?? "none"

        return "name=\"\(input.portName)\" normalized=\"\(normalizedName)\" "
            + "type=\(input.portType.rawValue) uid=\(input.uid) "
            + "isUSB=\(usb) nameMatchesMK21=\(nameMatchesMK21) "
            + "nameMatchesSecureTalkMic=\(nameMatchesSecureTalkMic) "
            + "nameMatchesSupportedDevice=\(nameMatchesSupportedDevice) "
            + "isMK21=\(supportedSecureTalkMic) "
            + "isSupportedSecureTalkMic=\(supportedSecureTalkMic) channels=[\(channels)] "
            + "dataSources=[\(dataSources)] selectedDataSource=\(selectedDataSource)"
    }

    private static func routeChangeReasonDescription(_ notification: Notification) -> String {
        guard notification.name == AVAudioSession.routeChangeNotification else {
            return notification.name.rawValue
        }
        guard let raw = notification.userInfo?[AVAudioSessionRouteChangeReasonKey] as? UInt,
              let reason = AVAudioSession.RouteChangeReason(rawValue: raw) else {
            return "route-change:unknown"
        }
        return "route-change:\(reason.rawValue)"
    }

    private static func normalizedDeviceName(_ name: String) -> String {
        name.lowercased()
            .replacingOccurrences(of: "-", with: "")
            .replacingOccurrences(of: "_", with: "")
            .replacingOccurrences(of: " ", with: "")
    }

    private static func supportedDeviceNameMatches(_ name: String) -> Bool {
        let normalizedName = normalizedDeviceName(name)
        return normalizedName.contains("mk21")
            || normalizedName.contains("securetalkmic")
    }
}

enum ASRUsagePolicy {
    static let offlineLimitSeconds: Double = 60.0
    static let realtimeLimitSeconds: Double = 60.0
    static let asrSampleRate: Double = 16_000.0

    static var offlineLimitSamples: Int {
        Int(offlineLimitSeconds * asrSampleRate)
    }

    static var realtimeLimitSamples: Int64 {
        Int64(realtimeLimitSeconds * asrSampleRate)
    }

    static var secureTalkDeviceRequiredMessage: String {
        L10n.string("連接 SecureTalk 裝置以進行完整功能")
    }

    static var timeLimitAlertTitle: String {
        L10n.string("辨識時間已達上限")
    }

    static var offlineLimitMessage: String {
        secureTalkDeviceRequiredMessage
    }

    static var realtimeLimitMessage: String {
        secureTalkDeviceRequiredMessage
    }

    static func exceedsOfflineLimit(sampleCount: Int) -> Bool {
        sampleCount > offlineLimitSamples
    }

    static func exceedsRealtimeLimit(sampleCount: Int64) -> Bool {
        sampleCount >= realtimeLimitSamples
    }

    static func isTimeLimitMessage(_ message: String?) -> Bool {
        message == offlineLimitMessage || message == realtimeLimitMessage
    }
}
