//
//  SecureTalkRootView.swift
//  SherpaOnnx (SecureTalk port)
//
//  Adaptive root that mirrors the SecureTalk macOS multi-window experience.
//  - iPad / regular width  → NavigationSplitView (sidebar + detail), similar
//                            to having the macOS dashboard alongside a feature
//                            window.
//  - iPhone / compact      → NavigationStack with push transitions.
//

import SwiftUI

@MainActor
final class SecureTalkFeatureSessionStore: ObservableObject {
    lazy var realtimeASR = SenseVoiceStreamingViewModel()
    lazy var realtimeSummary = SummaryViewModel()

    lazy var floatingASRMic = SenseVoiceStreamingViewModel()
    lazy var floatingASRSystem = SenseVoiceStreamingViewModel(bypassMic: true)
    lazy var floatingSystemReader = SystemAudioReader()
    lazy var floatingPiP = TranscriptPiPController()

    lazy var bidiRecognizer = BiDiRealtimeRecognizer()
}

@MainActor
final class SecureTalkLeaveGuardStore: ObservableObject {
    private var activeRegistrationID: UUID?
    private var activeAttemptLeave: (((@escaping () -> Void) -> Void))?

    func register(
        id: UUID,
        attemptLeave: @escaping (@escaping () -> Void) -> Void
    ) {
        activeRegistrationID = id
        activeAttemptLeave = attemptLeave
    }

    func unregister(id: UUID) {
        guard activeRegistrationID == id else { return }
        activeRegistrationID = nil
        activeAttemptLeave = nil
    }

    func requestLeave(perform action: @escaping () -> Void) {
        if let activeAttemptLeave {
            activeAttemptLeave(action)
        } else {
            action()
        }
    }
}

struct SecureTalkRootView: View {
    @StateObject private var activityManager = ActivityManager()
    @StateObject private var appSettings = AppSettings.shared
    @StateObject private var featureSessions = SecureTalkFeatureSessionStore()
    @StateObject private var leaveGuard = SecureTalkLeaveGuardStore()

    @Environment(\.horizontalSizeClass) private var hSize

    @State private var selectedFeature: SecureTalkFeature?
    @State private var phonePath: [SecureTalkFeature]
    @State private var launchCapabilityWarning: DeviceCapabilityPolicy.LaunchWarning?
    @State private var didCheckLaunchDeviceCapability = false

    private let onSelectionChange: (SecureTalkFeature?) -> Void

    init(initialFeature: SecureTalkFeature? = nil,
         onSelectionChange: @escaping (SecureTalkFeature?) -> Void = { _ in }) {
        _selectedFeature = State(initialValue: initialFeature)
        _phonePath = State(initialValue: initialFeature.map { [$0] } ?? [])
        self.onSelectionChange = onSelectionChange
    }

    var body: some View {
        Group {
            if hSize == .regular {
                splitLayout
            } else {
                stackLayout
            }
        }
        .environmentObject(activityManager)
        .environmentObject(appSettings)
        .environmentObject(leaveGuard)
        .onAppear {
            syncSelectionForCurrentSizeClass()
            presentLaunchDeviceCapabilityWarningIfNeeded()
        }
        .alert(item: $launchCapabilityWarning) { warning in
            Alert(
                title: Text(warning.title),
                message: Text(warning.message),
                dismissButton: .default(Text("了解"))
            )
        }
        .onChange(of: selectedFeature) { feature in
            if hSize == .regular {
                syncPhonePath(to: feature)
            }
            onSelectionChange(feature)
        }
        .onChange(of: phonePath) { path in
            let feature = path.last
            if hSize != .regular {
                selectedFeature = feature
            }
            onSelectionChange(feature)
        }
        .onChange(of: hSize) { _ in
            syncSelectionForCurrentSizeClass()
        }
    }

    private func syncSelectionForCurrentSizeClass() {
        if hSize == .regular {
            syncPhonePath(to: selectedFeature)
            onSelectionChange(selectedFeature)
        } else {
            if phonePath.isEmpty, let selectedFeature {
                phonePath = [selectedFeature]
            }
            onSelectionChange(phonePath.last)
        }
    }

    private func presentLaunchDeviceCapabilityWarningIfNeeded() {
        guard !didCheckLaunchDeviceCapability else { return }
        didCheckLaunchDeviceCapability = true
        launchCapabilityWarning = DeviceCapabilityPolicy.current.launchWarning
    }

    private func syncPhonePath(to feature: SecureTalkFeature?) {
        let newPath = feature.map { [$0] } ?? []
        if phonePath != newPath {
            phonePath = newPath
        }
    }

    private var guardedSelectedFeature: Binding<SecureTalkFeature?> {
        Binding(
            get: { selectedFeature },
            set: { requestFeatureSelection($0) }
        )
    }

    private func requestFeatureSelection(_ feature: SecureTalkFeature?) {
        guard selectedFeature != feature else { return }
        leaveGuard.requestLeave {
            selectedFeature = feature
        }
    }

    private func requestPhoneFeaturePush(_ feature: SecureTalkFeature) {
        leaveGuard.requestLeave {
            phonePath.append(feature)
        }
    }

    // MARK: - iPad / regular

    private var splitLayout: some View {
        NavigationSplitView {
            SidebarView(selection: guardedSelectedFeature)
        } detail: {
            NavigationStack {
                if let feature = selectedFeature {
                    FeatureDetailView(feature: feature, sessionStore: featureSessions)
                        .navigationTitle(feature.title)
                        .navigationBarTitleDisplayMode(.inline)
                        .toolbar {
                            ToolbarItem(placement: .navigationBarLeading) {
                                Button("儀表板") { requestFeatureSelection(nil) }
                            }
                        }
                } else {
                    // Default detail = dashboard, mirroring SecureTalk's macOS main window.
                    MainDashboardView(onSelect: { requestFeatureSelection($0) })
                        .navigationTitle("SecureTalk")
                        .navigationBarTitleDisplayMode(.large)
                }
            }
        }
    }

    // MARK: - iPhone / compact

    private var stackLayout: some View {
        NavigationStack(path: $phonePath) {
            MainDashboardView(onSelect: { requestPhoneFeaturePush($0) })
                .navigationTitle("SecureTalk")
                .navigationBarTitleDisplayMode(.large)
                .navigationDestination(for: SecureTalkFeature.self) { feature in
                    FeatureDetailView(feature: feature, sessionStore: featureSessions)
                        .navigationTitle(feature.title)
                        .navigationBarTitleDisplayMode(.inline)
                }
        }
    }
}

// MARK: - Sidebar (iPad)

private struct SidebarView: View {
    @Binding var selection: SecureTalkFeature?
    @EnvironmentObject var activityManager: ActivityManager
    @EnvironmentObject var appSettings: AppSettings

    var body: some View {
        List(selection: $selection) {
            Section("功能") {
                ForEach([SecureTalkFeature.audioFileASR,
                         .realtimeASR,
                         .bidiRealtime,
                         .floatingOverlay]) { feature in
                    NavigationLink(value: feature) {
                        Label(feature.title, systemImage: feature.systemImage)
                    }
                }
            }

            Section("總覽") {
                NavigationLink(value: Optional<SecureTalkFeature>.none) {
                    Label("活動列表 (\(activityManager.activities.count))",
                          systemImage: "list.bullet.rectangle")
                }
                .disabled(true) // displayed for parity; activity list is on dashboard card view
            }
        }
        .navigationTitle("SecureTalk")
        .listStyle(.sidebar)
        .safeAreaInset(edge: .bottom) {
            // Mini dashboard footer — keeps the activity overview visible on iPad
            // similarly to how the macOS dashboard always shows it.
            VStack(alignment: .leading, spacing: 4) {
                Text("最近活動").font(.caption).foregroundColor(.secondary)
                if let latest = activityManager.activities.first {
                    Text(latest.title).font(.footnote).lineLimit(1)
                } else {
                    Text("尚無活動").font(.footnote).foregroundColor(.secondary)
                }
            }
            .frame(maxWidth: .infinity, alignment: .leading)
            .padding(10)
            .background(.thinMaterial)
        }
    }
}
