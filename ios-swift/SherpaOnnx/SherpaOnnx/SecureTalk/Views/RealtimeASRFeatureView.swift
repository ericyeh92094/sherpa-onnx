//
//  RealtimeASRFeatureView.swift
//  SherpaOnnx (SecureTalk port — ios-swift target)
//
//  Wraps SenseVoiceStreamingViewModel with a SecureTalk-style UI.
//

import SwiftUI

struct RealtimeASRFeatureView: View {
    @StateObject private var vm = SenseVoiceStreamingViewModel()
    @EnvironmentObject var activityManager: ActivityManager
    @EnvironmentObject var appSettings: AppSettings

    @State private var sessionStart: Date?
    @State private var pulse = false
    @State private var timeLimitAlertMessage: String?

    var body: some View {
        VStack(spacing: 0) {
            statusBar
            Divider()
            transcriptArea
            if let err = vm.errorMessage {
                Text(err)
                    .font(.footnote)
                    .foregroundColor(.red)
                    .padding(.horizontal, 16)
                    .padding(.vertical, 6)
                    .frame(maxWidth: .infinity, alignment: .leading)
                    .background(Color.red.opacity(0.08))
            }
            Divider()
            controlBar
        }
        .background(Color(.systemBackground))
        .onChange(of: vm.status) { newValue in
            switch newValue {
            case .recording:
                sessionStart = Date()
            case .stop:
                if let start = sessionStart {
                    saveActivity(start: start)
                    sessionStart = nil
                }
            }
        }
        .onChange(of: vm.errorMessage) { message in
            presentTimeLimitAlertIfNeeded(message)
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
    }

    // MARK: - UI

    private var statusBar: some View {
        HStack(spacing: 12) {
            Circle()
                .fill(vm.status == .recording ? Color.red : Color.secondary)
                .frame(width: 10, height: 10)
                .scaleEffect(pulse && vm.status == .recording ? 1.4 : 1.0)
                .animation(.easeInOut(duration: 0.7).repeatForever(autoreverses: true),
                           value: pulse)
                .onAppear { pulse = true }

            if !vm.isReady {
                ProgressView().controlSize(.small)
                Text("正在載入辨識器…")
                    .font(.system(size: 14, weight: .medium))
            } else {
                    Text(vm.status == .recording ? L10n.string("錄音中…") : L10n.string("待機"))
                    .font(.system(size: 14, weight: .medium))
            }

            Spacer()

            Text("本機語音辨識")
                .font(.caption)
                .foregroundColor(.secondary)
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(Color(.secondarySystemBackground))
    }

    private var transcriptArea: some View {
        ScrollViewReader { proxy in
            ScrollView {
                VStack(alignment: .leading, spacing: 8) {
                    if vm.subtitles.isEmpty {
                        VStack(spacing: 6) {
                            Image(systemName: "waveform")
                                .font(.system(size: 36))
                                .foregroundColor(.secondary)
                            Text("按下「開始」後即時辨識結果會顯示在此處。")
                                .font(.system(size: 14))
                                .foregroundColor(.secondary)
                                .multilineTextAlignment(.center)
                        }
                        .frame(maxWidth: .infinity)
                        .padding(.top, 60)
                    } else {
                        Text(vm.subtitles)
                            .font(.system(size: 16))
                            .textSelection(.enabled)
                            .frame(maxWidth: .infinity, alignment: .leading)
                            .id("transcript")
                    }
                }
                .padding(16)
            }
            .onChange(of: vm.subtitles) { _ in
                withAnimation { proxy.scrollTo("transcript", anchor: .bottom) }
            }
        }
    }

    private var controlBar: some View {
        HStack(spacing: 12) {
            Button {
                vm.toggleRecorder()
            } label: {
                        Label(vm.status == .recording ? L10n.string("停止") : L10n.string("開始"),
                      systemImage: vm.status == .recording ? "stop.circle.fill" : "mic.circle.fill")
                    .font(.system(size: 16, weight: .semibold))
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 10)
            }
            .buttonStyle(.borderedProminent)
            .tint(vm.status == .recording ? .red : .accentColor)
            .disabled(!vm.isReady && vm.status == .stop)

            if !vm.subtitles.isEmpty {
                Button {
                    UIPasteboard.general.string = vm.subtitles
                } label: {
                    Image(systemName: "doc.on.doc")
                        .padding(.vertical, 10)
                        .frame(width: 44)
                }
                .buttonStyle(.bordered)
            }
        }
        .padding(16)
    }

    // MARK: -

    private func saveActivity(start: Date) {
        let preview = String(vm.subtitles.prefix(120))
        guard !preview.isEmpty else { return }
        let item = ActivityItem(
            type: .realtimeTranscriptionAndTranslation,
              title: L10n.format("即時辨識 — %@", formatted(start)),
            createdAt: start,
            durationSeconds: Date().timeIntervalSince(start)
        )
        activityManager.add(item)
    }

    private func formatted(_ date: Date) -> String {
        let f = DateFormatter()
        f.dateFormat = "MM/dd HH:mm"
        return f.string(from: date)
    }

    private func presentTimeLimitAlertIfNeeded(_ message: String?) {
        guard ASRUsagePolicy.isTimeLimitMessage(message) else { return }
        timeLimitAlertMessage = message
    }
}
