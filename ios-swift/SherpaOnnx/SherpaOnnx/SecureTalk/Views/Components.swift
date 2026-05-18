//
//  Components.swift
//  SherpaOnnx (SecureTalk port)
//
//  Shared UI components — adapted from SecureTalk macOS dashboard for iOS.
//

import SwiftUI

// MARK: - Action Card

struct ActionCard: View {
    let title: String
    let subtitle: String
    let systemImage: String
    let buttonTitle: String
    let isPrimary: Bool
    let action: () -> Void

    init(title: String,
         subtitle: String = "",
         systemImage: String,
         buttonTitle: String = "執行",
         isPrimary: Bool = false,
         action: @escaping () -> Void) {
        self.title = title
        self.subtitle = subtitle
        self.systemImage = systemImage
            self.buttonTitle = L10n.string(buttonTitle)
        self.isPrimary = isPrimary
        self.action = action
    }

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            Image(systemName: systemImage)
                .font(.system(size: 28, weight: .regular))
                .foregroundColor(.accentColor)

            Text(title)
                .font(.system(size: 16, weight: .semibold))
                .foregroundColor(.primary)
                .lineLimit(2)
                .fixedSize(horizontal: false, vertical: true)

            if !subtitle.isEmpty {
                Text(subtitle)
                    .font(.system(size: 13))
                    .foregroundColor(.secondary)
                    .lineLimit(3)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Spacer(minLength: 4)

            Button(action: action) {
                Text(buttonTitle)
                    .font(.system(size: 14, weight: .semibold))
                    .frame(maxWidth: .infinity)
                    .padding(.vertical, 8)
            }
            .buttonStyle(.borderedProminent)
            .tint(.blue)
        }
        .padding(16)
        .frame(maxWidth: .infinity, minHeight: 180, alignment: .topLeading)
        .background(
            RoundedRectangle(cornerRadius: 12)
                .fill(Color(.secondarySystemBackground))
        )
        .overlay(
            RoundedRectangle(cornerRadius: 12)
                .stroke(Color(.separator).opacity(0.3), lineWidth: 0.5)
        )
    }
}

// MARK: - Activity Row

struct ActivityRow: View {
    let activity: ActivityItem

    private static let dateFormatter: DateFormatter = {
        let f = DateFormatter()
        f.dateStyle = .medium
        f.timeStyle = .short
        return f
    }()

    private var durationLabel: String? {
        guard let duration = activity.durationSeconds, duration > 0 else { return nil }
        let minutes = Int(duration) / 60
        let seconds = Int(duration) % 60
        if minutes > 0 {
              return L10n.format("%lld分%lld秒", minutes, seconds)
        } else {
              return L10n.format("%lld秒", seconds)
        }
    }

    private var visibleSubtitle: String? {
        let subtitle = activity.subtitle.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !subtitle.isEmpty else { return nil }
        if Self.modelNameSubtitles.contains(subtitle.lowercased()) {
            return nil
        }
        return subtitle
    }

    private static let modelNameSubtitles: Set<String> = [
        "sensevoice small"
    ]

    var body: some View {
        HStack(alignment: .top, spacing: 12) {
            Image(systemName: activity.type.systemImageName)
                .font(.system(size: 18))
                .foregroundColor(.accentColor)
                .frame(width: 28)

            VStack(alignment: .leading, spacing: 4) {
                Text(activity.title)
                    .font(.system(size: 15, weight: .medium))
                    .lineLimit(1)
                if let visibleSubtitle {
                    Text(visibleSubtitle)
                        .font(.system(size: 13))
                        .foregroundColor(.secondary)
                        .lineLimit(2)
                }
                HStack(spacing: 8) {
                    Text(activity.type.displayName)
                        .font(.system(size: 11, weight: .medium))
                        .padding(.horizontal, 6).padding(.vertical, 2)
                        .background(Color.accentColor.opacity(0.12))
                        .foregroundColor(.accentColor)
                        .clipShape(Capsule())
                    Text(Self.dateFormatter.string(from: activity.createdAt))
                        .font(.system(size: 11))
                        .foregroundColor(.secondary)
                    if let durationLabel {
                        Text(durationLabel)
                            .font(.system(size: 11))
                            .foregroundColor(.secondary)
                    }
                }

                if !activity.generatedFiles.isEmpty {
                    generatedFiles
                        .padding(.top, 4)
                }
            }
            Spacer()
        }
        .padding(.vertical, 10)
        .padding(.horizontal, 16)
        .contentShape(Rectangle())
    }

    private var generatedFiles: some View {
        ScrollView(.horizontal, showsIndicators: false) {
            HStack(spacing: 6) {
                ForEach(activity.generatedFiles) { file in
                    if let url = file.url {
                        ShareLink(item: url) {
                            filePointerLabel(file)
                        }
                        .buttonStyle(.plain)
                        .foregroundColor(.accentColor)
                                    .accessibilityLabel(L10n.format("以文字編輯器開啟%@：%@", file.kind.displayName, file.fileName))
                    } else {
                        filePointerLabel(file)
                            .foregroundColor(.secondary)
                                      .accessibilityLabel(L10n.format("找不到檔案：%@", file.fileName))
                    }
                }
            }
        }
    }

    private func filePointerLabel(_ file: ActivityGeneratedFile) -> some View {
        Label(file.fileName, systemImage: file.kind.systemImageName)
            .font(.system(size: 11, weight: .medium))
            .lineLimit(1)
            .padding(.horizontal, 8)
            .padding(.vertical, 4)
            .background(Color(.tertiarySystemBackground))
            .overlay(
                Capsule()
                    .stroke(Color(.separator), lineWidth: 0.5)
            )
            .clipShape(Capsule())
    }
}

// MARK: - Button Style (parity with SecureTalk's `.secureTalkButtonStyle`)

struct SecureTalkButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.system(size: 13, weight: .medium))
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(
                RoundedRectangle(cornerRadius: 6)
                    .fill(Color(.tertiarySystemBackground))
            )
            .overlay(
                RoundedRectangle(cornerRadius: 6)
                    .stroke(Color(.separator), lineWidth: 0.5)
            )
            .opacity(configuration.isPressed ? 0.6 : 1.0)
    }
}

extension View {
    func secureTalkButtonStyle() -> some View {
        self.buttonStyle(SecureTalkButtonStyle())
    }
}

// MARK: - Section Header

struct SectionHeader: View {
    let title: String
    var trailing: AnyView? = nil

    var body: some View {
        HStack {
            Text(title).font(.system(size: 18, weight: .semibold))
            Spacer()
            trailing
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 8)
    }
}
