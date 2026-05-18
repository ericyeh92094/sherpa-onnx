# System Audio Capture — Xcode Setup Guide

This document describes the manual Xcode steps required to enable
**system-audio capture** in the SecureTalk floating-overlay (PiP) mode.
Once these steps are done, the user can keep wearing earbuds while the
app transcribes whatever YouTube / Safari / Music / etc. is playing,
because audio is captured *before* the audio-output stage rather than
through the device microphone.

The Swift sources are already in place:

| File | Target |
|---|---|
| `SherpaOnnx/Shared/SystemAudioConstants.swift`     | both |
| `SherpaOnnx/Shared/SharedAudioRing.swift`          | both |
| `SherpaOnnx/SecureTalk/Services/SystemAudioReader.swift` | main app |
| `SherpaOnnxBroadcast/SampleHandler.swift`          | extension |
| `SherpaOnnxBroadcast/Info.plist`                   | extension |
| `SherpaOnnxBroadcast/SherpaOnnxBroadcast.entitlements` | extension |
| `SherpaOnnx/SherpaOnnx.entitlements`               | main app |

What's missing is the **broadcast-upload-extension target** itself; the
target is described in the project file (`project.pbxproj`), and creating
extension targets reliably requires Xcode's New-Target wizard.

---

## 1 · Add the broadcast extension target

In Xcode:

1. **File → New → Target…**
2. Pick **Broadcast Upload Extension** (under iOS).
3. Settings:
   * Product Name: `SherpaOnnxBroadcast`
   * Bundle Identifier: `com.securetalk-ios.app.SherpaOnnxBroadcast`
     *(must match `broadcastExtensionBundleID` in `FloatingOverlayView.swift`)*
   * Language: **Swift**
   * **Uncheck** "Include UI Extension" (we only need sample-buffer mode).
   * Embed in Application: **SherpaOnnx**
4. When Xcode asks "Activate scheme?" — choose Cancel (we'll keep the
   main app scheme for normal runs).

Xcode will create a `SherpaOnnxBroadcast/` group with auto-generated
`SampleHandler.swift` and `Info.plist`. **Delete those auto-generated
files** and instead drag the existing files I already wrote into the new
target:

* `SherpaOnnxBroadcast/SampleHandler.swift`
* `SherpaOnnxBroadcast/Info.plist`
* `SherpaOnnxBroadcast/SherpaOnnxBroadcast.entitlements`

For each, in the File Inspector right pane, make sure **Target Membership** is
ticked **only for `SherpaOnnxBroadcast`** (NOT the main app).

## 2 · Share the IPC code with both targets

Tick Target Membership for **both `SherpaOnnx` and `SherpaOnnxBroadcast`** on:

* `SherpaOnnx/Shared/SystemAudioConstants.swift`
* `SherpaOnnx/Shared/SharedAudioRing.swift`

(Open each file → File Inspector → Target Membership.)

## 3 · App Group capability

The two processes (main app + broadcast extension) communicate through a
file in their shared App Group container. You must enable the App Group
capability **with the same identifier on both targets**.

1. Select the **SherpaOnnx** target → **Signing & Capabilities** →
   **+ Capability** → **App Groups** → click `+` → add
   `group.com.securetalk-ios.app`.
2. Repeat for the **SherpaOnnxBroadcast** target.
3. Verify the entitlements files I provided are wired up:
   * `SherpaOnnx`: Build Settings → Code Signing Entitlements →
     `SherpaOnnx/SherpaOnnx.entitlements`
   * `SherpaOnnxBroadcast`: Build Settings → Code Signing Entitlements →
     `SherpaOnnxBroadcast/SherpaOnnxBroadcast.entitlements`

If the dev account is a free / personal team, App Groups require a paid
Developer Program account.

## 4 · Embed the extension

Select the **SherpaOnnx** target → **General** → **Frameworks, Libraries,
and Embedded Content** — confirm `SherpaOnnxBroadcast.appex` is listed
with **Embed Without Signing** (or Embed & Sign — auto-signing is fine).
Xcode usually adds this automatically when "Embed in Application" was
chosen during target creation.

## 5 · Build & run

1. Build & run the **SherpaOnnx** scheme on a real device (broadcast
   extensions don't deliver `audioApp` samples on the simulator).
2. Open the app → "懸浮字幕模式".
3. Toggle **音訊來源** to **系統音訊**. A red broadcast button will appear.
4. Tap the broadcast button → choose **SherpaOnnx** in the OS sheet →
   **Start Broadcast**. iOS will show a **red status bar at the top**;
   that's expected and required by Apple.
5. Tap **開始辨識** in the app, then switch to YouTube / Safari / Music.
   While the broadcast is active, every audio sample those apps play
   is forwarded to the SenseVoice ASR pipeline. Earbuds keep working.
6. To stop: tap the red status bar → **Stop**, or tap the broadcast
   button again.

## Troubleshooting

**No transcription appears even though the broadcast is running.**
Check the Xcode console for `[FloatPiP] SystemAudioReader: ring opened`
followed by a stream of `partial:` lines from the recognizer. If you
see `App Group '…' container not available`, the App Group capability
isn't correctly configured on one of the two targets.

**Extension crashes immediately with `Memory: 50 MB cap`.**
Don't load any large model into the extension. The current
`SampleHandler` only runs `AVAudioConverter` and a Float32 mmap write,
which together cost <2 MB.

**iOS shows the broadcast picker but our extension isn't listed.**
Bundle ID mismatch. The string in `FloatingOverlayView.swift`
(`broadcastExtensionBundleID`) must exactly match the extension target's
`PRODUCT_BUNDLE_IDENTIFIER` build setting.

**Two transcript copies appear when switching from mic to system audio.**
Expected on first switch — the previous mic VM had partial state; the
view zeros `lastTranslation` on switch but the SenseVoice partial may
linger one cycle. Subsequent switches are clean.

## Why not just `AVAudioSession.mixWithOthers`?

Pure `mixWithOthers` only governs whether other apps' audio is *ducked*
when ours plays — it doesn't grant us read access to their PCM stream.
iOS's sandbox model treats other apps' audio output as private. The
Broadcast Upload Extension is the only public mechanism through which
Apple lets a third-party app observe a copy of the system audio mix,
and even then only while the user has explicitly chosen our extension
in the broadcast picker (with a red status bar visible the whole time).
