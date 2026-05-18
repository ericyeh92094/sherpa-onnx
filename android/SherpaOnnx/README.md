# SherpaOnnx SecureTalk Android Port

This Android sample ports the iOS SecureTalk ASR screens into one native activity:

- **Offline ASR**: choose a PCM/float WAV file, resample to 16 kHz, split with Silero VAD, and decode locally with SenseVoice.
- **Realtime**: microphone ASR with simulated streaming partials and finalized utterances.
- **BiDi**: microphone ASR routed into two panels by SenseVoice language tags/script detection:
  - Chinese/Cantonese/Korean
  - English/Japanese

## Translation note

The reviewed iOS app uses Apple's Translation framework. This Android project currently bundles only SenseVoice ASR and Silero VAD assets, so cross-language translation is exposed through `LocalTranslationEngine`. It echoes same-language target output and shows an explicit notice for cross-language pairs. Replace that adapter with a bundled on-device NMT/LLM backend when translation assets are available.

## Build

```zsh
./gradlew :app:assembleDebug
```

## Assets expected

The app supports either flat assets:

- `app/src/main/assets/model.int8.onnx`
- `app/src/main/assets/tokens 2.txt`
- `app/src/main/assets/silero_vad.onnx`

or the standard SenseVoice directory assets referenced from `SenseVoiceSmall.kt`.

