package com.k2fsa.sherpa.onnx

import android.Manifest
import android.app.Activity
import android.content.ClipData
import android.content.ClipboardManager
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import android.net.Uri
import android.os.Bundle
import android.os.SystemClock
import android.text.method.ScrollingMovementMethod
import android.util.Log
import android.view.View
import android.widget.ArrayAdapter
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.Spinner
import android.widget.Switch
import android.widget.TextView
import android.widget.Toast
import androidx.appcompat.app.AppCompatActivity
import androidx.core.app.ActivityCompat
import java.io.IOException
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale
import java.util.concurrent.ExecutorService
import java.util.concurrent.Executors
import kotlin.concurrent.thread

private const val TAG = "sherpa-onnx"
private const val REQUEST_RECORD_AUDIO_PERMISSION = 200
private const val REQUEST_PICK_AUDIO = 201

private const val VAD_WINDOW_SIZE = 512
private const val PRE_ROLL_WINDOWS = 10
private const val MAX_SENTENCES = 20
private const val PARTIAL_DECODE_INTERVAL_SECONDS = 0.4
private const val PARTIAL_DECODE_MAX_SECONDS = 30.0
private const val PARTIAL_TAIL_SECONDS = 3.0

class MainActivity : AppCompatActivity() {
    private enum class FeatureMode { OFFLINE, REALTIME, BIDI }
    private enum class RecordingMode { REALTIME, BIDI }

    private data class SenseVoiceAssetPaths(val model: String, val tokens: String)
    private data class OfflineLine(val startSeconds: Double, val endSeconds: Double, val text: String)
    private data class BidiEntry(
        val source: String,
        val translation: String,
        val sourceLanguage: AsrLanguage,
    )

    private val permissions: Array<String> = arrayOf(Manifest.permission.RECORD_AUDIO)
    private val asrExecutor: ExecutorService = Executors.newSingleThreadExecutor()

    private lateinit var recognizer: OfflineRecognizer
    private lateinit var vad: Vad
    private var audioRecord: AudioRecord? = null
    private var recordingThread: Thread? = null

    private lateinit var statusText: TextView
    private lateinit var mainScrollView: ScrollView
    private lateinit var offlineTabButton: Button
    private lateinit var realtimeTabButton: Button
    private lateinit var bidiTabButton: Button
    private lateinit var offlinePanel: LinearLayout
    private lateinit var realtimePanel: LinearLayout
    private lateinit var bidiPanel: LinearLayout

    private lateinit var pickAudioButton: Button
    private lateinit var runOfflineButton: Button
    private lateinit var copyOfflineButton: Button
    private lateinit var shareOfflineButton: Button
    private lateinit var offlineFileText: TextView
    private lateinit var offlineResultText: TextView

    private lateinit var realtimeRecordButton: Button
    private lateinit var realtimeTranslationSwitch: Switch
    private lateinit var realtimeTargetSpinner: Spinner
    private lateinit var realtimeTranscriptText: TextView
    private lateinit var realtimeTranslationText: TextView
    private lateinit var copyRealtimeButton: Button

    private lateinit var bidiRecordButton: Button
    private lateinit var bidiLeftTargetSpinner: Spinner
    private lateinit var bidiRightTargetSpinner: Spinner
    private lateinit var bidiSwapButton: Button
    private lateinit var bidiLeftText: TextView
    private lateinit var bidiRightText: TextView
    private lateinit var copyBidiButton: Button

    private val audioSource = MediaRecorder.AudioSource.MIC
    private val sampleRateInHz = 16000
    private val channelConfig = AudioFormat.CHANNEL_IN_MONO
    private val audioFormat = AudioFormat.ENCODING_PCM_16BIT

    private var currentMode = FeatureMode.REALTIME
    private var currentRecordingMode: RecordingMode? = null
    private var pickedAudioUri: Uri? = null
    private var pickedAudioName: String = ""

    private val realtimeSentences = mutableListOf<String>()
    private val realtimeTranslations = mutableListOf<String>()
    private var realtimePartial: String = ""

    private val bidiLeftEntries = mutableListOf<BidiEntry>()
    private val bidiRightEntries = mutableListOf<BidiEntry>()
    private var bidiLeftTemp: String = ""
    private var bidiRightTemp: String = ""
    private var isPanelSwapped = false

    // Owned by asrExecutor while recording.
    private val audioBuffer = ArrayList<Float>(sampleRateInHz * 5)
    private var vadOffset: Int = 0
    private var speechStarted: Boolean = false
    private var lastDecodeTimeSeconds: Double = 0.0
    private var lastPartialDecodeCostSeconds: Double = 0.0
    private var lastPartialText: String = ""
    private var lastPartialLanguage: AsrLanguage = AsrLanguage.UNKNOWN

    @Volatile private var isRecording: Boolean = false
    @Volatile private var modelsReady: Boolean = false
    @Volatile private var isOfflineProcessing: Boolean = false

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(R.layout.activity_main)
        bindViews()
        setupControls()
        ActivityCompat.requestPermissions(this, permissions, REQUEST_RECORD_AUDIO_PERMISSION)
        initModelsAsync()
    }

    override fun onDestroy() {
        if (isRecording) stopRecording()
        asrExecutor.execute {
            if (::vad.isInitialized) vad.release()
            if (::recognizer.isInitialized) recognizer.release()
        }
        asrExecutor.shutdown()
        super.onDestroy()
    }

    override fun onRequestPermissionsResult(requestCode: Int, permissions: Array<String>, grantResults: IntArray) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults)
        val accepted = requestCode == REQUEST_RECORD_AUDIO_PERMISSION &&
                grantResults.isNotEmpty() && grantResults[0] == PackageManager.PERMISSION_GRANTED
        if (!accepted) {
            Toast.makeText(this, "Microphone permission is required for realtime modes", Toast.LENGTH_LONG).show()
        }
    }

    override fun onActivityResult(requestCode: Int, resultCode: Int, data: Intent?) {
        super.onActivityResult(requestCode, resultCode, data)
        if (requestCode == REQUEST_PICK_AUDIO && resultCode == Activity.RESULT_OK) {
            val uri = data?.data ?: return
            contentResolver.takePersistableUriPermissionIfPossible(uri, data.flags)
            pickedAudioUri = uri
            pickedAudioName = queryDisplayName(uri) ?: uri.lastPathSegment.orEmpty()
            offlineFileText.text = if (pickedAudioName.isBlank()) uri.toString() else pickedAudioName
            offlineResultText.text = getString(R.string.offline_ready_hint)
            runOfflineButton.isEnabled = modelsReady
        }
    }

    private fun bindViews() {
        statusText = findViewById(R.id.status_text)
        mainScrollView = findViewById(R.id.main_scroll_view)
        offlineTabButton = findViewById(R.id.offline_tab_button)
        realtimeTabButton = findViewById(R.id.realtime_tab_button)
        bidiTabButton = findViewById(R.id.bidi_tab_button)
        offlinePanel = findViewById(R.id.offline_panel)
        realtimePanel = findViewById(R.id.realtime_panel)
        bidiPanel = findViewById(R.id.bidi_panel)

        pickAudioButton = findViewById(R.id.pick_audio_button)
        runOfflineButton = findViewById(R.id.run_offline_button)
        copyOfflineButton = findViewById(R.id.copy_offline_button)
        shareOfflineButton = findViewById(R.id.share_offline_button)
        offlineFileText = findViewById(R.id.offline_file_text)
        offlineResultText = findViewById(R.id.offline_result_text)

        realtimeRecordButton = findViewById(R.id.realtime_record_button)
        realtimeTranslationSwitch = findViewById(R.id.realtime_translation_switch)
        realtimeTargetSpinner = findViewById(R.id.realtime_target_spinner)
        realtimeTranscriptText = findViewById(R.id.realtime_transcript_text)
        realtimeTranslationText = findViewById(R.id.realtime_translation_text)
        copyRealtimeButton = findViewById(R.id.copy_realtime_button)

        bidiRecordButton = findViewById(R.id.bidi_record_button)
        bidiLeftTargetSpinner = findViewById(R.id.bidi_left_target_spinner)
        bidiRightTargetSpinner = findViewById(R.id.bidi_right_target_spinner)
        bidiSwapButton = findViewById(R.id.bidi_swap_button)
        bidiLeftText = findViewById(R.id.bidi_left_text)
        bidiRightText = findViewById(R.id.bidi_right_text)
        copyBidiButton = findViewById(R.id.copy_bidi_button)

        listOf(offlineResultText, realtimeTranscriptText, realtimeTranslationText, bidiLeftText, bidiRightText)
            .forEach { it.movementMethod = ScrollingMovementMethod() }
    }

    private fun setupControls() {
        val adapter = ArrayAdapter(this, android.R.layout.simple_spinner_item, TargetLanguage.displayNames())
        adapter.setDropDownViewResource(android.R.layout.simple_spinner_dropdown_item)
        realtimeTargetSpinner.adapter = adapter
        bidiLeftTargetSpinner.adapter = adapter
        bidiRightTargetSpinner.adapter = adapter
        realtimeTargetSpinner.setSelection(TargetLanguage.ENGLISH.ordinal)
        bidiLeftTargetSpinner.setSelection(TargetLanguage.ENGLISH.ordinal)
        bidiRightTargetSpinner.setSelection(TargetLanguage.CHINESE_TRADITIONAL.ordinal)

        offlineTabButton.setOnClickListener { selectMode(FeatureMode.OFFLINE) }
        realtimeTabButton.setOnClickListener { selectMode(FeatureMode.REALTIME) }
        bidiTabButton.setOnClickListener { selectMode(FeatureMode.BIDI) }

        pickAudioButton.setOnClickListener { pickAudioFile() }
        runOfflineButton.setOnClickListener { startOfflineTranscription() }
        copyOfflineButton.setOnClickListener { copyText("Offline transcript", offlineResultText.text.toString()) }
        shareOfflineButton.setOnClickListener { shareText("Offline transcript", offlineResultText.text.toString()) }

        realtimeRecordButton.setOnClickListener {
            if (isRecording && currentRecordingMode == RecordingMode.REALTIME) stopRecording()
            else startRecording(RecordingMode.REALTIME)
        }
        realtimeTranslationSwitch.setOnCheckedChangeListener { _, _ -> refreshRealtimeViews() }
        copyRealtimeButton.setOnClickListener {
            copyText("Realtime transcript", realtimeTranscriptText.text.toString() + "\n\n" + realtimeTranslationText.text)
        }

        bidiRecordButton.setOnClickListener {
            if (isRecording && currentRecordingMode == RecordingMode.BIDI) stopRecording()
            else startRecording(RecordingMode.BIDI)
        }
        bidiSwapButton.setOnClickListener {
            isPanelSwapped = !isPanelSwapped
            refreshBidiViews()
        }
        copyBidiButton.setOnClickListener { copyText("BiDi conversation", formatBidiExport()) }

        runOfflineButton.isEnabled = false
        realtimeRecordButton.isEnabled = false
        bidiRecordButton.isEnabled = false
        copyOfflineButton.isEnabled = false
        shareOfflineButton.isEnabled = false
        copyRealtimeButton.isEnabled = false
        copyBidiButton.isEnabled = false
        selectMode(FeatureMode.REALTIME)
    }

    private fun initModelsAsync() {
        statusText.text = getString(R.string.status_initializing)
        asrExecutor.execute {
            try {
                val senseVoiceAssets = resolveSenseVoiceAssets()
                assertSileroVadAssetExists()
                recognizer = OfflineRecognizer(
                    assetManager = application.assets,
                    config = getSenseVoiceSmallRecognizerConfig(
                        sampleRate = sampleRateInHz,
                        model = senseVoiceAssets.model,
                        tokens = senseVoiceAssets.tokens,
                    ),
                )
                vad = Vad(assetManager = application.assets, config = getSileroVadForSenseVoiceConfig())
                modelsReady = true
                runOnUiThread {
                    statusText.text = getString(R.string.status_ready)
                    realtimeRecordButton.isEnabled = true
                    bidiRecordButton.isEnabled = true
                    runOfflineButton.isEnabled = pickedAudioUri != null
                }
            } catch (e: Throwable) {
                Log.e(TAG, "Failed to initialize models", e)
                runOnUiThread {
                    statusText.text = getString(R.string.status_model_error, e.message ?: e.javaClass.simpleName)
                }
            }
        }
    }

    private fun resolveSenseVoiceAssets(): SenseVoiceAssetPaths {
        val candidates = listOf(
            SenseVoiceAssetPaths(FLAT_SENSE_VOICE_SMALL_MODEL, FLAT_SENSE_VOICE_SMALL_TOKENS),
            SenseVoiceAssetPaths(DEFAULT_SENSE_VOICE_SMALL_MODEL, DEFAULT_SENSE_VOICE_SMALL_TOKENS),
        )
        return candidates.firstOrNull { assetExists(it.model) && assetExists(it.tokens) }
            ?: throw IllegalStateException(
                "Missing SenseVoice Small assets. Expected either $FLAT_SENSE_VOICE_SMALL_MODEL + $FLAT_SENSE_VOICE_SMALL_TOKENS " +
                        "or $DEFAULT_SENSE_VOICE_SMALL_MODEL + $DEFAULT_SENSE_VOICE_SMALL_TOKENS"
            )
    }

    private fun assertSileroVadAssetExists() {
        if (!assetExists("silero_vad.onnx")) throw IllegalStateException("Missing VAD asset: silero_vad.onnx")
    }

    private fun assetExists(assetPath: String): Boolean = try {
        application.assets.open(assetPath).use { }
        true
    } catch (_: IOException) {
        false
    }

    private fun selectMode(mode: FeatureMode) {
        if (isRecording) stopRecording()
        currentMode = mode
        offlinePanel.visibility = if (mode == FeatureMode.OFFLINE) View.VISIBLE else View.GONE
        realtimePanel.visibility = if (mode == FeatureMode.REALTIME) View.VISIBLE else View.GONE
        bidiPanel.visibility = if (mode == FeatureMode.BIDI) View.VISIBLE else View.GONE
        offlineTabButton.isSelected = mode == FeatureMode.OFFLINE
        realtimeTabButton.isSelected = mode == FeatureMode.REALTIME
        bidiTabButton.isSelected = mode == FeatureMode.BIDI
        statusText.text = when (mode) {
            FeatureMode.OFFLINE -> getString(R.string.status_offline_mode)
            FeatureMode.REALTIME -> getString(R.string.status_realtime_mode)
            FeatureMode.BIDI -> getString(R.string.status_bidi_mode)
        }
        val activePanel = when (mode) {
            FeatureMode.OFFLINE -> offlinePanel
            FeatureMode.REALTIME -> realtimePanel
            FeatureMode.BIDI -> bidiPanel
        }
        mainScrollView.post {
            mainScrollView.smoothScrollTo(0, maxOf(0, activePanel.top - 24))
        }
    }

    private fun pickAudioFile() {
        val intent = Intent(Intent.ACTION_OPEN_DOCUMENT).apply {
            addCategory(Intent.CATEGORY_OPENABLE)
            type = "audio/*"
            putExtra(Intent.EXTRA_MIME_TYPES, arrayOf("audio/wav", "audio/x-wav", "audio/wave"))
        }
        startActivityForResult(intent, REQUEST_PICK_AUDIO)
    }

    private fun startOfflineTranscription() {
        val uri = pickedAudioUri ?: return
        if (!modelsReady || isOfflineProcessing) return
        isOfflineProcessing = true
        runOfflineButton.isEnabled = false
        copyOfflineButton.isEnabled = false
        shareOfflineButton.isEnabled = false
        offlineResultText.text = getString(R.string.offline_processing)
        statusText.text = getString(R.string.offline_processing)

        asrExecutor.execute {
            try {
                val audio = contentResolver.openInputStream(uri)?.use { WavReader.read(it) }
                    ?: throw IllegalArgumentException("Unable to open selected audio")
                val samples16k = WavReader.resampleTo16k(audio)
                val lines = transcribeWithVad(samples16k)
                val text = formatOfflineLines(lines)
                runOnUiThread {
                    offlineResultText.text = text.ifBlank { getString(R.string.empty_transcript) }
                    copyOfflineButton.isEnabled = text.isNotBlank()
                    shareOfflineButton.isEnabled = text.isNotBlank()
                    statusText.text = getString(R.string.status_offline_done, lines.size)
                }
            } catch (e: Throwable) {
                Log.e(TAG, "Offline transcription failed", e)
                runOnUiThread {
                    offlineResultText.text = getString(R.string.offline_error, e.message ?: e.javaClass.simpleName)
                    statusText.text = getString(R.string.status_offline_mode)
                }
            } finally {
                isOfflineProcessing = false
                runOnUiThread { runOfflineButton.isEnabled = modelsReady && pickedAudioUri != null }
            }
        }
    }

    private fun transcribeWithVad(samples: FloatArray): List<OfflineLine> {
        vad.reset()
        val lines = mutableListOf<OfflineLine>()
        var offset = 0
        while (offset + VAD_WINDOW_SIZE <= samples.size) {
            vad.acceptWaveform(samples.copyOfRange(offset, offset + VAD_WINDOW_SIZE))
            offset += VAD_WINDOW_SIZE
            drainOfflineVad(lines)
        }
        if (offset < samples.size) vad.acceptWaveform(samples.copyOfRange(offset, samples.size))
        vad.flush()
        drainOfflineVad(lines)

        if (lines.isEmpty() && samples.isNotEmpty()) {
            val result = decodeResult(samples)
            if (result.text.isNotBlank()) {
                lines += OfflineLine(0.0, samples.size.toDouble() / sampleRateInHz, result.text.trim())
            }
        }
        vad.reset()
        return lines
    }

    private fun drainOfflineVad(lines: MutableList<OfflineLine>) {
        while (!vad.empty()) {
            val segment = vad.front()
            vad.pop()
            val result = decodeResult(segment.samples)
            val text = result.text.trim()
            if (text.isNotBlank()) {
                val start = segment.start.toDouble() / sampleRateInHz
                val end = start + segment.samples.size.toDouble() / sampleRateInHz
                lines += OfflineLine(start, end, text)
            }
        }
    }

    private fun startRecording(mode: RecordingMode) {
        if (!modelsReady || isRecording) return
        if (!initMicrophone()) return
        currentRecordingMode = mode
        if (mode == RecordingMode.REALTIME) clearRealtime() else clearBidi()
        asrExecutor.submit {
            resetSimulateStreamingState()
            vad.reset()
        }.get()
        audioRecord!!.startRecording()
        isRecording = true
        updateRecordButtons()
        statusText.text = if (mode == RecordingMode.REALTIME) getString(R.string.status_realtime_recording) else getString(R.string.status_bidi_recording)
        recordingThread = thread(start = true) { processSamples(mode) }
    }

    private fun stopRecording() {
        val stoppingMode = currentRecordingMode
        isRecording = false
        audioRecord?.let { record ->
            try {
                if (record.recordingState == AudioRecord.RECORDSTATE_RECORDING) record.stop()
                Unit
            } catch (e: IllegalStateException) {
                Log.w(TAG, "AudioRecord.stop() failed", e)
            } finally {
                record.release()
            }
        }
        audioRecord = null
        recordingThread?.join(1000)
        recordingThread = null

        asrExecutor.execute {
            if (::vad.isInitialized) {
                vad.flush()
                drainRealtimeVadSegments(stoppingMode)
                if (speechStarted && lastPartialText.isNotBlank()) {
                    appendFinalForMode(lastPartialText, lastPartialLanguage, stoppingMode)
                }
                resetSimulateStreamingState()
            }
        }
        currentRecordingMode = null
        updateRecordButtons()
        statusText.text = when (currentMode) {
            FeatureMode.OFFLINE -> getString(R.string.status_offline_mode)
            FeatureMode.REALTIME -> getString(R.string.status_realtime_mode)
            FeatureMode.BIDI -> getString(R.string.status_bidi_mode)
        }
    }

    private fun processSamples(mode: RecordingMode) {
        val buffer = ShortArray(VAD_WINDOW_SIZE)
        while (isRecording && currentRecordingMode == mode) {
            val record = audioRecord ?: break
            val ret = try { record.read(buffer, 0, buffer.size) } catch (e: IllegalStateException) { break }
            if (ret > 0) {
                val samples = FloatArray(ret) { buffer[it] / 32768.0f }
                asrExecutor.execute { processSimulateStreaming(samples, mode) }
            }
        }
    }

    private fun initMicrophone(): Boolean {
        if (ActivityCompat.checkSelfPermission(this, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            ActivityCompat.requestPermissions(this, permissions, REQUEST_RECORD_AUDIO_PERMISSION)
            return false
        }
        val numBytes = AudioRecord.getMinBufferSize(sampleRateInHz, channelConfig, audioFormat)
        if (numBytes <= 0) return false
        audioRecord = AudioRecord(audioSource, sampleRateInHz, channelConfig, audioFormat, numBytes * 2)
        return audioRecord?.state == AudioRecord.STATE_INITIALIZED
    }

    private fun resetSimulateStreamingState() {
        audioBuffer.clear()
        vadOffset = 0
        speechStarted = false
        lastDecodeTimeSeconds = 0.0
        lastPartialDecodeCostSeconds = 0.0
        lastPartialText = ""
        lastPartialLanguage = AsrLanguage.UNKNOWN
    }

    private fun processSimulateStreaming(samples: FloatArray, mode: RecordingMode) {
        if (!::recognizer.isInitialized || !::vad.isInitialized) return
        samples.forEach { audioBuffer.add(it) }

        while (vadOffset + VAD_WINDOW_SIZE <= audioBuffer.size) {
            val chunk = audioBuffer.toFloatArray(vadOffset, vadOffset + VAD_WINDOW_SIZE)
            vad.acceptWaveform(chunk)
            vadOffset += VAD_WINDOW_SIZE
            if (!speechStarted && vad.isSpeechDetected()) {
                speechStarted = true
                lastDecodeTimeSeconds = nowSeconds()
            }
        }
        if (!speechStarted) trimPreRoll()
        maybeDecodePartial(mode)
        drainRealtimeVadSegments(mode)
    }

    private fun trimPreRoll() {
        val cap = PRE_ROLL_WINDOWS * VAD_WINDOW_SIZE
        if (audioBuffer.size > cap) {
            val drop = audioBuffer.size - cap
            audioBuffer.subList(0, drop).clear()
            vadOffset = maxOf(0, vadOffset - drop)
        }
    }

    private fun maybeDecodePartial(mode: RecordingMode) {
        if (!speechStarted || audioBuffer.isEmpty()) return
        val now = nowSeconds()
        val bufferSeconds = audioBuffer.size.toDouble() / sampleRateInHz
        val due = now - lastDecodeTimeSeconds > maxOf(PARTIAL_DECODE_INTERVAL_SECONDS, lastPartialDecodeCostSeconds)
        if (bufferSeconds <= PARTIAL_DECODE_MAX_SECONDS && due) {
            val start = maxOf(0, audioBuffer.size - (PARTIAL_TAIL_SECONDS * sampleRateInHz).toInt())
            val tail = audioBuffer.toFloatArray(start, audioBuffer.size)
            val t0 = nowSeconds()
            val result = decodeResult(tail)
            lastPartialDecodeCostSeconds = nowSeconds() - t0
            val text = result.text.trim()
            if (text.isNotBlank() && text != lastPartialText) {
                val lang = AsrLanguage.fromSenseVoiceTag(result.lang, text)
                lastPartialText = text
                lastPartialLanguage = lang
                updatePartialForMode(text, lang, mode)
            }
            lastDecodeTimeSeconds = now
        } else if (bufferSeconds > PARTIAL_DECODE_MAX_SECONDS && lastDecodeTimeSeconds != Double.POSITIVE_INFINITY) {
            lastDecodeTimeSeconds = Double.POSITIVE_INFINITY
        }
    }

    private fun drainRealtimeVadSegments(mode: RecordingMode?) {
        while (::vad.isInitialized && !vad.empty()) {
            val segment = vad.front()
            vad.pop()
            val result = decodeResult(segment.samples)
            val text = result.text.trim()
            if (text.isNotBlank()) {
                val lang = AsrLanguage.fromSenseVoiceTag(result.lang, text)
                appendFinalForMode(text, lang, mode)
            }
            audioBuffer.clear()
            vadOffset = 0
            speechStarted = false
            lastPartialText = ""
            lastPartialLanguage = AsrLanguage.UNKNOWN
            lastDecodeTimeSeconds = 0.0
            lastPartialDecodeCostSeconds = 0.0
        }
    }

    private fun decodeResult(samples: FloatArray): OfflineRecognizerResult {
        val stream = recognizer.createStream()
        return try {
            stream.acceptWaveform(samples, sampleRateInHz)
            recognizer.decode(stream)
            recognizer.getResult(stream)
        } finally {
            stream.release()
        }
    }

    private fun ArrayList<Float>.toFloatArray(start: Int, end: Int): FloatArray {
        val out = FloatArray(end - start)
        for (i in start until end) out[i - start] = this[i]
        return out
    }

    private fun nowSeconds(): Double = SystemClock.elapsedRealtimeNanos() / 1_000_000_000.0

    private fun clearRealtime() {
        realtimeSentences.clear()
        realtimeTranslations.clear()
        realtimePartial = ""
        refreshRealtimeViews()
    }

    private fun clearBidi() {
        bidiLeftEntries.clear()
        bidiRightEntries.clear()
        bidiLeftTemp = ""
        bidiRightTemp = ""
        refreshBidiViews()
    }

    private fun updatePartialForMode(text: String, language: AsrLanguage, mode: RecordingMode) {
        runOnUiThread {
            if (mode == RecordingMode.REALTIME) {
                realtimePartial = text
                refreshRealtimeViews()
            } else {
                when (language.panelSide) {
                    PanelSide.LEFT -> { bidiLeftTemp = text; bidiRightTemp = "" }
                    PanelSide.RIGHT -> { bidiRightTemp = text; bidiLeftTemp = "" }
                }
                refreshBidiViews()
            }
        }
    }

    private fun appendFinalForMode(text: String, language: AsrLanguage, mode: RecordingMode?) {
        runOnUiThread {
            if (mode == RecordingMode.BIDI) {
                val chunks = splitTextByLanguage(text, language)
                for (chunk in chunks.ifEmpty { listOf(LanguageChunk(language, text)) }) {
                    val target = if (chunk.language.panelSide == PanelSide.LEFT) leftBidiTarget() else rightBidiTarget()
                    val translation = LocalTranslationEngine.translate(chunk.text, chunk.language, target).text
                    val entry = BidiEntry(chunk.text, translation, chunk.language)
                    if (chunk.language.panelSide == PanelSide.LEFT) bidiLeftEntries += entry else bidiRightEntries += entry
                }
                bidiLeftTemp = ""
                bidiRightTemp = ""
                refreshBidiViews()
            } else {
                realtimeSentences += text
                realtimePartial = ""
                if (realtimeTranslationSwitch.isChecked) {
                    val target = realtimeTarget()
                    realtimeTranslations += LocalTranslationEngine.translate(text, language, target).text
                }
                refreshRealtimeViews()
            }
        }
    }

    private fun refreshRealtimeViews() {
        val transcript = buildString {
            append(realtimeSentences.takeLast(MAX_SENTENCES).joinToString("\n"))
            if (realtimePartial.isNotBlank()) {
                if (isNotEmpty()) append('\n')
                append(realtimePartial)
            }
        }
        realtimeTranscriptText.text = transcript.ifBlank { getString(R.string.realtime_transcript_hint) }
        realtimeTranslationText.text = if (!realtimeTranslationSwitch.isChecked) {
            getString(R.string.translation_disabled)
        } else if (realtimeTranslations.isEmpty()) {
            getString(R.string.realtime_translation_hint)
        } else {
            realtimeTranslations.takeLast(MAX_SENTENCES).joinToString("\n")
        }
        copyRealtimeButton.isEnabled = transcript.isNotBlank()
    }

    private fun refreshBidiViews() {
        val leftDisplay = if (isPanelSwapped) bidiRightEntries else bidiLeftEntries
        val rightDisplay = if (isPanelSwapped) bidiLeftEntries else bidiRightEntries
        val leftTemp = if (isPanelSwapped) bidiRightTemp else bidiLeftTemp
        val rightTemp = if (isPanelSwapped) bidiLeftTemp else bidiRightTemp
        val zhKoTitle = "中文 / 한국어 → ${leftBidiTarget().displayName}"
        val enJaTitle = "English / 日本語 → ${rightBidiTarget().displayName}"
        bidiLeftText.text = formatBidiPanel(if (isPanelSwapped) enJaTitle else zhKoTitle, leftDisplay, leftTemp)
        bidiRightText.text = formatBidiPanel(if (isPanelSwapped) zhKoTitle else enJaTitle, rightDisplay, rightTemp)
        copyBidiButton.isEnabled = bidiLeftEntries.isNotEmpty() || bidiRightEntries.isNotEmpty()
    }

    private fun formatBidiPanel(title: String, entries: List<BidiEntry>, temp: String): String {
        if (entries.isEmpty() && temp.isBlank()) return "$title\n\n${getString(R.string.bidi_panel_hint)}"
        return buildString {
            append(title).append("\n\n")
            entries.forEachIndexed { index, entry ->
                append(index + 1).append(". [").append(entry.sourceLanguage.displayTag).append("] ")
                    .append(entry.source).append('\n')
                append("   ").append(entry.translation).append("\n\n")
            }
            if (temp.isNotBlank()) append("… ").append(temp)
        }
    }

    private fun formatBidiExport(): String = buildString {
        append(formatBidiPanel("中文 / 한국어 → ${leftBidiTarget().displayName}", bidiLeftEntries, ""))
        append("\n\n")
        append(formatBidiPanel("English / 日本語 → ${rightBidiTarget().displayName}", bidiRightEntries, ""))
    }

    private fun formatOfflineLines(lines: List<OfflineLine>): String {
        return lines.joinToString("\n") { line ->
            "[${formatTime(line.startSeconds)} - ${formatTime(line.endSeconds)}] ${line.text}"
        }
    }

    private fun formatTime(seconds: Double): String {
        val totalMs = (seconds * 1000).toLong()
        val minutes = totalMs / 60000
        val secs = (totalMs % 60000) / 1000
        val ms = totalMs % 1000
        return "%02d:%02d.%03d".format(Locale.US, minutes, secs, ms)
    }

    private fun updateRecordButtons() {
        realtimeRecordButton.text = if (isRecording && currentRecordingMode == RecordingMode.REALTIME) getString(R.string.stop) else getString(R.string.start)
        bidiRecordButton.text = if (isRecording && currentRecordingMode == RecordingMode.BIDI) getString(R.string.stop) else getString(R.string.start)
        realtimeRecordButton.isEnabled = modelsReady && (!isRecording || currentRecordingMode == RecordingMode.REALTIME)
        bidiRecordButton.isEnabled = modelsReady && (!isRecording || currentRecordingMode == RecordingMode.BIDI)
    }

    private fun realtimeTarget(): TargetLanguage = TargetLanguage.fromPosition(realtimeTargetSpinner.selectedItemPosition)
    private fun leftBidiTarget(): TargetLanguage = TargetLanguage.fromPosition(bidiLeftTargetSpinner.selectedItemPosition)
    private fun rightBidiTarget(): TargetLanguage = TargetLanguage.fromPosition(bidiRightTargetSpinner.selectedItemPosition)

    private fun copyText(label: String, text: String) {
        val clipboard = getSystemService(Context.CLIPBOARD_SERVICE) as ClipboardManager
        clipboard.setPrimaryClip(ClipData.newPlainText(label, text))
        Toast.makeText(this, getString(R.string.copied), Toast.LENGTH_SHORT).show()
    }

    private fun shareText(title: String, text: String) {
        val intent = Intent(Intent.ACTION_SEND).apply {
            type = "text/plain"
            putExtra(Intent.EXTRA_SUBJECT, title)
            putExtra(Intent.EXTRA_TEXT, text)
        }
        startActivity(Intent.createChooser(intent, title))
    }

    private fun queryDisplayName(uri: Uri): String? {
        return contentResolver.query(uri, arrayOf(android.provider.OpenableColumns.DISPLAY_NAME), null, null, null)
            ?.use { cursor ->
                if (cursor.moveToFirst()) cursor.getString(0) else null
            }
    }

    private fun android.content.ContentResolver.takePersistableUriPermissionIfPossible(uri: Uri, flags: Int) {
        try {
            val takeFlags = flags and (Intent.FLAG_GRANT_READ_URI_PERMISSION or Intent.FLAG_GRANT_WRITE_URI_PERMISSION)
            if (takeFlags != 0) takePersistableUriPermission(uri, takeFlags)
        } catch (_: SecurityException) {
        }
    }
}
