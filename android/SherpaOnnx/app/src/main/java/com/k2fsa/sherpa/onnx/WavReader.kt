package com.k2fsa.sherpa.onnx

import java.io.ByteArrayInputStream
import java.io.EOFException
import java.io.InputStream
import kotlin.math.roundToInt

data class PcmAudio(val samples: FloatArray, val sampleRate: Int)

object WavReader {
    fun read(input: InputStream): PcmAudio {
        val bytes = input.use { it.readBytes() }
        val reader = ByteArrayInputStream(bytes)
        if (reader.readAscii(4) != "RIFF") throw IllegalArgumentException("Only RIFF/WAV files are supported")
        reader.skipFully(4) // chunk size
        if (reader.readAscii(4) != "WAVE") throw IllegalArgumentException("Invalid WAV file")

        var audioFormat = 0
        var channels = 0
        var sampleRate = 0
        var bitsPerSample = 0
        var data: ByteArray? = null

        while (reader.available() >= 8) {
            val id = reader.readAscii(4)
            val size = reader.readIntLE()
            if (size < 0 || size > reader.available()) break
            val chunk = ByteArray(size)
            if (reader.read(chunk) != size) throw EOFException("Unexpected end of WAV chunk")
            if (size % 2 == 1 && reader.available() > 0) reader.skipFully(1)

            when (id) {
                "fmt " -> {
                    val fmt = ByteArrayInputStream(chunk)
                    audioFormat = fmt.readShortLE()
                    channels = fmt.readShortLE()
                    sampleRate = fmt.readIntLE()
                    fmt.skipFully(6) // byte rate + block align
                    bitsPerSample = fmt.readShortLE()
                }
                "data" -> data = chunk
            }
        }

        val wavData = data ?: throw IllegalArgumentException("WAV data chunk not found")
        if (channels <= 0) throw IllegalArgumentException("Invalid WAV channel count")
        if (sampleRate <= 0) throw IllegalArgumentException("Invalid WAV sample rate")
        if (audioFormat != 1 && audioFormat != 3) {
            throw IllegalArgumentException("Unsupported WAV format $audioFormat. Use PCM int or IEEE float WAV.")
        }

        val samples = decodeSamples(wavData, audioFormat, channels, bitsPerSample)
        return PcmAudio(samples, sampleRate)
    }

    fun resampleTo16k(audio: PcmAudio): FloatArray {
        if (audio.sampleRate == 16000) return audio.samples
        if (audio.samples.isEmpty()) return audio.samples

        val ratio = 16000.0 / audio.sampleRate.toDouble()
        val outSize = maxOf(1, (audio.samples.size * ratio).roundToInt())
        val out = FloatArray(outSize)
        for (i in out.indices) {
            val src = i / ratio
            val left = src.toInt().coerceIn(0, audio.samples.lastIndex)
            val right = (left + 1).coerceAtMost(audio.samples.lastIndex)
            val frac = (src - left).toFloat()
            out[i] = audio.samples[left] * (1.0f - frac) + audio.samples[right] * frac
        }
        return out
    }

    private fun decodeSamples(data: ByteArray, format: Int, channels: Int, bits: Int): FloatArray {
        val bytesPerSample = bits / 8
        if (bytesPerSample <= 0) throw IllegalArgumentException("Invalid WAV bits per sample: $bits")
        val frameSize = bytesPerSample * channels
        val frames = data.size / frameSize
        val out = FloatArray(frames)

        for (frame in 0 until frames) {
            var sum = 0.0f
            for (channel in 0 until channels) {
                val offset = frame * frameSize + channel * bytesPerSample
                sum += when {
                    format == 3 && bits == 32 -> data.float32LE(offset)
                    format == 1 && bits == 8 -> ((data[offset].toInt() and 0xFF) - 128) / 128.0f
                    format == 1 && bits == 16 -> data.int16LE(offset) / 32768.0f
                    format == 1 && bits == 24 -> data.int24LE(offset) / 8388608.0f
                    format == 1 && bits == 32 -> data.int32LE(offset) / 2147483648.0f
                    else -> throw IllegalArgumentException("Unsupported WAV sample format: format=$format bits=$bits")
                }
            }
            out[frame] = (sum / channels).coerceIn(-1.0f, 1.0f)
        }
        return out
    }
}

private fun ByteArrayInputStream.readAscii(n: Int): String {
    val b = ByteArray(n)
    if (read(b) != n) throw EOFException()
    return String(b, Charsets.US_ASCII)
}

private fun ByteArrayInputStream.readShortLE(): Int {
    val b0 = read()
    val b1 = read()
    if (b0 < 0 || b1 < 0) throw EOFException()
    return b0 or (b1 shl 8)
}

private fun ByteArrayInputStream.readIntLE(): Int {
    val b0 = read()
    val b1 = read()
    val b2 = read()
    val b3 = read()
    if (b0 < 0 || b1 < 0 || b2 < 0 || b3 < 0) throw EOFException()
    return b0 or (b1 shl 8) or (b2 shl 16) or (b3 shl 24)
}

private fun ByteArrayInputStream.skipFully(n: Int) {
    var remaining = n.toLong()
    while (remaining > 0) {
        val skipped = skip(remaining)
        if (skipped <= 0) throw EOFException()
        remaining -= skipped
    }
}

private fun ByteArray.int16LE(offset: Int): Short =
    ((this[offset].toInt() and 0xFF) or (this[offset + 1].toInt() shl 8)).toShort()

private fun ByteArray.int24LE(offset: Int): Int {
    var value = (this[offset].toInt() and 0xFF) or
            ((this[offset + 1].toInt() and 0xFF) shl 8) or
            ((this[offset + 2].toInt() and 0xFF) shl 16)
    if (value and 0x800000 != 0) value = value or -0x1000000
    return value
}

private fun ByteArray.int32LE(offset: Int): Int =
    (this[offset].toInt() and 0xFF) or
            ((this[offset + 1].toInt() and 0xFF) shl 8) or
            ((this[offset + 2].toInt() and 0xFF) shl 16) or
            (this[offset + 3].toInt() shl 24)

private fun ByteArray.float32LE(offset: Int): Float = Float.fromBits(int32LE(offset))

