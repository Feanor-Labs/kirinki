package ai.feanorlabs.kirinki

import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.min

/**
 * Audio loading and PCM conversion utilities for 16 kHz mono Kirinki inputs.
 *
 * Mirrors `SlaneyMelFrontend.loadWavPCM16Mono16k` in Swift and adds zero-overhead
 * `ShortArray` helpers for Android `AudioRecord` (`ENCODING_PCM_16BIT`).
 */
object KirinkiAudio {
    const val SAMPLE_RATE: Int = 16_000

    /**
     * Converts 16-bit signed linear PCM samples (`AudioRecord` `ENCODING_PCM_16BIT`) to
     * Float32 samples normalized to `[-1.0, 1.0]`.
     */
    @JvmStatic
    @JvmOverloads
    fun pcm16ToFloat(pcm16: ShortArray, count: Int = pcm16.size): FloatArray {
        val n = min(count, pcm16.size)
        require(n >= 0) { "count must be >= 0, got $count" }
        val out = FloatArray(n)
        val scale = 1.0f / 32768.0f
        for (i in 0 until n) {
            out[i] = pcm16[i].toFloat() * scale
        }
        return out
    }

    /**
     * Loads a 16 kHz, 16-bit PCM mono RIFF WAV file as Float32 samples in `[-1.0, 1.0]`.
     *
     * Scans RIFF subchunks so WAV files containing `LIST`, `JUNK`, or `fact` metadata chunks
     * before `data` are parsed cleanly.
     */
    @JvmStatic
    fun loadWavPcm16Mono16k(file: File): FloatArray {
        if (!file.isFile) {
            throw KirinkiAudioException("WAV file does not exist: ${file.absolutePath}")
        }
        return decodeWavPcm16Mono16k(file.readBytes())
    }

    /**
     * Decodes a 16 kHz, 16-bit PCM mono RIFF WAV byte buffer into Float32 samples in `[-1.0, 1.0]`.
     */
    @JvmStatic
    fun decodeWavPcm16Mono16k(bytes: ByteArray): FloatArray {
        if (bytes.size < 44) {
            throw KirinkiAudioException("WAV buffer is shorter than 44-byte RIFF header (${bytes.size} bytes)")
        }
        if (bytes[0] != 'R'.code.toByte() || bytes[1] != 'I'.code.toByte() ||
            bytes[2] != 'F'.code.toByte() || bytes[3] != 'F'.code.toByte() ||
            bytes[8] != 'W'.code.toByte() || bytes[9] != 'A'.code.toByte() ||
            bytes[10] != 'V'.code.toByte() || bytes[11] != 'E'.code.toByte()
        ) {
            throw KirinkiAudioException("Invalid RIFF/WAVE header")
        }

        val buf = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        var offset = 12
        var dataStart = -1
        var dataSize = 0
        var audioFormat = 1
        var channels = 1
        var sampleRate = SAMPLE_RATE
        var bitsPerSample = 16

        while (offset + 8 <= bytes.size) {
            val tag = String(bytes, offset, 4, Charsets.US_ASCII)
            val chunkSize = buf.getInt(offset + 4)
            if (chunkSize < 0) {
                throw KirinkiAudioException("Corrupt negative WAV chunk size for '$tag'")
            }
            val payloadStart = offset + 8
            val available = bytes.size - payloadStart
            if (tag == "fmt " && chunkSize >= 16 && available >= 16) {
                audioFormat = buf.getShort(payloadStart).toInt() and 0xFFFF
                channels = buf.getShort(payloadStart + 2).toInt() and 0xFFFF
                sampleRate = buf.getInt(payloadStart + 4)
                bitsPerSample = buf.getShort(payloadStart + 14).toInt() and 0xFFFF
            } else if (tag == "data") {
                dataStart = payloadStart
                dataSize = min(chunkSize, maxOf(0, available))
                break
            }
            val paddedSize = chunkSize + (chunkSize and 1)
            val nextOffset = payloadStart.toLong() + paddedSize.toLong()
            if (nextOffset > bytes.size.toLong() || nextOffset <= offset.toLong()) break
            offset = nextOffset.toInt()
        }

        if (dataStart < 0) {
            throw KirinkiAudioException("WAV file missing 'data' chunk")
        }
        if (audioFormat != 1 || channels != 1 || sampleRate != SAMPLE_RATE || bitsPerSample != 16) {
            throw KirinkiAudioException(
                "Expected 16 kHz 16-bit mono PCM WAV (format=1, ch=1, sr=16000, bps=16), " +
                    "got format=$audioFormat, ch=$channels, sr=$sampleRate, bps=$bitsPerSample",
            )
        }

        val nSamples = dataSize / 2
        val out = FloatArray(nSamples)
        val scale = 1.0f / 32768.0f
        var pos = dataStart
        for (i in 0 until nSamples) {
            out[i] = buf.getShort(pos).toFloat() * scale
            pos += 2
        }
        return out
    }
}
