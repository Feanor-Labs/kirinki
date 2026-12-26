package ai.feanorlabs.kirinki

import org.junit.Assert.assertEquals
import org.junit.Assert.fail
import org.junit.Test
import java.io.ByteArrayOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder

class KirinkiAudioTest {

    @Test
    fun testPcm16ToFloatConversion() {
        val pcm = shortArrayOf(-32768, -16384, 0, 16384, 32767)
        val flt = KirinkiAudio.pcm16ToFloat(pcm)
        assertEquals(-1.0f, flt[0], 1e-6f)
        assertEquals(-0.5f, flt[1], 1e-6f)
        assertEquals(0.0f, flt[2], 1e-6f)
        assertEquals(0.5f, flt[3], 1e-6f)
        assertEquals(32767.0f / 32768.0f, flt[4], 1e-6f)
    }

    @Test
    fun testDecodeWavWithMetadataJunkChunk() {
        val samples = shortArrayOf(0, 16384, -16384, 8192)
        val wav = buildWav(samples, sampleRate = 16_000, channels = 1, bitsPerSample = 16, includeJunkChunk = true)
        val decoded = KirinkiAudio.decodeWavPcm16Mono16k(wav)
        assertEquals(4, decoded.size)
        assertEquals(0.0f, decoded[0], 1e-6f)
        assertEquals(0.5f, decoded[1], 1e-6f)
        assertEquals(-0.5f, decoded[2], 1e-6f)
        assertEquals(0.25f, decoded[3], 1e-6f)
    }

    @Test
    fun testRejectInvalidWavs() {
        try {
            KirinkiAudio.decodeWavPcm16Mono16k(ByteArray(10))
            fail("Expected short WAV to throw")
        } catch (_: KirinkiAudioException) {
            // expected
        }
        try {
            val badRate = buildWav(shortArrayOf(0, 0), sampleRate = 44_100, channels = 1, bitsPerSample = 16)
            KirinkiAudio.decodeWavPcm16Mono16k(badRate)
            fail("Expected 44.1 kHz WAV to throw")
        } catch (_: KirinkiAudioException) {
            // expected
        }
        try {
            val stereo = buildWav(shortArrayOf(0, 0), sampleRate = 16_000, channels = 2, bitsPerSample = 16)
            KirinkiAudio.decodeWavPcm16Mono16k(stereo)
            fail("Expected stereo WAV to throw")
        } catch (_: KirinkiAudioException) {
            // expected
        }
    }

    private fun buildWav(
        samples: ShortArray,
        sampleRate: Int,
        channels: Int,
        bitsPerSample: Int,
        includeJunkChunk: Boolean = false,
    ): ByteArray {
        val dataBytes = ByteBuffer.allocate(samples.size * 2).order(ByteOrder.LITTLE_ENDIAN)
        for (s in samples) dataBytes.putShort(s)

        val body = ByteArrayOutputStream()
        // fmt chunk (16 bytes payload)
        val fmt = ByteBuffer.allocate(24).order(ByteOrder.LITTLE_ENDIAN)
        fmt.put("fmt ".toByteArray(Charsets.US_ASCII))
        fmt.putInt(16)
        fmt.putShort(1) // PCM
        fmt.putShort(channels.toShort())
        fmt.putInt(sampleRate)
        fmt.putInt(sampleRate * channels * (bitsPerSample / 8))
        fmt.putShort((channels * (bitsPerSample / 8)).toShort())
        fmt.putShort(bitsPerSample.toShort())
        body.write(fmt.array())

        if (includeJunkChunk) {
            // Odd-length JUNK chunk (5 bytes) to test RIFF word-alignment padding
            val junk = ByteBuffer.allocate(14).order(ByteOrder.LITTLE_ENDIAN)
            junk.put("JUNK".toByteArray(Charsets.US_ASCII))
            junk.putInt(5)
            junk.put(byteArrayOf(1, 2, 3, 4, 5, 0))
            body.write(junk.array())
        }

        val dataHdr = ByteBuffer.allocate(8).order(ByteOrder.LITTLE_ENDIAN)
        dataHdr.put("data".toByteArray(Charsets.US_ASCII))
        dataHdr.putInt(dataBytes.capacity())
        body.write(dataHdr.array())
        body.write(dataBytes.array())

        val bodyArr = body.toByteArray()
        val riff = ByteBuffer.allocate(12 + bodyArr.size).order(ByteOrder.LITTLE_ENDIAN)
        riff.put("RIFF".toByteArray(Charsets.US_ASCII))
        riff.putInt(4 + bodyArr.size)
        riff.put("WAVE".toByteArray(Charsets.US_ASCII))
        riff.put(bodyArr)
        return riff.array()
    }
}
