package ai.feanorlabs.kirinki

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Assert.fail
import org.junit.Test
import java.io.ByteArrayInputStream
import java.io.ByteArrayOutputStream
import java.io.File
import java.io.IOException
import java.nio.file.Files
import java.security.MessageDigest
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

class KirinkiModelsAndDownloaderTest {

    @Test
    fun testModelRegistryAndCore12Metadata() {
        assertEquals("FeanorLabs/Kirinki-110M", KirinkiModel.EN_110M.huggingFaceRepoId)
        assertEquals("FeanorLabs/Kirinki-Global", KirinkiModel.GLOBAL.huggingFaceRepoId)
        assertEquals("mgrev/Kirinki-Global", KirinkiModel.GLOBAL.fallbackHuggingFaceRepoId)
        assertEquals("portable/kirinki-110m-v2-719d142a0191ac46.zip", KirinkiModel.EN_110M.portableArchivePath)
        assertEquals("kirinki-110m-v2.kbin", KirinkiModel.EN_110M.kbinFileName)
        assertEquals("kirinki-global-v1.kbin", KirinkiModel.GLOBAL.kbinFileName)
        assertEquals(64, KirinkiModel.EN_110M.portableArchiveSha256.length)
        assertEquals(64, KirinkiModel.GLOBAL.portableArchiveSha256.length)
        assertEquals(64, KirinkiModel.EN_110M.kbinFileSha256.length)
        assertEquals(64, KirinkiModel.GLOBAL.kbinFileSha256.length)
        assertEquals(
            "719d142a0191ac46a5f030460d5048e6e45138eb095f869c747cef5504ac2074",
            KirinkiModel.EN_110M.portableArchiveSha256,
        )
        assertEquals(
            "2fb22bebc06c4b0a3a999cd9a12eb2ca34da75677db4b004b38954c83963554f",
            KirinkiModel.EN_110M.kbinFileSha256,
        )
        assertEquals(
            "ac0e9efac7337aac28cd6973a9b3bb8741a36a7e578417e9153ed451063d39e9",
            KirinkiModel.GLOBAL.portableArchiveSha256,
        )
        assertEquals(75_768_395L, KirinkiModel.EN_110M.expectedArchiveBytes)
        assertEquals(82_320_960L, KirinkiModel.EN_110M.unpackedKbinBytes)
        assertEquals(133_233_274L, KirinkiModel.GLOBAL.expectedArchiveBytes)
        assertEquals(138_551_104L, KirinkiModel.GLOBAL.unpackedKbinBytes)
        assertEquals(KirinkiModel.EN_110M, KirinkiModel.fromKey("kirinki-110m"))
        assertEquals(KirinkiModel.GLOBAL, KirinkiModel.fromKey("multilingual"))
        assertEquals(2, KirinkiModel.GLOBAL.downloadUrls().size)
        assertEquals(1, KirinkiModel.EN_110M.downloadUrls().size)

        assertEquals(12, Core12Language.entries.size)
        assertEquals(12, Core12Language.entries.map { it.promptTokenId }.toSet().size)
        assertEquals(21, Core12Language.AUTO_TOKEN_ID)
        assertEquals(Core12Language.ZH, Core12Language.fromCode("zh-Hans"))
        assertEquals(Core12Language.PT, Core12Language.fromCode("pt_BR"))
        assertNull(Core12Language.fromCode("auto"))
        assertNull(Core12Language.fromCode("und"))

        assertEquals(221, TranscriptMode.VERBATIM.globalPromptTokenId)
        assertEquals(222, TranscriptMode.CLEAN.globalPromptTokenId)
    }

    @Test
    fun testDownloaderZipVerificationCachingAndFallback() {
        val tmpDir = Files.createTempDirectory("kirinki-dl-test").toFile()
        try {
            val kbinPayload = "KBIN_DUMMY_PAYLOAD_12345".toByteArray(Charsets.UTF_8)
            val zipBytes = createZipBytes(mapOf("kirinki-global-v1.kbin" to kbinPayload))
            val expectedSha = sha256Hex(zipBytes)

            val attemptedUrls = ArrayList<String>()
            val transport = DownloadTransport { url ->
                attemptedUrls.add(url)
                if (url.contains("primary-fail")) {
                    throw IOException("Simulated 503 on primary mirror")
                }
                ByteArrayInputStream(zipBytes) to zipBytes.size.toLong()
            }

            var lastProgress = 0L
            val downloader = KirinkiModelDownloader(transport)
            val urls = listOf("https://primary-fail.test/model.zip", "https://fallback.test/model.zip")

            val first = downloader.ensureDownloaded(
                model = KirinkiModel.GLOBAL,
                cacheRoot = tmpDir,
                expectedSha256 = expectedSha,
                verifySha256 = true,
                candidateUrls = urls,
                progressListener = { done, _ -> lastProgress = done },
            )
            assertTrue(first.downloadedFresh)
            assertEquals(expectedSha, first.sha256)
            assertEquals(zipBytes.size.toLong(), lastProgress)
            assertEquals(2, attemptedUrls.size)
            assertTrue(first.kbinFile.isFile)
            assertEquals("KBIN_DUMMY_PAYLOAD_12345", first.kbinFile.readText(Charsets.UTF_8))

            // Second call hits verified local cache with zero network requests
            val second = downloader.ensureDownloaded(
                model = KirinkiModel.GLOBAL,
                cacheRoot = tmpDir,
                expectedSha256 = expectedSha,
                verifySha256 = true,
                candidateUrls = urls,
            )
            assertFalse(second.downloadedFresh)
            assertEquals(first.kbinFile.absolutePath, second.kbinFile.absolutePath)
            assertEquals(2, attemptedUrls.size)
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun testDownloaderRejectsSha256MismatchAndZipSlip() {
        val tmpDir = Files.createTempDirectory("kirinki-dl-sec").toFile()
        try {
            val goodZip = createZipBytes(mapOf("kirinki-110m-v2.kbin" to byteArrayOf(1, 2, 3, 4)))
            val wrongSha = "0".repeat(64)
            val dlBadSha = KirinkiModelDownloader { _ -> ByteArrayInputStream(goodZip) to goodZip.size.toLong() }
            try {
                dlBadSha.ensureDownloaded(
                    model = KirinkiModel.EN_110M,
                    cacheRoot = tmpDir,
                    expectedSha256 = wrongSha,
                    verifySha256 = true,
                    candidateUrls = listOf("https://test.local/110m.zip"),
                )
                fail("Expected SHA-256 mismatch to throw KirinkiDownloadException")
            } catch (e: KirinkiDownloadException) {
                assertTrue(e.message!!.contains("SHA-256 mismatch"))
            }

            // Zip-Slip attack archive
            val evilZip = createZipBytes(mapOf("../../escaped.txt" to "pwned".toByteArray()))
            val dlEvil = KirinkiModelDownloader { _ -> ByteArrayInputStream(evilZip) to evilZip.size.toLong() }
            try {
                dlEvil.ensureDownloaded(
                    model = KirinkiModel.EN_110M,
                    cacheRoot = tmpDir,
                    expectedSha256 = sha256Hex(evilZip),
                    verifySha256 = true,
                    candidateUrls = listOf("https://test.local/evil.zip"),
                )
                fail("Expected Zip-Slip entry to throw KirinkiDownloadException")
            } catch (e: KirinkiDownloadException) {
                assertTrue(e.message!!.contains("Zip-Slip"))
            }
            assertFalse(File(tmpDir, "escaped.txt").exists())
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    @Test
    fun testDownloaderFetchesHuggingFaceConfigJson() {
        val tmpDir = Files.createTempDirectory("kirinki-dl-hf-cfg").toFile()
        try {
            val zipBytes = createZipBytes(mapOf("kirinki-global-v1.kbin" to "KBIN".toByteArray()))
            val expectedSha = sha256Hex(zipBytes)
            val seen = ArrayList<String>()
            val downloader = KirinkiModelDownloader { url ->
                seen.add(url)
                if (url.endsWith("/config.json")) {
                    ByteArrayInputStream("{\"model_type\":\"cohere_asr_v2\"}".toByteArray()) to 29L
                } else {
                    ByteArrayInputStream(zipBytes) to zipBytes.size.toLong()
                }
            }

            val res = downloader.ensureDownloaded(
                model = KirinkiModel.GLOBAL,
                cacheRoot = tmpDir,
                expectedSha256 = expectedSha,
                verifySha256 = true,
                candidateUrls = listOf(
                    "https://huggingface.co/FeanorLabs/Kirinki-Global/resolve/main/portable/kirinki-global-v1.zip",
                ),
            )
            assertTrue(res.downloadedFresh)
            assertEquals(
                listOf(
                    "https://huggingface.co/FeanorLabs/Kirinki-Global/resolve/main/portable/kirinki-global-v1.zip",
                    "https://huggingface.co/FeanorLabs/Kirinki-Global/resolve/main/config.json",
                ),
                seen,
            )
        } finally {
            tmpDir.deleteRecursively()
        }
    }

    private fun createZipBytes(entries: Map<String, ByteArray>): ByteArray {
        val baos = ByteArrayOutputStream()
        ZipOutputStream(baos).use { zos ->
            for ((name, content) in entries) {
                zos.putNextEntry(ZipEntry(name))
                zos.write(content)
                zos.closeEntry()
            }
        }
        return baos.toByteArray()
    }

    private fun sha256Hex(bytes: ByteArray): String {
        val digest = MessageDigest.getInstance("SHA-256").digest(bytes)
        return KirinkiModelDownloader.bytesToHex(digest)
    }
}
