package ai.feanorlabs.kirinki

import java.io.BufferedInputStream
import java.io.File
import java.io.FileInputStream
import java.io.FileOutputStream
import java.io.IOException
import java.io.InputStream
import java.net.HttpURLConnection
import java.net.URL
import java.security.MessageDigest
import java.util.Locale
import java.util.zip.ZipInputStream

/**
 * Progress callback for on-demand Hugging Face model downloads.
 */
fun interface DownloadProgressListener {
    /**
     * Invoked periodically while downloading an archive.
     * [totalBytes] is `-1L` when the server omits `Content-Length`.
     */
    fun onProgress(bytesDownloaded: Long, totalBytes: Long)
}

/**
 * Result of downloading (or resolving from cache) a Kirinki `.kbin` model file.
 */
data class DownloadedModel(
    val model: KirinkiModel,
    val kbinFile: File,
    val sha256: String,
    val downloadedFresh: Boolean,
)

/**
 * Pluggable HTTP transport for [KirinkiModelDownloader] (defaults to [HttpURLConnection],
 * injectable for offline unit tests or OkHttp integration).
 */
fun interface DownloadTransport {
    /**
     * Opens a stream to [url], returning `(inputStream, contentLengthOrMinusOne)`.
     */
    @Throws(IOException::class)
    fun open(url: String): Pair<InputStream, Long>
}

/**
 * Zero-dependency on-demand model downloader with SHA-256 verification, atomic extraction,
 * Zip-Slip protection, and local caching.
 *
 * Downloads only the requested model family (`Kirinki-110M` or `Kirinki-Global`) from Hugging Face,
 * verifies the archive checksum before unpacking, and returns the ready-to-`mmap` `.kbin` file.
 */
class KirinkiModelDownloader @JvmOverloads constructor(
    private val transport: DownloadTransport = DefaultHttpTransport(),
) {
    /**
     * Downloads (or reuses cached) `.kbin` weights for [model] under `[cacheRoot]/[model.key]/`.
     *
     * @param model Target Kirinki model family (`EN_110M` or `GLOBAL`).
     * @param cacheRoot Writable directory (e.g. `File(context.filesDir, "kirinki")` on Android).
     * @param expectedSha256 Optional SHA-256 hex override; defaults to [KirinkiModel.portableArchiveSha256].
     * @param verifySha256 When `true` and an expected SHA-256 is non-empty, rejects checksum mismatches.
     * @param force Re-download and re-extract even when a verified local cache exists.
     * @param candidateUrls Optional URL list override (defaults to Hugging Face resolve URLs).
     * @param progressListener Optional progress callback invoked on the calling thread.
     */
    @JvmOverloads
    fun ensureDownloaded(
        model: KirinkiModel,
        cacheRoot: File,
        expectedSha256: String = model.portableArchiveSha256,
        verifySha256: Boolean = true,
        force: Boolean = false,
        candidateUrls: List<String> = model.downloadUrls(),
        progressListener: DownloadProgressListener? = null,
    ): DownloadedModel {
        val normalizedExpected = expectedSha256.trim().lowercase(Locale.ROOT)
        if (verifySha256 && normalizedExpected.isNotEmpty() && !isValidSha256Hex(normalizedExpected)) {
            throw KirinkiDownloadException("Invalid expected SHA-256 hex digest: '$expectedSha256'")
        }

        val modelDir = File(cacheRoot, model.key)
        val bundleDir = File(modelDir, "bundle")
        val markerFile = File(modelDir, VERIFIED_MARKER_NAME)

        if (!force && markerFile.isFile) {
            val cachedDigest = markerFile.readText(Charsets.UTF_8).trim().lowercase(Locale.ROOT)
            val existingKbin = findKbinFile(bundleDir, model.kbinFileName)
            val digestMatches = normalizedExpected.isEmpty() || cachedDigest == normalizedExpected
            if (existingKbin != null && existingKbin.isFile && digestMatches) {
                return DownloadedModel(
                    model = model,
                    kbinFile = existingKbin,
                    sha256 = cachedDigest,
                    downloadedFresh = false,
                )
            }
        }

        if (!modelDir.exists() && !modelDir.mkdirs()) {
            throw KirinkiDownloadException("Failed to create model cache directory: ${modelDir.absolutePath}")
        }

        val tempArchive = File(modelDir, "${model.key}.download.tmp")
        var actualDigest: String? = null
        var succeededUrl: String? = null
        var lastError: Throwable? = null

        for (url in candidateUrls) {
            try {
                actualDigest = downloadToFileWithSha256(url, tempArchive, progressListener)
                succeededUrl = url
                break
            } catch (e: IOException) {
                lastError = e
                tempArchive.delete()
            }
        }

        val digest = actualDigest
            ?: throw KirinkiDownloadException(
                "Failed to download ${model.portableArchivePath} from $candidateUrls",
                lastError,
            )

        // Best-effort fetch of Hugging Face root config.json so HF Hub counts portable downloads.
        succeededUrl?.let(::deriveHuggingFaceConfigUrl)?.let { configUrl ->
            try {
                val (cfgStream, _) = transport.open(configUrl)
                cfgStream.use { input ->
                    val sink = ByteArray(4096)
                    while (input.read(sink) >= 0) {
                        // Drain small config.json response cleanly
                    }
                }
            } catch (_: Exception) {
                // Non-fatal: archive already downloaded cleanly
            }
        }

        if (verifySha256 && normalizedExpected.isNotEmpty() && digest != normalizedExpected) {
            tempArchive.delete()
            throw KirinkiDownloadException(
                "SHA-256 mismatch for ${model.portableArchivePath}: expected $normalizedExpected, got $digest",
            )
        }

        val stagingDir = File(modelDir, "staging_${System.nanoTime()}")
        try {
            if (!stagingDir.mkdirs()) {
                throw KirinkiDownloadException("Failed to create staging directory: ${stagingDir.absolutePath}")
            }

            if (isZipFile(tempArchive)) {
                extractZipSafely(tempArchive, stagingDir)
            } else {
                // Direct raw .kbin download support
                val directTarget = File(stagingDir, model.kbinFileName)
                if (!tempArchive.renameTo(directTarget)) {
                    tempArchive.copyTo(directTarget, overwrite = true)
                    tempArchive.delete()
                }
            }
            tempArchive.delete()

            val stagedKbin = findKbinFile(stagingDir, model.kbinFileName)
                ?: throw KirinkiDownloadException(
                    "Archive for ${model.displayName} did not contain '${model.kbinFileName}' or any '.kbin' file",
                )

            if (bundleDir.exists()) {
                bundleDir.deleteRecursively()
            }
            if (!stagingDir.renameTo(bundleDir)) {
                stagingDir.copyRecursively(bundleDir, overwrite = true)
                stagingDir.deleteRecursively()
            }

            val finalKbin = findKbinFile(bundleDir, model.kbinFileName)
                ?: throw KirinkiDownloadException(
                    "Failed to locate '${stagedKbin.name}' after moving into ${bundleDir.absolutePath}",
                )

            markerFile.writeText("$digest\n", Charsets.UTF_8)
            return DownloadedModel(
                model = model,
                kbinFile = finalKbin,
                sha256 = digest,
                downloadedFresh = true,
            )
        } catch (e: Exception) {
            tempArchive.delete()
            stagingDir.deleteRecursively()
            if (e is KirinkiDownloadException) throw e
            throw KirinkiDownloadException("Failed to unpack ${model.displayName}: ${e.message}", e)
        }
    }

    private fun downloadToFileWithSha256(
        url: String,
        target: File,
        progressListener: DownloadProgressListener?,
    ): String {
        val (rawStream, totalBytes) = transport.open(url)
        val md = MessageDigest.getInstance("SHA-256")
        var downloaded = 0L
        rawStream.use { input ->
            FileOutputStream(target).use { output ->
                val buf = ByteArray(1 shl 16) // 64 KiB streaming buffer
                while (true) {
                    val read = input.read(buf)
                    if (read < 0) break
                    if (read > 0) {
                        md.update(buf, 0, read)
                        output.write(buf, 0, read)
                        downloaded += read.toLong()
                        progressListener?.onProgress(downloaded, totalBytes)
                    }
                }
                output.fd.sync()
            }
        }
        return bytesToHex(md.digest())
    }

    companion object {
        private const val VERIFIED_MARKER_NAME = ".verified_sha256"
        private const val CONNECT_TIMEOUT_MS = 15_000
        private const val READ_TIMEOUT_MS = 60_000

        /**
         * Computes the lowercase hex SHA-256 digest of [file] using streaming 64 KiB reads.
         */
        @JvmStatic
        fun sha256File(file: File): String {
            val md = MessageDigest.getInstance("SHA-256")
            FileInputStream(file).use { fis ->
                val buf = ByteArray(1 shl 16)
                while (true) {
                    val read = fis.read(buf)
                    if (read < 0) break
                    if (read > 0) md.update(buf, 0, read)
                }
            }
            return bytesToHex(md.digest())
        }

        internal fun isValidSha256Hex(hex: String): Boolean {
            if (hex.length != 64) return false
            return hex.all { it in '0'..'9' || it in 'a'..'f' || it in 'A'..'F' }
        }

        internal fun bytesToHex(bytes: ByteArray): String {
            val chars = CharArray(bytes.size * 2)
            val hexChars = "0123456789abcdef"
            for (i in bytes.indices) {
                val v = bytes[i].toInt() and 0xFF
                chars[i * 2] = hexChars[v ushr 4]
                chars[i * 2 + 1] = hexChars[v and 0x0F]
            }
            return String(chars)
        }

        internal fun isZipFile(file: File): Boolean {
            if (file.length() < 4) return false
            val magic = ByteArray(4)
            FileInputStream(file).use { fis ->
                if (fis.read(magic) != 4) return false
            }
            return magic[0] == 0x50.toByte() && magic[1] == 0x4B.toByte() &&
                (magic[2] == 0x03.toByte() || magic[2] == 0x05.toByte() || magic[2] == 0x07.toByte())
        }

        /**
         * Safely unpacks a ZIP archive while rejecting Zip-Slip path traversal entries.
         */
        internal fun extractZipSafely(zipFile: File, destDir: File) {
            val canonicalDest = destDir.canonicalFile
            val canonicalPrefix = canonicalDest.path + File.separator
            ZipInputStream(BufferedInputStream(FileInputStream(zipFile))).use { zis ->
                val buf = ByteArray(1 shl 16)
                while (true) {
                    val entry = zis.nextEntry ?: break
                    val outFile = File(canonicalDest, entry.name).canonicalFile
                    if (outFile.path != canonicalDest.path && !outFile.path.startsWith(canonicalPrefix)) {
                        throw KirinkiDownloadException("Blocked Zip-Slip entry outside destination: '${entry.name}'")
                    }
                    if (entry.isDirectory) {
                        if (!outFile.exists() && !outFile.mkdirs()) {
                            throw KirinkiDownloadException("Failed to create directory: ${outFile.path}")
                        }
                    } else {
                        val parent = outFile.parentFile
                        if (parent != null && !parent.exists() && !parent.mkdirs()) {
                            throw KirinkiDownloadException("Failed to create parent directory: ${parent.path}")
                        }
                        FileOutputStream(outFile).use { fos ->
                            while (true) {
                                val n = zis.read(buf)
                                if (n < 0) break
                                if (n > 0) fos.write(buf, 0, n)
                            }
                        }
                    }
                    zis.closeEntry()
                }
            }
        }

        internal fun deriveHuggingFaceConfigUrl(archiveUrl: String): String? {
            if (!archiveUrl.startsWith("https://huggingface.co/")) return null
            val marker = "/resolve/"
            val idx = archiveUrl.indexOf(marker)
            if (idx < 0) return null
            val revEnd = archiveUrl.indexOf('/', idx + marker.length)
            if (revEnd < 0) return null
            return archiveUrl.substring(0, revEnd + 1) + "config.json"
        }

        internal fun findKbinFile(root: File, preferredName: String): File? {
            if (!root.exists()) return null
            val direct = File(root, preferredName)
            if (direct.isFile) return direct
            val allKbins = root.walkTopDown()
                .maxDepth(3)
                .filter { it.isFile && it.name.endsWith(".kbin", ignoreCase = true) }
                .sortedBy { it.path }
                .toList()
            return allKbins.firstOrNull { it.name == preferredName } ?: allKbins.firstOrNull()
        }
    }

    private class DefaultHttpTransport : DownloadTransport {
        override fun open(url: String): Pair<InputStream, Long> {
            var currentUrl = url
            var redirects = 0
            while (redirects < 10) {
                val conn = (URL(currentUrl).openConnection() as HttpURLConnection).apply {
                    instanceFollowRedirects = false
                    connectTimeout = CONNECT_TIMEOUT_MS
                    readTimeout = READ_TIMEOUT_MS
                    requestMethod = "GET"
                    setRequestProperty("User-Agent", "kirinki-android/0.3.0")
                }
                val code = conn.responseCode
                if (code in 300..399) {
                    val loc = conn.getHeaderField("Location")
                    conn.disconnect()
                    if (loc.isNullOrBlank()) {
                        throw IOException("HTTP $code redirect without Location header from $currentUrl")
                    }
                    currentUrl = URL(URL(currentUrl), loc).toString()
                    redirects += 1
                    continue
                }
                if (code !in 200..299) {
                    conn.disconnect()
                    throw IOException("HTTP $code downloading $currentUrl")
                }
                val length = conn.contentLengthLong
                return conn.inputStream to length
            }
            throw IOException("Too many HTTP redirects downloading $url")
        }
    }
}
