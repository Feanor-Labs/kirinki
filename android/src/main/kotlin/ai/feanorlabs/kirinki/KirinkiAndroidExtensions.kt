package ai.feanorlabs.kirinki

import android.content.Context
import android.content.res.AssetFileDescriptor
import java.io.File

/**
 * Android framework convenience extensions for `Context` cache directories and zero-copy
 * `AssetFileDescriptor` `mmap` loading.
 *
 * Kept separate from core SDK classes so pure-Kotlin unit tests run on standard JVM without Robolectric.
 */
object KirinkiAndroid {
    /**
     * Default persistent model cache directory inside the app's private `filesDir`
     * (survives OS cache eviction, unlike `cacheDir`).
     */
    @JvmStatic
    fun defaultModelDir(context: Context): File = File(context.filesDir, "kirinki_models")

    /**
     * Downloads (or resolves cached) [model] weights into `[Context.getFilesDir]/kirinki_models`.
     */
    @JvmStatic
    @JvmOverloads
    fun ensureModelDownloaded(
        context: Context,
        model: KirinkiModel,
        downloader: KirinkiModelDownloader = KirinkiModelDownloader(),
        expectedSha256: String = model.portableArchiveSha256,
        verifySha256: Boolean = true,
        force: Boolean = false,
        progressListener: DownloadProgressListener? = null,
    ): DownloadedModel {
        return downloader.ensureDownloaded(
            model = model,
            cacheRoot = defaultModelDir(context),
            expectedSha256 = expectedSha256,
            verifySha256 = verifySha256,
            force = force,
            progressListener = progressListener,
        )
    }

    /**
     * Opens [KirinkiGlobalTranscriber] directly from an uncompressed APK/AAB asset via
     * `AssetFileDescriptor` `mmap` (requires `androidResources { noCompress += "kbin" }` in Gradle).
     *
     * Note: Zero-copy `mmap` (`config.useMmap == true`) requires `afd.startOffset % 64 == 0`.
     * Standard APK `zipalign` uses 4-byte alignment for non-`.so` assets; either align APK assets
     * to 64+ bytes (e.g. Play Asset Delivery / `zipalign`) or prefer extracting `.kbin` to
     * `context.filesDir` via [ensureModelDownloaded]. If `startOffset` is not 64-byte aligned,
     * pass `config.copy(useMmap = false)` or extract to disk.
     *
     * The `AssetFileDescriptor` is closed automatically after `mmap` maps the region; the
     * kernel retains the mapping until [KirinkiGlobalTranscriber.close] calls `munmap`.
     */
    @JvmStatic
    @JvmOverloads
    fun openGlobalFromAsset(
        context: Context,
        assetPath: String,
        config: KirinkiRuntimeConfig = KirinkiRuntimeConfig.mainApp(),
        languageIdentifier: KirinkiLanguageIdentifier = Core12LanguageIdentifier(),
    ): KirinkiGlobalTranscriber {
        return context.assets.openFd(assetPath).use { afd: AssetFileDescriptor ->
            KirinkiGlobalTranscriber(
                fd = afd.parcelFileDescriptor.fd,
                offset = afd.startOffset,
                length = afd.declaredLength,
                config = config,
                languageIdentifier = languageIdentifier,
            )
        }
    }

    /**
     * Opens [Kirinki110MTranscriber] directly from an uncompressed APK/AAB asset via
     * `AssetFileDescriptor` `mmap`.
     */
    @JvmStatic
    @JvmOverloads
    fun open110MFromAsset(
        context: Context,
        assetPath: String,
        config: KirinkiRuntimeConfig = KirinkiRuntimeConfig.mainApp(),
    ): Kirinki110MTranscriber {
        return context.assets.openFd(assetPath).use { afd: AssetFileDescriptor ->
            Kirinki110MTranscriber(
                fd = afd.parcelFileDescriptor.fd,
                offset = afd.startOffset,
                length = afd.declaredLength,
                config = config,
            )
        }
    }

    /**
     * Opens [KirinkiEditTagger] directly from an uncompressed APK/AAB asset via
     * `AssetFileDescriptor` `mmap`.
     */
    @JvmStatic
    @JvmOverloads
    fun openEditTaggerFromAsset(
        context: Context,
        assetPath: String,
        config: KirinkiRuntimeConfig = KirinkiRuntimeConfig.mainApp(),
    ): KirinkiEditTagger {
        return context.assets.openFd(assetPath).use { afd: AssetFileDescriptor ->
            KirinkiEditTagger(
                fd = afd.parcelFileDescriptor.fd,
                offset = afd.startOffset,
                length = afd.declaredLength,
                config = config,
            )
        }
    }
}
