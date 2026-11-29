package io.github.ayushpatnaikgit.tellwell

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import java.io.File

/**
 * Where Hindi's models are and how this build gets them. GitHub build: downloaded from TellWell's model release over
 * HTTPS (Fetch: resumable, size and SHA-256 checked) into the app's private files, as a foreground task
 * (LanguageDownloadService). The Play build has its own HindiStore that gets them from Google Play.
 */
object HindiStore {
    private const val RELEASE = "https://github.com/ayushpatnaikgit/tellwell-models/releases/download"
    private val MODELS = listOf(
        Fetch.Model(listOf("$RELEASE/hindi-v1/${Languages.TOKENS}"), "hindi/${Languages.TOKENS}", 1_782,
            "8b806c485a120e67744443bc1bfcfff86c6c87a675752ba00a9f0de05faf07d3"),
        Fetch.Model(listOf("$RELEASE/hindi-v3/${Languages.SPEECH}"), "hindi/${Languages.SPEECH}", 187_347_507,
            "8fad1a8b0c4e35433cb99745040275e6e17964cf3c2dd9aa9275163939db96da"),
        Fetch.Model(listOf("$RELEASE/hindi-v2/${Languages.CLEANUP}"), "hindi/${Languages.CLEANUP}", 174_420_288,
            "23a2719016f2ba96a44a5d5824c53ea7f6c2451905dc0f5296328036d154e688"),
    )
    val TOTAL_BYTES = MODELS.sumOf { it.size }

    private fun dir(c: Context) = Engine.modelsDir(c.applicationContext)
    fun file(c: Context, name: String) = File(dir(c), "hindi/$name")
    fun present(c: Context) = Fetch.missing(dir(c), MODELS).isEmpty()
    fun missingBytes(c: Context): Long = Fetch.missing(dir(c), MODELS).sumOf { it.size }
    fun remove(c: Context) { File(dir(c), "hindi").deleteRecursively() }

    /** The download can be paused and resumed where it stopped. */
    const val CAN_PAUSE = true

    /** Starts the download as a foreground task with a progress notification. */
    fun start(activity: Activity) {
        // The progress notification needs this on Android 13+; the download works without it.
        if (activity.checkSelfPermission(Manifest.permission.POST_NOTIFICATIONS) != PackageManager.PERMISSION_GRANTED) {
            activity.requestPermissions(arrayOf(Manifest.permission.POST_NOTIFICATIONS), 3)
        }
        activity.startForegroundService(Intent(activity, LanguageDownloadService::class.java)
            .putExtra(LanguageDownloadService.EXTRA_LANG, Lang.HI.code))
    }

    fun pause(activity: Activity) {
        activity.startService(Intent(activity, LanguageDownloadService::class.java).setAction(LanguageDownloadService.ACTION_PAUSE))
    }

    @Volatile private var cancelled = false
    fun cancel() { cancelled = true }

    /** Downloads what is missing. [done] gets null on success or a short, content-free error. */
    fun download(c: Context, progress: (Long, Long) -> Unit, done: (String?) -> Unit) {
        if (Languages.downloading != null) return
        Languages.downloading = Lang.HI
        cancelled = false
        val d = dir(c)
        // Only what is missing, so progress counts what this download fetches.
        val list = Fetch.missing(d, MODELS)
        val total = list.sumOf { it.size }.coerceAtLeast(1)
        Thread({
            val error = try {
                var base = 0L
                for (m in list) {
                    Fetch.fetch(m, File(d, m.path), { cancelled }) { n -> progress(base + n, total) }
                    base += m.size
                    progress(base, total)
                }
                null
            } catch (e: Fetch.Cancelled) {
                "Paused"
            } catch (e: Exception) {
                "Download failed (${e.javaClass.simpleName}). Check your connection and try again."
            } finally {
                Languages.downloading = null
            }
            done(error)
        }, "tellwell-language-download").start()
    }
}
