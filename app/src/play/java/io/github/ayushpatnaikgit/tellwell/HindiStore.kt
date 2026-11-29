package io.github.ayushpatnaikgit.tellwell

import android.app.Activity
import android.content.Context
import com.google.android.play.core.assetpacks.AssetPackManager
import com.google.android.play.core.assetpacks.AssetPackManagerFactory
import com.google.android.play.core.assetpacks.AssetPackStateUpdateListener
import com.google.android.play.core.assetpacks.model.AssetPackStatus
import java.io.File
import java.lang.ref.WeakReference

/**
 * Where Hindi's models are and how this build gets them. Play build: Google Play delivers them as the on-demand asset
 * pack models_hindi when the user adds Hindi, so TellWell needs no internet permission. Play unpacks the pack into a
 * folder TellWell can read but must not change, and removes it through the pack manager. Its state is kept apart from
 * ModelStore's, so adding Hindi while English's packs still arrive doesn't mix up either.
 */
object HindiStore {
    private const val PACK = "models_hindi"
    /** The three files' sizes (see scripts/fetch-play-models.sh); Play's own figure replaces it once known. */
    const val TOTAL_BYTES = 1_782L + 187_347_507L + 174_420_288L

    private fun manager(c: Context): AssetPackManager = AssetPackManagerFactory.getInstance(c.applicationContext)
    private fun location(c: Context): File? = manager(c).getPackLocation(PACK)?.assetsPath()?.let { File(it) }
    /** A file in the pack; a path that doesn't exist if the pack isn't on the phone yet. */
    fun file(c: Context, name: String) = File(location(c) ?: File(c.filesDir, "pack-not-installed/$PACK"), name)
    fun present(c: Context) = location(c) != null && Languages.HINDI_FILES.all { file(c, it).isFile }
    fun missingBytes(c: Context): Long = if (present(c)) 0 else TOTAL_BYTES
    fun remove(c: Context) { manager(c).removePack(PACK) }

    /** Play's download can't be paused from the app (Play itself resumes it after a lost connection). */
    const val CAN_PAUSE = false
    fun pause(@Suppress("UNUSED_PARAMETER") activity: Activity) {}

    private var app: Context? = null
    private var activity: WeakReference<Activity>? = null
    private var registered = false
    /** Play's mobile-data question is shown once per request, not on every progress update. */
    private var confirmShown = false

    private val update = AssetPackStateUpdateListener { s ->
        if (s.name() != PACK) return@AssetPackStateUpdateListener
        // Pack name, status and error code only (no user content), to diagnose delivery.
        android.util.Log.i("TellWellPacks", "${s.name()} status=${s.status()} error=${s.errorCode()} ${s.bytesDownloaded()}/${s.totalBytesToDownload()}")
        if (Languages.downloading != Lang.HI) return@AssetPackStateUpdateListener
        when (s.status()) {
            // Large packs can wait for Wi-Fi or for the user's OK to use mobile data; Play shows that question.
            AssetPackStatus.WAITING_FOR_WIFI, AssetPackStatus.REQUIRES_USER_CONFIRMATION ->
                if (!confirmShown) activity?.get()?.let { a ->
                    if (!a.isFinishing) { confirmShown = true; manager(a).showConfirmationDialog(a) }
                }
            AssetPackStatus.FAILED -> finish("Google Play couldn't deliver Hindi (error ${s.errorCode()}). Try again.")
            AssetPackStatus.CANCELED -> finish("The download was cancelled. Try again.")
            AssetPackStatus.COMPLETED -> loaded()
            else -> Languages.listener?.invoke(Lang.HI, s.bytesDownloaded(),
                s.totalBytesToDownload().takeIf { it > 0 } ?: TOTAL_BYTES, null, false)
        }
    }

    /** Hindi is here: load it to check it (Engine skips that while English is in use), then report. */
    private fun loaded() {
        val c = app ?: return finish(null)
        Engine.loadLanguage(c, Lang.HI) { ok -> finish(if (ok) null else "Hindi couldn't load on this phone.") }
    }

    private fun finish(error: String?) {
        if (Languages.downloading != Lang.HI) return
        Languages.downloading = null
        Languages.listener?.invoke(Lang.HI, 0, 0, error, true)
    }

    /** Asks Google Play for Hindi's pack. */
    fun start(activity: Activity) {
        if (Languages.downloading != null) return
        app = activity.applicationContext
        this.activity = WeakReference(activity)
        val m = manager(activity)
        if (!registered) { m.registerListener(update); registered = true }
        confirmShown = false
        Languages.downloading = Lang.HI
        if (present(activity)) { loaded(); return }
        // An already delivered pack may send no further update: use the state the fetch returns.
        m.fetch(listOf(PACK)).addOnSuccessListener { st -> st.packStates()[PACK]?.let { update.onStateUpdate(it) } }
            .addOnFailureListener { e ->
                val code = (e as? com.google.android.play.core.assetpacks.AssetPackException)?.errorCode
                android.util.Log.w("TellWellPacks", "fetch $PACK failed: ${e.javaClass.simpleName} code=$code")
                finish("Couldn't reach Google Play (error ${code ?: e.javaClass.simpleName}). Try again.")
            }
    }
}
