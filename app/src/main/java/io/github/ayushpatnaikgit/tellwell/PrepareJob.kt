package io.github.ayushpatnaikgit.tellwell

import android.app.job.JobInfo
import android.app.job.JobParameters
import android.app.job.JobScheduler
import android.app.job.JobService
import android.content.ComponentName
import android.content.Context

/**
 * Gets TellWell ready in the background, so the first dictation after install or update is as quick as every later
 * one: waits for the models (Google Play may still be delivering them), compiles the speech model for this phone's NPU
 * (about a minute, once), then loads the active language and runs its self-checks. Without it, that work happened when
 * the user first tapped to talk. A JobScheduler job (no foreground service): Android gives it up to about 10 minutes.
 * Works on files and models only; nothing the user says is involved.
 */
class PrepareJob : JobService() {
    @Volatile private var stopped = false

    override fun onStartJob(params: JobParameters): Boolean {
        stopped = false
        val app = applicationContext
        Thread({
            // Models can still be arriving from Google Play: wait up to about 8 minutes for them.
            var waited = 0
            while (!stopped && !Engine.modelsPresent(app) && waited < 480) { Thread.sleep(5000); waited += 5 }
            if (stopped || !Engine.modelsPresent(app)) { jobFinished(params, !stopped); return@Thread }
            android.util.Log.i(TAG, "preparing: models present after ${waited}s")
            Engine.prepareNpu(app) {
                Engine.ensureLoaded(app) { status ->
                    android.util.Log.i(TAG, "ready: $status")
                    jobFinished(params, false)
                }
            }
        }, "tellwell-prepare").start()
        return true
    }

    override fun onStopJob(params: JobParameters): Boolean {
        stopped = true
        return true     // try again later
    }

    companion object {
        private const val TAG = "TellWellPrepare"
        private const val JOB_ID = 4201

        /** Prepares TellWell soon (once at a time). Cheap to call: does nothing if it is already prepared. */
        fun schedule(context: Context) {
            val c = context.applicationContext
            if (Engine.ready && !Npu.pending(c)) return
            val js = c.getSystemService(JobScheduler::class.java) ?: return
            if (js.getPendingJob(JOB_ID) != null) return
            js.schedule(JobInfo.Builder(JOB_ID, ComponentName(c, PrepareJob::class.java))
                .setOverrideDeadline(1000)
                .build())
        }
    }
}
