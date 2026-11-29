package io.github.ayushpatnaikgit.tellwell

import android.content.Context
import java.io.File

/** A dictation language. [label] is what the keyboard's switch shows. */
enum class Lang(val code: String, val label: String, val englishName: String) {
    EN("en", "English", "English"),
    HI("hi", "हिंदी", "Hindi"),
}

/**
 * Dictation languages. English is the default; its models come with the app (Play asset packs, or the GitHub build's
 * download). Hindi is optional: the user adds it in setup and its models arrive then (HindiStore: a Play asset pack,
 * or the GitHub build's checksum-verified download). Removing it deletes its models. When more than one language is
 * ready, the keyboard shows a switch; the choice is remembered, and only that language's models are loaded.
 */
object Languages {
    /**
     * Hindi's files, the same in both builds:
     *  - IndicConformer Hindi large (AI4Bharat, MIT), exported with its feature computation as one audio-in CTC model,
     *    matrix weights in 8 bits per channel (483 -> 187 MB; word errors FLEURS dev 12.59 -> 12.50%, Lahaja
     *    14.34 -> 14.55%);
     *  - the Tiny cleanup: Gemma 3 270M (Gemma Terms of Use), LoRA fine-tune for Hindi dictation, Q8_0 (Q4_0 broke
     *    long dictations), run multi-pass (HindiTwoPass). On the 42 Hindi cases 40; no words put in that weren't said
     *    on FLEURS or Lahaja.
     * How they were made and tested: tellwell-lab/hindi and tellwell-lab/hindi2pass.
     */
    const val TOKENS = "indicconformer-hi-tokens.txt"
    const val SPEECH = "indicconformer-hi-ctc-int8.onnx"
    const val CLEANUP = "gemma-3-270m-it-hindi2-trim-Q8_0.gguf"
    val HINDI_FILES = listOf(TOKENS, SPEECH, CLEANUP)
    val HINDI_PROMPT = PromptHindi.GEMMA3

    private fun prefs(c: Context) = c.getSharedPreferences("languages", Context.MODE_PRIVATE)

    fun hindiModel(c: Context): File = HindiStore.file(c, SPEECH)
    fun hindiTokens(c: Context): File = HindiStore.file(c, TOKENS)
    fun hindiCleanupFile(c: Context): File = HindiStore.file(c, CLEANUP)

    /** [lang]'s models are on the phone (English: see Engine.modelsPresent). */
    fun downloaded(c: Context, lang: Lang): Boolean = lang == Lang.EN || HindiStore.present(c)

    /** Deletes [lang]'s models, including partial downloads. English can't be removed. */
    fun remove(c: Context, lang: Lang) {
        if (lang == Lang.EN) return
        Engine.unload(c, lang)
        setFailed(c, lang, false)
        HindiStore.remove(c)
        if (active(c) == lang) setActive(c, Lang.EN)
    }

    /** The language the keyboard dictates in: the last one chosen, if it is still usable. */
    fun active(c: Context): Lang {
        val l = Lang.entries.firstOrNull { it.code == prefs(c).getString("active", "en") } ?: Lang.EN
        return if (usable(c, l)) l else Lang.EN
    }

    fun setActive(c: Context, lang: Lang) { prefs(c).edit().putString("active", lang.code).apply() }

    /** [lang] didn't load or failed its self-check on this phone (remembered until it is removed or loads). */
    fun failed(c: Context, lang: Lang): Boolean = prefs(c).getBoolean("failed-${lang.code}", false)
    fun setFailed(c: Context, lang: Lang, failed: Boolean) { prefs(c).edit().putBoolean("failed-${lang.code}", failed).apply() }

    /** [lang] can be dictated in: downloaded and not failed. Its models load when chosen. */
    fun usable(c: Context, lang: Lang): Boolean = downloaded(c, lang) && !failed(c, lang)

    /** Languages the keyboard can switch between. */
    fun ready(c: Context): List<Lang> = Lang.entries.filter { usable(c, it) }

    /** Hindi is arriving now (HindiStore sets this). */
    @Volatile var downloading: Lang? = null
    /** The setup screen's progress view: (language, bytes done, total, error, finished). Called from any thread. */
    @Volatile var listener: ((Lang, Long, Long, String?, Boolean) -> Unit)? = null
}
