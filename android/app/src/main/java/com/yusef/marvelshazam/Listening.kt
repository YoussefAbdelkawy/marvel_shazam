package com.yusef.marvelshazam

import android.annotation.SuppressLint
import android.media.AudioFormat
import android.media.AudioRecord
import android.media.MediaRecorder
import com.yusef.marvelshazam.search.Identifier
import com.yusef.marvelshazam.search.Policy
import org.json.JSONArray
import org.json.JSONObject
import java.io.Closeable
import java.io.File
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.UUID
import kotlin.concurrent.thread
import kotlin.math.sqrt

/** Pure parts of the listening loop (ports of asr_eval.clean_transcript / is_silent, mobile_sim.should_answer). */
object Listening {
    const val SR = 16000
    private val BRACKETS = Regex("\\[[^\\]]*\\]|\\([^)]*\\)|\\*[^*]*\\*")
    private val SYMBOLS = Regex("[♪♫]")
    private val SPACES = Regex("\\s+")

    fun clean(text: String) = text.replace(BRACKETS, " ").replace(SYMBOLS, " ").replace(SPACES, " ").trim()

    fun isSilent(pcm: FloatArray): Boolean =
        pcm.isEmpty() || sqrt(pcm.fold(0.0) { a, x -> a + x.toDouble() * x } / pcm.size) < 0.002

    fun shouldAnswer(window: Int, status: String, confidence: Double, p: Policy): Boolean {
        val match = status == "match"
        if (window >= p.maxWindows) return true
        if (match && window >= p.decideAt) return true
        return match && p.earlyAccept != null && confidence >= p.earlyAccept
    }
}

/** whisper.cpp; one transcription at a time (the context is not thread-safe). */
class Asr(model: File, private val threads: Int = minOf(4, Runtime.getRuntime().availableProcessors())) : Closeable {
    private var handle = nativeInit(model.path).also { check(it != 0L) { "could not load the speech model" } }

    @Synchronized fun transcribe(pcm: FloatArray): String =
        if (Listening.isSilent(pcm)) "" else Listening.clean(String(nativeTranscribe(handle, pcm, threads), Charsets.UTF_8))

    @Synchronized override fun close() { nativeFree(handle); handle = 0 }

    companion object {
        init { System.loadLibrary("marvelshazam") }
        @JvmStatic external fun nativeInit(path: String): Long
        @JvmStatic external fun nativeTranscribe(handle: Long, pcm: FloatArray, threads: Int): ByteArray
        @JvmStatic external fun nativeFree(handle: Long)
    }
}

/** One tap of the shield: app.Session._run. Audio keeps recording while a window is transcribed. */
class ListenSession(private val asr: Asr, private val id: Identifier, private val fakeMic: File?) {
    val sid: String = UUID.randomUUID().toString().take(8)
    private val p: Policy = id.cfg.policy
    @Volatile private var state = "listening"
    @Volatile private var window = 0
    @Volatile private var transcript = ""
    @Volatile private var level = 0.0
    @Volatile private var result: JSONObject? = null
    @Volatile var cancelled = false
    private val audio = ArrayList<FloatArray>()

    init { thread(name = "listen-$sid") { run() } }

    fun view(): JSONObject = JSONObject().put("id", sid).put("state", state).put("window", window)
        .put("max_windows", p.maxWindows).put("transcript", transcript).put("level", level)
        .put("result", result ?: JSONObject.NULL)

    private fun onBlock(b: FloatArray) {
        synchronized(audio) { audio.add(b) }
        level = sqrt(b.fold(0.0) { a, x -> a + x.toDouble() * x } / b.size)
    }

    private fun heard(): FloatArray = synchronized(audio) {
        val out = FloatArray(audio.sumOf { it.size })
        var o = 0
        for (b in audio) { b.copyInto(out, o); o += b.size }
        out
    }

    private fun run() {
        val stop = { cancelled || state == "done" }
        val reader = thread(name = "audio-$sid") {
            try { if (fakeMic != null) fileSource(fakeMic, stop) else micSource(stop) }
            catch (t: Throwable) { if (result == null) fail(t) }
        }
        try {
            for (w in 1..p.maxWindows) {
                val end = System.nanoTime() + (p.windowS * 1e9).toLong()
                while (System.nanoTime() < end) {
                    if (cancelled) { state = "cancelled"; return }
                    if (state == "done") return                    // the microphone failed
                    Thread.sleep(50)
                }
                window = w
                state = "thinking"
                val pcm = heard()
                val t0 = System.nanoTime()
                transcript = asr.transcribe(pcm)
                val t1 = System.nanoTime()
                val res = id.identify(transcript)
                android.util.Log.i("Listen", "window $w: ${pcm.size / Listening.SR.toDouble()} s audio, " +
                    "asr ${(t1 - t0) / 1_000_000} ms, search ${(System.nanoTime() - t1) / 1_000_000} ms: \"$transcript\" -> ${res.getString("status")}")
                if (Listening.shouldAnswer(w, res.getString("status"), res.optDouble("confidence", 0.0), p)) {
                    result = res; state = "done"; return
                }
                state = "listening"                               // not sure yet: keep listening
            }
        } catch (t: Throwable) {
            fail(t)
        } finally {
            reader.join(2000)
        }
    }

    private fun fail(t: Throwable) {
        result = JSONObject().put("status", "error").put("error", t.message ?: t.toString())
            .put("transcript", transcript).put("candidates", JSONArray())
        state = "done"
    }

    @SuppressLint("MissingPermission")                    // Bridge.listen checks RECORD_AUDIO first
    private fun micSource(stop: () -> Boolean) {
        val fmt = AudioFormat.ENCODING_PCM_FLOAT
        val size = maxOf(AudioRecord.getMinBufferSize(Listening.SR, AudioFormat.CHANNEL_IN_MONO, fmt), Listening.SR / 5 * 4)
        var rec: AudioRecord? = null
        for (src in listOf(MediaRecorder.AudioSource.VOICE_RECOGNITION, MediaRecorder.AudioSource.MIC)) {
            val r = AudioRecord(src, Listening.SR, AudioFormat.CHANNEL_IN_MONO, fmt, size)
            if (r.state == AudioRecord.STATE_INITIALIZED) { rec = r; break } else r.release()
        }
        rec ?: error("the microphone could not be opened")
        try {
            rec.startRecording()
            while (!stop()) {
                val b = FloatArray(Listening.SR / 10)
                val n = rec.read(b, 0, b.size, AudioRecord.READ_BLOCKING)
                if (n > 0) onBlock(if (n == b.size) b else b.copyOf(n))
            }
        } finally { rec.stop(); rec.release() }
    }

    /** Debug only: a 16 kHz mono 16-bit WAV fed in real time, like app.py --fake-mic. */
    private fun fileSource(wav: File, stop: () -> Boolean) {
        val bytes = wav.readBytes()
        var at = 12
        while (at + 8 <= bytes.size && String(bytes, at, 4, Charsets.US_ASCII) != "data")
            at += 8 + ByteBuffer.wrap(bytes, at + 4, 4).order(ByteOrder.LITTLE_ENDIAN).int
        require(at + 8 <= bytes.size) { "not a WAV file: ${wav.name}" }
        val pcm = ByteBuffer.wrap(bytes, at + 8, bytes.size - at - 8).order(ByteOrder.LITTLE_ENDIAN).asShortBuffer()
        val step = Listening.SR / 10
        while (!stop() && pcm.hasRemaining()) {
            onBlock(FloatArray(minOf(step, pcm.remaining())) { pcm.get() / 32768f })
            Thread.sleep(100)
        }
    }
}
