package com.yusef.marvelshazam

import android.webkit.JavascriptInterface
import com.yusef.marvelshazam.search.Identifier
import android.content.Context
import com.yusef.marvelshazam.data.Assets
import com.yusef.marvelshazam.data.Engine
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import kotlin.concurrent.thread

/** window.Shazam: the desktop /api endpoints as JSON strings (see Api in app/static/index.html). */
class Bridge(private val hasMic: () -> Boolean, private val askMic: () -> Unit) {
    @Volatile var fakeMic: File? = null                           // debug builds only, see MainActivity
    private val sessions = HashMap<String, ListenSession>()

    private val engine get() = Loaded.engine
    private val ready get() = Loaded.engine != null && Loaded.asr != null

    @JavascriptInterface fun status(): String =
        JSONObject().put("ready", ready).put("stage", Loaded.stage).put("error", Loaded.error ?: JSONObject.NULL).toString()

    @JavascriptInterface fun listen(): String {
        val e = Loaded.engine; val a = Loaded.asr
        if (e == null || a == null) return JSONObject().put("error", "not ready").toString()
        if (fakeMic == null && !hasMic()) {
            askMic()
            return JSONObject().put("error", "Allow the microphone, then tap the shield again.").toString()
        }
        synchronized(sessions) {
            cancelAll()
            val s = ListenSession(a, e, fakeMic)
            sessions[s.sid] = s
            return s.view().toString()
        }
    }

    @JavascriptInterface fun session(id: String): String =
        synchronized(sessions) { sessions[id]?.view()?.toString() } ?: JSONObject().put("state", "cancelled").toString()

    @JavascriptInterface fun cancel(id: String): String {
        synchronized(sessions) { sessions[id]?.cancelled = true }
        return JSONObject().put("ok", true).toString()
    }

    fun cancelAll() = synchronized(sessions) { sessions.values.forEach { it.cancelled = true }; sessions.clear() }

    @JavascriptInterface fun identifyText(text: String): String {
        val e = engine ?: return JSONObject().put("status", "error").put("error", "not ready").put("candidates", JSONArray()).toString()
        return try { e.identify(text).toString() } catch (t: Throwable) {
            JSONObject().put("status", "error").put("error", t.message).put("transcript", text).put("candidates", JSONArray()).toString()
        }
    }
}

/** Loaded once per process: an Activity re-created (rotation, dialogs) must not load a second index and speech model. */
object Loaded {
    @Volatile var stage = "loading the Marvel index"
    @Volatile var error: String? = null
    @Volatile var engine: Identifier? = null
    @Volatile var asr: Asr? = null
    private var started = false

    @Synchronized fun start(ctx: Context) {
        if (started) return
        started = true
        thread(name = "engine-load") {
            try {
                engine = Engine.load(ctx)
                stage = "loading the speech model"
                val model = Assets(ctx).copyOut("asr/" + ctx.assets.list("asr")!!.first { it.endsWith(".bin") })
                asr = Asr(model)
                stage = "ready"
            } catch (t: Throwable) { error = t.message ?: t.toString() }
        }
    }
}
