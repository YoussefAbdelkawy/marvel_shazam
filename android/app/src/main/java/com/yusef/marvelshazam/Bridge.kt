package com.yusef.marvelshazam

import android.webkit.JavascriptInterface
import com.yusef.marvelshazam.search.Identifier
import org.json.JSONObject

/** window.Shazam: the desktop /api endpoints as JSON strings (see Api in app/static/index.html). */
class Bridge {
    @Volatile var stage = "loading the Marvel index"
    @Volatile var error: String? = null
    @Volatile var engine: Identifier? = null

    @JavascriptInterface fun status(): String =
        JSONObject().put("ready", engine != null).put("stage", stage).put("error", error ?: JSONObject.NULL).toString()

    // shortcut: no speech recognition until whisper.cpp is added (Android plan Task 12); typing works
    @JavascriptInterface fun listen(): String =
        JSONObject().put("error", "Listening isn't in this build yet. Type a line instead.").toString()

    @JavascriptInterface fun session(id: String): String = JSONObject().put("state", "cancelled").toString()

    @JavascriptInterface fun cancel(id: String): String = JSONObject().put("ok", true).toString()

    @JavascriptInterface fun identifyText(text: String): String {
        val e = engine ?: return JSONObject().put("status", "error").put("error", "not ready").put("candidates", org.json.JSONArray()).toString()
        return try { e.identify(text).toString() } catch (t: Throwable) {
            JSONObject().put("status", "error").put("error", t.message).put("transcript", text).put("candidates", org.json.JSONArray()).toString()
        }
    }
}
