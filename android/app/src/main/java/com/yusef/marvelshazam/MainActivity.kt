package com.yusef.marvelshazam

import android.app.Activity
import android.os.Bundle
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.webkit.WebViewAssetLoader
import com.yusef.marvelshazam.data.Engine
import kotlin.concurrent.thread

/** Shows the shared web UI (app/static, copied to assets/web) in a WebView. Served from the APK, never the network. */
class MainActivity : Activity() {
    private val bridge = Bridge()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val loader = WebViewAssetLoader.Builder()
            .addPathHandler("/assets/", WebViewAssetLoader.AssetsPathHandler(this))
            .build()
        val web = WebView(this)
        web.settings.javaScriptEnabled = true
        web.settings.allowFileAccess = false
        web.settings.allowContentAccess = false
        web.webViewClient = object : WebViewClient() {
            override fun shouldInterceptRequest(view: WebView, request: WebResourceRequest): WebResourceResponse? =
                loader.shouldInterceptRequest(request.url)
        }
        web.addJavascriptInterface(bridge, "Shazam")
        web.setBackgroundColor(0xFF0B1020.toInt())                   // page background: no white flash behind the bars
        setContentView(web)
        web.loadUrl("https://appassets.androidplatform.net/assets/web/index.html" +
            (intent.getStringExtra("text")?.let { "?text=" + android.net.Uri.encode(it) } ?: ""))
        if (bridge.engine == null) thread(name = "engine-load") {
            try { bridge.engine = Engine.load(applicationContext); bridge.stage = "ready" }
            catch (t: Throwable) { bridge.error = t.message ?: t.toString() }
        }
    }
}

object Native {
    init { System.loadLibrary("marvelshazam") }
    external fun version(): String
}
