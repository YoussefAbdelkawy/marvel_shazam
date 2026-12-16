package com.yusef.marvelshazam

import android.Manifest
import android.app.Activity
import android.content.pm.ApplicationInfo
import android.content.pm.PackageManager
import android.os.Bundle
import android.view.WindowManager
import android.webkit.WebResourceRequest
import android.webkit.WebResourceResponse
import android.webkit.WebView
import android.webkit.WebViewClient
import androidx.webkit.WebViewAssetLoader
import java.io.File

/** Shows the shared web UI (app/static, copied to assets/web) in a WebView. Served from the APK, never the network. */
class MainActivity : Activity() {
    private val bridge = Bridge(
        hasMic = { checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED },
        askMic = { runOnUiThread { requestPermissions(arrayOf(Manifest.permission.RECORD_AUDIO), 1) } },
    )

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
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)
        // debug builds: adb shell am start ... --es fake_mic clip.wav (a file in the app's external files dir)
        if (applicationInfo.flags and ApplicationInfo.FLAG_DEBUGGABLE != 0)
            intent.getStringExtra("fake_mic")?.let { bridge.fakeMic = File(getExternalFilesDir(null), it) }
        web.loadUrl("https://appassets.androidplatform.net/assets/web/index.html" +
            (intent.getStringExtra("text")?.let { "?text=" + android.net.Uri.encode(it) } ?: ""))
        Loaded.start(applicationContext)
    }

    override fun onStop() {
        super.onStop()
        bridge.cancelAll()                                         // never record in the background
    }
}
