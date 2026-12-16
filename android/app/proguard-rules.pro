
# window.Shazam: methods called from the WebView by name
-keepclassmembers class com.yusef.marvelshazam.Bridge {
    @android.webkit.JavascriptInterface <methods>;
}
-keepattributes JavascriptInterface
# JNI (whisper.cpp): native method names must survive
-keepclasseswithmembernames class * { native <methods>; }
# ONNX Runtime's JNI code looks up its Java classes by name (OrtSession.run -> OnnxValue, OnnxTensor, ...)
-keep class ai.onnxruntime.** { *; }
