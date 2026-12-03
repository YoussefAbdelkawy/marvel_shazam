#include <jni.h>
#include <string>
#include "whisper.h"

// Speech to text with the settings asr_eval.py used to choose the model:
// English, greedy (best_of 1), no context, no timestamps, non-speech tokens suppressed.

extern "C" JNIEXPORT jlong JNICALL
Java_com_yusef_marvelshazam_Asr_nativeInit(JNIEnv *env, jclass, jstring path) {
    const char *p = env->GetStringUTFChars(path, nullptr);
    whisper_context_params cp = whisper_context_default_params();
    cp.use_gpu = false;
    whisper_context *ctx = whisper_init_from_file_with_params(p, cp);
    env->ReleaseStringUTFChars(path, p);
    return (jlong) ctx;                                     // 0 = could not load
}

extern "C" JNIEXPORT jbyteArray JNICALL
Java_com_yusef_marvelshazam_Asr_nativeTranscribe(JNIEnv *env, jclass, jlong handle, jfloatArray pcm, jint threads) {
    auto *ctx = (whisper_context *) handle;
    if (!ctx) return env->NewByteArray(0);
    whisper_full_params p = whisper_full_default_params(WHISPER_SAMPLING_GREEDY);
    p.n_threads = threads;
    p.language = "en";
    p.no_context = true;
    p.no_timestamps = true;
    p.single_segment = false;
    p.suppress_nst = true;
    p.print_progress = false;
    p.print_realtime = false;
    p.print_special = false;
    p.print_timestamps = false;
    p.greedy.best_of = 1;
    jsize n = env->GetArrayLength(pcm);
    jfloat *a = env->GetFloatArrayElements(pcm, nullptr);
    int rc = whisper_full(ctx, p, a, n);
    env->ReleaseFloatArrayElements(pcm, a, JNI_ABORT);
    if (rc != 0) return env->NewByteArray(0);
    std::string out;
    for (int i = 0; i < whisper_full_n_segments(ctx); ++i) {
        if (i) out += ' ';
        out += whisper_full_get_segment_text(ctx, i);
    }
    // raw UTF-8 bytes: NewStringUTF rejects 4-byte characters (emoji) that whisper can emit
    jbyteArray b = env->NewByteArray((jsize) out.size());
    env->SetByteArrayRegion(b, 0, (jsize) out.size(), (const jbyte *) out.data());
    return b;
}

extern "C" JNIEXPORT void JNICALL
Java_com_yusef_marvelshazam_Asr_nativeFree(JNIEnv *, jclass, jlong handle) {
    if (handle) whisper_free((whisper_context *) handle);
}
