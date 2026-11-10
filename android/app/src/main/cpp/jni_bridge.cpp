#include <jni.h>

extern "C" JNIEXPORT jstring JNICALL
Java_com_yusef_marvelshazam_Native_version(JNIEnv *env, jobject) {
#if defined(__aarch64__)
    return env->NewStringUTF("arm64");
#else
    return env->NewStringUTF("x86_64");
#endif
}
