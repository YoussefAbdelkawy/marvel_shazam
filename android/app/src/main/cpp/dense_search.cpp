#include <jni.h>
#include <cstdint>
#include <thread>
#include <vector>
#include <algorithm>

// score[i] = sum_d int8(vectors[i][d]) * qs[d] in float32, rows split over threads.
// NEON auto-vectorises this loop on arm64 at -O3; x86_64 (emulator) gets SSE.
static void score_rows(const int8_t *v, int dim, const float *qs, float *out, int from, int to) {
    for (int i = from; i < to; ++i) {
        const int8_t *row = v + (size_t) i * dim;
        float s = 0.f;
        for (int d = 0; d < dim; ++d) s += (float) row[d] * qs[d];
        out[i] = s;
    }
}

extern "C" JNIEXPORT jboolean JNICALL
Java_com_yusef_marvelshazam_search_DenseIndex_nativeScores(JNIEnv *env, jclass, jobject vectors, jint n, jint dim,
                                                            jfloatArray qsArr, jfloatArray outArr) {
    auto *v = (const int8_t *) env->GetDirectBufferAddress(vectors);
    jlong cap = env->GetDirectBufferCapacity(vectors);
    if (!v || n <= 0 || dim <= 0 || cap < (jlong) n * dim || env->GetArrayLength(qsArr) < dim ||
        env->GetArrayLength(outArr) < n)
        return JNI_FALSE;                                  // bounds: never read past the mapped file
    std::vector<float> qs(dim);
    env->GetFloatArrayRegion(qsArr, 0, dim, qs.data());
    std::vector<float> out(n);
    int threads = std::max(1, std::min(4, (int) std::thread::hardware_concurrency()));
    std::vector<std::thread> pool;
    int step = (n + threads - 1) / threads;
    for (int t = 0; t < threads; ++t) {
        int a = t * step, b = std::min(n, a + step);
        if (a < b) pool.emplace_back(score_rows, v, dim, qs.data(), out.data(), a, b);
    }
    for (auto &th: pool) th.join();
    env->SetFloatArrayRegion(outArr, 0, n, out.data());
    return JNI_TRUE;
}
