package com.yusef.marvelshazam.search

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.util.Half
import org.json.JSONObject
import java.io.Closeable
import java.nio.ByteBuffer
import java.nio.LongBuffer
import java.util.PriorityQueue
import kotlin.math.sqrt

/** Best-first ids and scores. */
class Hits(val ids: IntArray, val scores: FloatArray)

/** mobile_sim.top_ids: k best, higher score first, lower id first on ties. */
fun topIds(scores: FloatArray, k: Int, positiveOnly: Boolean = false): Hits {
    val worse = compareBy<Int>({ scores[it] }, { -it })            // heap head = current worst kept
    val heap = PriorityQueue(k + 1, worse)
    for (i in scores.indices) {
        if (positiveOnly && scores[i] <= 0f) continue
        if (heap.size < k) heap.add(i)
        else if (worse.compare(i, heap.peek()!!) > 0) { heap.poll(); heap.add(i) }
    }
    val ids = heap.sortedWith(worse.reversed()).toIntArray()
    return Hits(ids, FloatArray(ids.size) { scores[ids[it]] })
}

/** The ONNX embedder: WordPiece -> CLS vector, L2-normalised (export_android.OnnxEmbedder). */
class Embedder(model: ByteBuffer, private val tok: WordPiece, threads: Int = 4) : Closeable {
    private val env = OrtEnvironment.getEnvironment()
    private val session = env.createSession(model, OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(threads)
    })

    fun embed(text: String): FloatArray {
        val ids = tok.encode(text).map { it.toLong() }.toLongArray()
        val shape = longArrayOf(1, ids.size.toLong())
        val inputs = mapOf(
            "input_ids" to OnnxTensor.createTensor(env, LongBuffer.wrap(ids), shape),
            "attention_mask" to OnnxTensor.createTensor(env, LongBuffer.wrap(LongArray(ids.size) { 1 }), shape),
            "token_type_ids" to OnnxTensor.createTensor(env, LongBuffer.wrap(LongArray(ids.size)), shape),
        )
        try {
            session.run(inputs).use { out ->
                @Suppress("UNCHECKED_CAST")
                val v = (out[0].value as Array<FloatArray>)[0]
                val norm = sqrt(v.fold(0.0) { a, x -> a + x * x }).toFloat().coerceAtLeast(1e-12f)
                return FloatArray(v.size) { v[it] / norm }
            }
        } finally { inputs.values.forEach { it.close() } }
    }

    override fun close() = session.close()
}

/** int8 vectors x per-dimension scales (dense/vectors.i8, dense/scales.f32). */
class DenseIndex(private val vectors: ByteBuffer, private val scales: FloatArray, val n: Int, val dim: Int) {
    init { require(vectors.capacity().toLong() == n.toLong() * dim) { "vectors.i8 has the wrong size" } }

    /** Score of every chunk for a unit query vector. */
    fun scores(q: FloatArray): FloatArray {
        val qs = FloatArray(dim) { q[it] * scales[it] }
        val out = FloatArray(n)
        check(nativeScores(vectors, n, dim, qs, out)) { "dense search refused its inputs" }
        return out
    }

    /** Mean and population std of the given scores, in Double. */
    fun stats(h: Hits): Pair<Double, Double> {
        val m = h.scores.fold(0.0) { a, x -> a + x } / h.scores.size
        val v = h.scores.fold(0.0) { a, x -> a + (x - m) * (x - m) } / h.scores.size
        return m to sqrt(v)
    }

    companion object {
        init { System.loadLibrary("marvelshazam") }
        @JvmStatic external fun nativeScores(vectors: ByteBuffer, n: Int, dim: Int, qs: FloatArray, out: FloatArray): Boolean
    }
}

/** BM25 postings (bm25/): per term, (u32 chunk id, f16 weight) records. */
class Bm25Index(vocabJson: String, offsets: ByteBuffer, private val postings: ByteBuffer, val n: Int) {
    private val vocab = JSONObject(vocabJson).let { o -> HashMap<String, Int>(o.length() * 2).apply { o.keys().forEach { put(it, o.getInt(it)) } } }
    private val off = offsets.asIntBuffer()

    /** Score of every chunk: sum over query words (sorted) of count x weight, float32 like the simulator. */
    fun scores(query: String): FloatArray {
        val acc = FloatArray(n)
        val counts = Norm.tokens(query).groupingBy { it }.eachCount().toSortedMap()
        for ((w, c) in counts) {
            val t = vocab[w] ?: continue
            val a = off.get(t).toLong() and 0xffffffffL
            val b = off.get(t + 1).toLong() and 0xffffffffL
            for (p in a until b) {
                val at = (p * 6).toInt()
                val id = postings.getInt(at)
                acc[id] += c.toFloat() * Half.toFloat(postings.getShort(at + 4))
            }
        }
        return acc
    }
}
