package com.yusef.marvelshazam.search

import kotlin.math.exp
import kotlin.math.ln
import kotlin.math.max

/** Ports of mobile_sim / build_index ranking rules. Pure: no Android imports, all vote math in Double. */
object Scoring {

    /** Reciprocal Rank Fusion of two best-first id lists; ties go to the lower chunk id. */
    fun rrf(dense: IntArray, bm25: IntArray, rrfK: Int, k: Int): Pair<IntArray, DoubleArray> {
        val fused = HashMap<Int, Double>()
        for (ranked in arrayOf(dense, bm25))
            ranked.forEachIndexed { r, id -> fused[id] = (fused[id] ?: 0.0) + 1.0 / (rrfK + r + 1) }
        val order = fused.keys.sortedWith(compareBy<Int>({ -fused.getValue(it) }, { it })).take(k)
        return order.toIntArray() to DoubleArray(order.size) { fused.getValue(order[it]) }
    }

    class Decision(
        val answer: Int?,                            // label id, null = no match
        val ranking: List<Pair<Int, Double>>,        // (label id, vote), best first
        val best: Map<Int, Pair<Double, Int>>,       // label id -> (best fused score, chunk id)
        val features: Map<String, Double>,
        val confidence: Double,
    )

    /** build_index.Searcher.decide for one query's 20 fused candidates. */
    fun decide(
        query: String, ids: IntArray, scores: DoubleArray, sims: DoubleArray,
        labelOf: (Int) -> Int, weightOf: (Int) -> Double, chunkBigrams: (Int) -> IntArray,
        denseMean: Double, denseStd: Double, bm25Top: Double, cfg: SearchConfig,
    ): Decision {
        if (ids.isEmpty()) return Decision(null, emptyList(), emptyMap(), emptyMap(), Double.NEGATIVE_INFINITY)
        val top = scores.max()
        val votes = LinkedHashMap<Int, Double>()           // insertion order = Python dict order (stable ties)
        val best = HashMap<Int, Pair<Double, Int>>()
        val bestSim = HashMap<Int, Double>()
        for (i in ids.indices) {
            val c = ids[i]
            val v = (if (cfg.expScoring) exp((scores[i] - top) / cfg.temperature) else scores[i]) * weightOf(c)
            val lab = labelOf(c)
            votes[lab] = (votes[lab] ?: 0.0) + v
            if (lab !in best || scores[i] > best.getValue(lab).first) best[lab] = scores[i] to c
            bestSim[lab] = max(bestSim[lab] ?: Double.NEGATIVE_INFINITY, sims[i])
        }
        val ranking = votes.entries.map { it.key to it.value }.sortedByDescending { it.second }
        val total = votes.values.sum()
        val first = ranking[0].first
        val qw = Norm.tokens(query)
        val qb = bigramHashes(qw)
        val bucket = cfg.bucket(qw.size)
        val f = linkedMapOf(
            "share" to (if (total > 0) ranking[0].second / total else 0.0),
            "margin" to (if (total > 0) (ranking[0].second - (ranking.getOrNull(1)?.second ?: 0.0)) / total else 0.0),
            "n_titles" to ranking.size.toDouble() / max(ids.size, 1),
            "top_score" to best.getValue(first).first,
            "top_sim" to bestSim.getValue(first),
            "sim_gap" to bestSim.getValue(first) - denseMean,
            "sim_z" to (bestSim.getValue(first) - denseMean) / (denseStd + 1e-6),
            "overlap2" to chunkBigrams(best.getValue(first).second).let { cb -> qb.count { java.util.Arrays.binarySearch(cb, it) >= 0 } }.toDouble() / max(qb.size, 1),
            "log_words" to ln(max(qw.size, 1).toDouble()),
            "len_short" to (if (bucket == "short") 1.0 else 0.0),
            "len_mid" to (if (bucket == "mid") 1.0 else 0.0),
            "bm25_per_word" to bm25Top / max(qw.size, 1),
        )
        val c = cfg.calibrator?.let { calibrate(f, it) } ?: error("search_config.json has no calibrator")
        val thr = cfg.thresholdByLength?.get(bucket) ?: cfg.threshold
        return Decision(if (thr != null && c < thr) null else first, ranking, best, f, c)
    }

    fun calibrate(f: Map<String, Double>, cal: Calibrator): Double {
        var z = cal.intercept
        cal.features.forEachIndexed { i, name -> z += (f.getValue(name) - cal.mean[i]) / cal.scale[i] * cal.coef[i] }
        return 1.0 / (1.0 + exp(-z))
    }

    private fun bigrams(w: List<String>): Set<Pair<String, String>> = w.zipWithNext().toSet()

    /** 32-bit FNV-1a of "a b" (UTF-8), as tools/export_bigrams.pair_hash. */
    fun pairHash(a: String, b: String): Int {
        var h = 0x811C9DC5.toInt()
        for (c in "$a $b".toByteArray(Charsets.UTF_8)) { h = h xor (c.toInt() and 0xff); h *= 16777619 }
        return h
    }

    /** Sorted unique hashes of the word pairs in [w]. */
    fun bigramHashes(w: List<String>): IntArray = w.zipWithNext { a, b -> pairHash(a, b) }.distinct().sorted().toIntArray()

    /** app.quote_around: the part of the chunk where the heard words are. */
    fun quoteAround(chunk: String, heard: String, words: Int = 26): String {
        val cw = chunk.split(Regex("\\s+")).filter { it.isNotEmpty() }
        val nc = cw.map { Norm.tokens(it).joinToString(" ") }
        val hb = bigrams(Norm.tokens(heard))
        val hit = (0 until max(cw.size - 1, 0)).firstOrNull { (nc[it] to nc[it + 1]) in hb } ?: 0
        val start = minOf(max(0, hit - 4), max(0, cw.size - words))
        val q = cw.subList(start, minOf(cw.size, start + words)).joinToString(" ")
        return (if (start > 0) "…" else "") + q + (if (start + words < cw.size) "…" else "")
    }
}
