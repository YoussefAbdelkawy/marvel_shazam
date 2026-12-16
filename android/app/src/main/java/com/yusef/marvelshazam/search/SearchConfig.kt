package com.yusef.marvelshazam.search

import org.json.JSONObject

/** assets/search_config.json, written by export_android.write_search_config. */
class SearchConfig(j: JSONObject) {
    val nChunks = j.getInt("n_chunks")
    val dim = j.getInt("dim")
    val maxTokens = j.getInt("max_tokens")
    val k = j.getInt("k")
    val denseDepth = j.getInt("dense_depth")
    val bm25Depth = j.getInt("bm25_depth")
    val denseStatsDepth = j.getInt("dense_stats_depth")
    val rrfK = j.getInt("rrf_k")
    val expScoring = j.getString("scoring") == "exp"
    val temperature = j.getDouble("temperature")
    val threshold: Double? = if (j.isNull("threshold")) null else j.getDouble("threshold")
    val thresholdByLength: Map<String, Double>? = j.optJSONObject("threshold_by_length")?.let { o ->
        o.keys().asSequence().associateWith { o.getDouble(it) }
    }
    val shortMax = j.getJSONObject("buckets").getInt("short")
    val midMax = j.getJSONObject("buckets").getInt("mid")
    val calibrator: Calibrator? = j.optJSONObject("calibrator")?.let { Calibrator(it) }
    val policy = Policy(j.getJSONObject("policy"))

    constructor(text: String) : this(JSONObject(text))

    fun bucket(nWords: Int) = if (nWords <= shortMax) "short" else if (nWords <= midMax) "mid" else "long"
}

class Calibrator(j: JSONObject) {
    val features = j.getJSONArray("features").let { a -> List(a.length()) { a.getString(it) } }
    val mean = j.getJSONArray("mean").let { a -> DoubleArray(a.length()) { a.getDouble(it) } }
    val scale = j.getJSONArray("scale").let { a -> DoubleArray(a.length()) { a.getDouble(it) } }
    val coef = j.getJSONArray("coef").let { a -> DoubleArray(a.length()) { a.getDouble(it) } }
    val intercept = j.getDouble("intercept")
}

class Policy(j: JSONObject) {
    val windowS = j.getDouble("window_s")
    val maxWindows = j.getInt("max_windows")
    val decideAt = j.getInt("decide_at")
    val earlyAccept: Double? = if (j.isNull("early_accept")) null else j.getDouble("early_accept")
    val noneBelow = j.getDouble("none_below")
    val minWords = j.optInt("min_words", 0)
}
