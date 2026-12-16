package com.yusef.marvelshazam.search

import org.json.JSONArray
import org.json.JSONObject
import kotlin.math.roundToLong

/** One transcript -> what the app shows (mobile_sim.MobileSearcher.identify / app.format_result). */
class Identifier(
    val cfg: SearchConfig, private val emb: Embedder, private val dense: DenseIndex,
    private val bm25: Bm25Index, val chunks: ChunkStore,
) {
    class Trace(val vec: FloatArray, val dense: Hits, val bm25: Hits, val fused: IntArray, val fusedScores: DoubleArray,
                val sims: DoubleArray, val decision: Scoring.Decision)

    fun trace(query: String): Trace? {
        if (Norm.tokens(query).isEmpty()) return null                       // nothing heard -> no search
        val q = emb.embed(query)
        val ds = dense.scores(q)
        val d = topIds(ds, maxOf(cfg.denseStatsDepth, cfg.denseDepth))
        val bs = bm25.scores(query)
        val b = topIds(bs, cfg.bm25Depth, positiveOnly = true)
        val (fid, fscore) = Scoring.rrf(d.ids.copyOf(minOf(cfg.denseDepth, d.ids.size)), b.ids, cfg.rrfK, cfg.k)
        val sims = DoubleArray(fid.size) { ds[fid[it]].toDouble() }
        val (mean, std) = dense.stats(d)
        val dec = Scoring.decide(query, fid, fscore, sims, chunks::labelId, chunks::voteWeight, chunks::bigrams,
            mean, std, if (b.ids.isNotEmpty()) b.scores[0].toDouble() else 0.0, cfg)
        return Trace(q, d, b, fid, fscore, sims, dec)
    }

    fun identify(text: String): JSONObject {
        val words = Norm.tokens(text)
        if (words.isEmpty()) return JSONObject().put("status", "silence").put("transcript", text.trim()).put("candidates", JSONArray())
        val dec = trace(text)!!.decision
        val p = dec.confidence.coerceIn(0.0, 1.0).let { if (it.isNaN()) 0.0 else it }
        if (dec.answer == null && p < cfg.policy.noneBelow)
            return JSONObject().put("status", "none").put("transcript", text).put("confidence", p).put("candidates", JSONArray())
        val top = dec.ranking.take(3)
        val first = top[0].second.takeIf { it != 0.0 } ?: 1.0
        val cands = JSONArray()
        for ((lab, vote) in top) {
            val cid = dec.best.getValue(lab).second
            val info = JSONObject(chunks.label(lab).toString())
            info.put("confidence", round4(p * vote / first))
                .put("quote", "")                      // no subtitle text in the APK; the UI shows what it heard
                .put("position", round4(chunks.position(cid)))
            cands.put(info)
        }
        val status = if (dec.answer != null && words.size >= cfg.policy.minWords) "match" else "unsure"
        return JSONObject().put("status", status).put("transcript", text).put("confidence", p).put("candidates", cands)
    }

    private fun round4(x: Double) = (x * 10000).roundToLong() / 10000.0     // shortcut: half-up, Python round is half-even; differs only on exact .00005 ties
}
