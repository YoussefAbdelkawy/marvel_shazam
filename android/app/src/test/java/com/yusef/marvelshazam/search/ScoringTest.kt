package com.yusef.marvelshazam.search

import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class ScoringTest {
    private val cfg = SearchConfig(Golden.text("search_config.json"))
    private val cases = Golden.array("scoring.json").let { a -> List(a.length()) { a.getJSONObject(it) } }

    private fun ids(a: JSONArray, n: Int = a.length()) = IntArray(minOf(n, a.length())) { a.getJSONArray(it).getInt(0) }

    private fun decide(o: JSONObject): Scoring.Decision {
        val (fid, fscore) = Scoring.rrf(ids(o.getJSONArray("dense_top100"), cfg.denseDepth),
            ids(o.getJSONArray("bm25_top50")), cfg.rrfK, cfg.k)
        val dense = o.getJSONArray("dense_top100").let { a -> (0 until a.length()).associate { a.getJSONArray(it).getInt(0) to a.getJSONArray(it).getDouble(1) } }
        val fusedSims = o.getJSONArray("fused20").let { a -> (0 until a.length()).associate { a.getJSONArray(it).getInt(0) to a.getJSONArray(it).getDouble(2) } }
        val chunks = o.getJSONObject("chunks")
        val sims = DoubleArray(fid.size) { fusedSims[fid[it]] ?: dense.getValue(fid[it]) }
        return Scoring.decide(o.getString("query"), fid, fscore, sims,
            labelOf = { chunks.getJSONObject(it.toString()).getInt("label") },
            weightOf = { chunks.getJSONObject(it.toString()).getDouble("w") },
            chunkBigrams = { Scoring.bigramHashes(Norm.tokens(chunks.getJSONObject(it.toString()).getString("text"))) },
            denseMean = o.getDouble("dense_mean"), denseStd = o.getDouble("dense_std"),
            bm25Top = o.getDouble("bm25_top"), cfg = cfg)
    }

    @Test fun fusedTop20Matches() = cases.forEach { o ->
        val got = Scoring.rrf(ids(o.getJSONArray("dense_top100"), cfg.denseDepth), ids(o.getJSONArray("bm25_top50")), cfg.rrfK, cfg.k).first
        assertEquals(o.getString("query"), ids(o.getJSONArray("fused20")).toList(), got.toList())
    }

    @Test fun featuresAndConfidenceMatch() = cases.forEach { o ->
        val d = decide(o)
        val want = o.getJSONObject("features")
        for (k in want.keys()) assertTrue("$k ${o.getString("query")}", abs(want.getDouble(k) - d.features.getValue(k)) <= 1e-3)
        assertEquals(o.getDouble("p"), d.confidence, 1e-3)
        val labels = o.getJSONObject("labels")
        val answer = d.answer?.let { labels.getString(it.toString()) } ?: "no match"
        assertEquals(o.getString("answer"), answer)
        assertEquals(o.getJSONArray("ranking").getJSONArray(0).getString(0), labels.getString(d.ranking[0].first.toString()))
    }

    @Test fun quoteMatches() = cases.forEach { o ->
        assertEquals(o.getString("quote"), Scoring.quoteAround(o.getString("best_text"), o.getString("query")))
    }

    @Test fun emptyCandidatesIsNoMatch() {
        val d = Scoring.decide("", IntArray(0), DoubleArray(0), DoubleArray(0), { 0 }, { 1.0 }, { IntArray(0) }, 0.0, 0.0, 0.0, cfg)
        assertNull(d.answer)
        assertTrue(d.ranking.isEmpty())
    }

    @Test fun oneWordQueryHasZeroOverlap() {
        val d = Scoring.decide("avengers", intArrayOf(5, 9), doubleArrayOf(0.03, 0.02), doubleArrayOf(0.6, 0.5),
            { it }, { 1.0 }, { Scoring.bigramHashes(Norm.tokens("avengers assemble now")) }, 0.3, 0.05, 2.0, cfg)
        assertEquals(0.0, d.features.getValue("overlap2"), 0.0)
        assertTrue(d.features.values.all { it.isFinite() })
    }

    @Test fun pairHashMatchesPython() {
        assertEquals(-600951186, Scoring.pairHash("i", "am"))
        assertEquals(335756731, Scoring.pairHash("don't", "feel"))
        assertEquals(listOf(-600951186, -466814705, 287579356, 1844109699),
            Scoring.bigramHashes(Norm.tokens("I am Iron Man. I am iron man!")).toList())
    }
}
