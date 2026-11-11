package com.yusef.marvelshazam.search

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.yusef.marvelshazam.data.Assets
import com.yusef.marvelshazam.data.Engine
import org.json.JSONArray
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.BeforeClass
import org.junit.Test
import org.junit.runner.RunWith
import kotlin.math.abs

/** The phone engine against golden/queries.json (500 queries from mobile_sim.py). */
@RunWith(AndroidJUnit4::class)
class ParityTest {
    companion object {
        lateinit var id: Identifier
        lateinit var golden: List<JSONObject>

        @BeforeClass @JvmStatic fun load() {
            val ctx = InstrumentationRegistry.getInstrumentation().targetContext
            id = Engine.load(ctx)
            golden = JSONArray(Assets(ctx).text("golden/queries.json")).let { a -> List(a.length()) { a.getJSONObject(it) } }
        }
    }

    /** Same ids; a swap is allowed only where the golden scores are within tol. */
    private fun sameRanking(want: JSONArray, got: IntArray, gotScores: (Int) -> Double, tol: Double): Boolean {
        if (want.length() != got.size) return false
        for (i in got.indices) {
            val w = want.getJSONArray(i)
            if (w.getInt(0) != got[i] && abs(w.getDouble(1) - gotScores(i)) > tol) return false
        }
        return true
    }

    @Test fun embeddingMatches() {
        var worst = 0.0
        for (g in golden) {
            val t = id.trace(g.getString("query")) ?: continue
            val v8 = g.getJSONArray("vec8")
            for (d in 0 until 8) worst = maxOf(worst, abs(v8.getDouble(d) - t.vec[d]))
        }
        Log.i("Parity", "embedding worst |delta| over vec8: $worst")
        assertTrue("worst $worst", worst <= 2e-3)
    }

    @Test fun retrievalMatches() {
        var denseBad = 0; var bm25Bad = 0
        for (g in golden) {
            val t = id.trace(g.getString("query")) ?: continue
            if (!sameRanking(g.getJSONArray("dense_top10"), t.dense.ids.copyOf(minOf(10, t.dense.ids.size)), { t.dense.scores[it].toDouble() }, 1e-5)) denseBad++
            if (!sameRanking(g.getJSONArray("bm25_top10"), t.bm25.ids.copyOf(minOf(10, t.bm25.ids.size)), { t.bm25.scores[it].toDouble() }, 1e-3)) bm25Bad++
        }
        Log.i("Parity", "dense top-10 differ: $denseBad, bm25 top-10 differ: $bm25Bad of ${golden.size}")
        assertTrue("dense $denseBad, bm25 $bm25Bad", denseBad <= golden.size / 100 && bm25Bad == 0)
    }

    @Test fun identifyMatches() {
        var top1 = 0; var top3 = 0; var status = 0; var n = 0
        for (g in golden) {
            val r = id.identify(g.getString("query"))
            n++
            val got = r.getJSONArray("candidates").let { a -> List(a.length()) { a.getJSONObject(it).getString("label") } }
            val want = g.getJSONArray("top3").let { a -> List(a.length()) { a.getString(it) } }
            if (got.firstOrNull() == want.firstOrNull()) top1++ else Log.i("Parity", "top1 differs: ${g.getString("query").take(60)} -> $got vs $want")
            if (got == want) top3++
            if (r.getString("status") == g.getString("status")) status++
        }
        Log.i("Parity", "top-1 $top1/$n, top-3 $top3/$n, status $status/$n")
        assertTrue(top1 >= 0.995 * n && top3 >= 0.98 * n && status >= 0.995 * n)
    }

    @Test fun oovQueryGivesEmptyBm25() = assertEquals(0, id.trace("zzzzqq qqqqzz")!!.bm25.ids.size)

    @Test fun silenceAndShape() {
        assertEquals("silence", id.identify(" ... ").getString("status"))
        val r = id.identify("Dormammu I have come to bargain")
        assertEquals("match", r.getString("status"))
        assertTrue(r.getJSONArray("candidates").getJSONObject(0).getString("title").contains("Doctor Strange"))
    }
}
