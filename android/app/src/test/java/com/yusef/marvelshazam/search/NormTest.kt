package com.yusef.marvelshazam.search

import org.junit.Assert.assertEquals
import org.junit.Test

class NormTest {
    @Test fun matchesGolden() {
        val g = Golden.array("norm.json")
        val bad = (0 until g.length()).map { g.getJSONObject(it) }.filter { o ->
            val want = o.getJSONArray("tokens").let { a -> List(a.length()) { a.getString(it) } }
            Norm.tokens(o.getString("text")) != want
        }.map { it.getString("text") }
        assertEquals("differ: ${bad.take(3)}", 0, bad.size)
        assertEquals(2000, g.length())
    }
}
