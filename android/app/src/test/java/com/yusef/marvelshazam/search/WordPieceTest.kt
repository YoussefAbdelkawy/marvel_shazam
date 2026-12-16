package com.yusef.marvelshazam.search

import org.junit.Assert.assertArrayEquals
import org.junit.Assert.assertEquals
import org.junit.Test

class WordPieceTest {
    private val wp = WordPiece(Golden.vocab)

    @Test fun matchesGolden() {
        val g = Golden.array("tokenizer.json")
        val bad = (0 until g.length()).map { g.getJSONObject(it) }.filter { o ->
            val want = o.getJSONArray("ids").let { a -> IntArray(a.length()) { a.getInt(it) } }
            !wp.encode(o.getString("text")).contentEquals(want)
        }.map { it.getString("text").take(60) }
        assertEquals("differ: $bad", 0, bad.size)
    }

    @Test fun emptyStringIsClsSep() = assertArrayEquals(intArrayOf(101, 102), wp.encode(""))

    @Test fun longTextIsTruncatedTo128() = assertEquals(128, wp.encode("word ".repeat(400)).size)
}
