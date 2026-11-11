package com.yusef.marvelshazam.search

import java.util.Locale

/** Port of build_index.norm: the BM25 / overlap tokens. */
object Norm {
    private val NOT_WORD = Regex("[^a-z0-9' ]+")
    fun tokens(s: String): List<String> =
        s.lowercase(Locale.ROOT).replace(NOT_WORD, " ").split(' ').filter { it.isNotEmpty() }
}
