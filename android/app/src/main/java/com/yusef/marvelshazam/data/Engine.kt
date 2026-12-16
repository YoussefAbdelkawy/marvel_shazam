package com.yusef.marvelshazam.data

import android.content.Context
import com.yusef.marvelshazam.search.Bm25Index
import com.yusef.marvelshazam.search.ChunkStore
import com.yusef.marvelshazam.search.DenseIndex
import com.yusef.marvelshazam.search.Embedder
import com.yusef.marvelshazam.search.Identifier
import com.yusef.marvelshazam.search.SearchConfig
import com.yusef.marvelshazam.search.WordPiece

/** Builds the search engine from the exported files in the APK. */
object Engine {
    fun load(ctx: Context): Identifier {
        val a = Assets(ctx)
        a.check()?.let { error(it) }
        val cfg = SearchConfig(a.text("search_config.json"))
        val tok = WordPiece(a.text("embed/vocab.txt").lines().dropLastWhile { it.isEmpty() })
        val scales = a.map("dense/scales.f32").asFloatBuffer().let { b -> FloatArray(cfg.dim) { b[it] } }
        return Identifier(
            cfg,
            Embedder(a.map("embed/model.int8.onnx"), tok),
            DenseIndex(a.map("dense/vectors.i8"), scales, cfg.nChunks, cfg.dim),
            Bm25Index(a.text("bm25/vocab.json"), a.map("bm25/offsets.u32"), a.map("bm25/postings.bin"), cfg.nChunks),
            ChunkStore(a.map("chunks/meta.bin"), a.text("chunks/labels.json"), a.map("chunks/bigrams.i32"), a.map("chunks/bigram_offsets.u32")),
        )
    }
}
