package com.yusef.marvelshazam.search

import android.util.Half
import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer
import java.util.zip.Inflater

/** chunks/: 17-byte meta records, labels.json, raw-DEFLATE text per subtitle file. */
class ChunkStore(private val meta: ByteBuffer, labelsJson: String, private val text: ByteBuffer, private val textIndex: ByteBuffer) {
    private val labels: List<JSONObject> = JSONArray(labelsJson).let { a -> List(a.length()) { a.getJSONObject(it) } }
    private val docs = object : LinkedHashMap<Int, List<String>>(16, 0.75f, true) {
        override fun removeEldestEntry(e: MutableMap.MutableEntry<Int, List<String>>) = size > 64
    }

    fun labelId(cid: Int): Int = meta.getShort(cid * REC).toInt() and 0xffff
    fun voteWeight(cid: Int): Double = meta.getFloat(cid * REC + 2).toDouble()
    fun position(cid: Int): Double = Half.toFloat(meta.getShort(cid * REC + 7)).toDouble()
    fun label(labelId: Int): JSONObject = labels[labelId]
    fun labelName(labelId: Int): String = labels[labelId].getString("label")

    fun text(cid: Int): String {
        val doc = meta.getShort(cid * REC + 9).toInt() and 0xffff
        val start = meta.getInt(cid * REC + 11)
        val n = meta.getShort(cid * REC + 15).toInt() and 0xffff
        val words = synchronized(docs) { docs.getOrPut(doc) { inflate(doc) } }
        return words.subList(start, start + n).joinToString(" ")
    }

    private fun inflate(doc: Int): List<String> {
        val off = textIndex.getLong(doc * 16)
        val clen = textIndex.getInt(doc * 16 + 8)
        val raw = textIndex.getInt(doc * 16 + 12)
        val packed = ByteArray(clen)
        text.duplicate().apply { position(off.toInt()) }.get(packed)
        val out = ByteArray(raw)
        Inflater(true).run { setInput(packed); val got = inflate(out); end(); check(got == raw) { "text.bin damaged at doc $doc" } }
        return String(out, Charsets.UTF_8).split(' ')
    }

    companion object { const val REC = 17 }
}
