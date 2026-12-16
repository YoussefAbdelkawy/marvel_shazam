package com.yusef.marvelshazam.search

import android.util.Half
import org.json.JSONArray
import org.json.JSONObject
import java.nio.ByteBuffer

/** chunks/: 17-byte meta records, labels.json, and each chunk's word pairs as sorted int32 hashes
 *  (tools/export_bigrams.py). The subtitle text itself is not in the APK. */
class ChunkStore(private val meta: ByteBuffer, labelsJson: String, private val bigrams: ByteBuffer, private val offsets: ByteBuffer) {
    private val labels: List<JSONObject> = JSONArray(labelsJson).let { a -> List(a.length()) { a.getJSONObject(it) } }

    fun labelId(cid: Int): Int = meta.getShort(cid * REC).toInt() and 0xffff
    fun voteWeight(cid: Int): Double = meta.getFloat(cid * REC + 2).toDouble()
    fun position(cid: Int): Double = Half.toFloat(meta.getShort(cid * REC + 7)).toDouble()
    fun label(labelId: Int): JSONObject = labels[labelId]
    fun labelName(labelId: Int): String = labels[labelId].getString("label")

    /** Sorted, unique Scoring.pairHash values of the chunk's word pairs. */
    fun bigrams(cid: Int): IntArray {
        val a = offsets.getInt(cid * 4); val b = offsets.getInt(cid * 4 + 4)
        return IntArray(b - a) { bigrams.getInt((a + it) * 4) }
    }

    companion object { const val REC = 17 }
}
