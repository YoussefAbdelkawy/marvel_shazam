package com.yusef.marvelshazam.search

import java.text.Normalizer
import java.util.Locale

/** BERT-uncased tokenizer over vocab.txt, equal to HuggingFace BertWordPieceTokenizer(lowercase=True). */
class WordPiece(vocab: List<String>) {
    private val ids = HashMap<String, Int>(vocab.size * 2).apply { vocab.forEachIndexed { i, w -> put(w, i) } }
    private val cls = ids.getValue("[CLS]")
    private val sep = ids.getValue("[SEP]")
    private val unk = ids.getValue("[UNK]")

    fun encode(text: String, maxLen: Int = 128): IntArray {
        val out = ArrayList<Int>()
        out.add(cls)
        for (word in basicTokens(text)) {
            pieces(word, out)
            if (out.size >= maxLen - 1) break
        }
        while (out.size > maxLen - 1) out.removeAt(out.size - 1)
        out.add(sep)
        return out.toIntArray()
    }

    /** Clean, space out CJK, strip accents, lowercase, split on whitespace and punctuation. */
    private fun basicTokens(text: String): List<String> {
        val sb = StringBuilder()
        text.codePoints().forEach { c ->
            when {
                c == 0 || c == 0xFFFD || isControl(c) -> {}
                isWhitespace(c) -> sb.append(' ')
                isCjk(c) -> sb.append(' ').appendCodePoint(c).append(' ')
                else -> sb.appendCodePoint(c)
            }
        }
        val stripped = Normalizer.normalize(sb, Normalizer.Form.NFD)
            .filter { Character.getType(it) != Character.NON_SPACING_MARK.toInt() }
            .lowercase(Locale.ROOT)
        val words = ArrayList<String>()
        val cur = StringBuilder()
        fun flush() { if (cur.isNotEmpty()) { words.add(cur.toString()); cur.setLength(0) } }
        stripped.codePoints().forEach { c ->
            when {
                isWhitespace(c) -> flush()
                isPunct(c) -> { flush(); words.add(String(Character.toChars(c))) }
                else -> cur.appendCodePoint(c)
            }
        }
        flush()
        return words
    }

    private fun pieces(word: String, out: MutableList<Int>) {
        if (word.codePointCount(0, word.length) > 100) { out.add(unk); return }
        val found = ArrayList<Int>()
        var start = 0
        while (start < word.length) {
            var end = word.length
            var id: Int? = null
            while (start < end) {
                val sub = (if (start > 0) "##" else "") + word.substring(start, end)
                id = ids[sub]
                if (id != null) break
                end = word.offsetByCodePoints(end, -1)
            }
            if (id == null) { out.add(unk); return }
            found.add(id)
            start = end
        }
        out.addAll(found)
    }

    private fun isWhitespace(c: Int) = c == ' '.code || c == '\t'.code || c == '\n'.code || c == '\r'.code ||
        Character.getType(c) == Character.SPACE_SEPARATOR.toInt()

    private fun isControl(c: Int): Boolean {
        if (c == '\t'.code || c == '\n'.code || c == '\r'.code) return false
        return when (Character.getType(c)) {
            Character.CONTROL.toInt(), Character.FORMAT.toInt(), Character.UNASSIGNED.toInt(),
            Character.PRIVATE_USE.toInt(), Character.SURROGATE.toInt() -> true
            else -> false
        }
    }

    private fun isPunct(c: Int): Boolean {
        if (c in 33..47 || c in 58..64 || c in 91..96 || c in 123..126) return true
        return when (Character.getType(c)) {
            Character.CONNECTOR_PUNCTUATION.toInt(), Character.DASH_PUNCTUATION.toInt(),
            Character.START_PUNCTUATION.toInt(), Character.END_PUNCTUATION.toInt(),
            Character.INITIAL_QUOTE_PUNCTUATION.toInt(), Character.FINAL_QUOTE_PUNCTUATION.toInt(),
            Character.OTHER_PUNCTUATION.toInt() -> true
            else -> false
        }
    }

    private fun isCjk(c: Int) = c in 0x4E00..0x9FFF || c in 0x3400..0x4DBF || c in 0x20000..0x2A6DF ||
        c in 0x2A700..0x2B73F || c in 0x2B740..0x2B81F || c in 0x2B820..0x2CEAF ||
        c in 0xF900..0xFAFF || c in 0x2F800..0x2FA1F
}
