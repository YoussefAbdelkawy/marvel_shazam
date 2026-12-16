package com.yusef.marvelshazam.search

import org.json.JSONArray
import java.io.File

/** Golden files written by export_android.py --steps golden (git-ignored: they contain subtitle text). */
object Golden {
    fun array(name: String): JSONArray =
        JSONArray(javaClass.classLoader!!.getResource("golden/$name")!!.readText(Charsets.UTF_8))

    fun text(name: String): String =
        javaClass.classLoader!!.getResource("golden/$name")!!.readText(Charsets.UTF_8)

    val vocab: List<String> by lazy { File("src/main/assets/embed/vocab.txt").readLines(Charsets.UTF_8) }
}
