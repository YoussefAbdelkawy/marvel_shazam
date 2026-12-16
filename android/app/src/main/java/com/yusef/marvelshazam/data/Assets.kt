package com.yusef.marvelshazam.data

import android.content.Context
import org.json.JSONObject
import java.io.File
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.channels.FileChannel

/** The exported index, models and config inside the APK (written by export_android.py). */
class Assets(private val ctx: Context) {

    /** null when every file in manifest.json is present with its exact size, else what is wrong. */
    fun check(manifest: String = text("manifest.json")): String? {
        val files = JSONObject(manifest).getJSONObject("files")
        for (path in files.keys()) {
            val want = files.getJSONObject(path).getLong("size")
            if (size(path) != want) return "missing or wrong size: $path"
        }
        return null
    }

    /** Uncompressed assets report their size directly; compressed ones (json, txt) are counted. -1 = missing. */
    private fun size(path: String): Long = try {
        ctx.assets.openFd(path).use { it.length }
    } catch (e: java.io.FileNotFoundException) {
        try { ctx.assets.open(path).use { s -> val b = ByteArray(1 shl 16); var n = 0L; while (true) { val r = s.read(b); if (r < 0) break; n += r }; n } }
        catch (e: java.io.IOException) { -1L }
    }

    /** Read-only, little-endian view of an uncompressed asset, memory-mapped from the APK. */
    fun map(path: String): ByteBuffer {
        val buf = try {
            ctx.assets.openFd(path).use { fd ->
                FileInputStream(fd.fileDescriptor).channel.use { ch ->
                    ch.map(FileChannel.MapMode.READ_ONLY, fd.startOffset, fd.length)
                }
            }
        } catch (e: java.io.FileNotFoundException) {      // compressed in the APK: map a copy instead
            val f = copyOut(path)
            FileInputStream(f).channel.use { it.map(FileChannel.MapMode.READ_ONLY, 0, f.length()) }
        }
        return buf.order(ByteOrder.LITTLE_ENDIAN)
    }

    fun text(path: String): String = ctx.assets.open(path).use { it.readBytes().toString(Charsets.UTF_8) }

    /** A real file for native code (whisper.cpp) that cannot read from the APK; reused if the size matches. */
    fun copyOut(path: String): File {
        val out = File(ctx.noBackupFilesDir, path)
        if (out.exists() && out.length() == size(path)) return out
        out.parentFile!!.mkdirs()
        val tmp = File(out.path + ".part")
        ctx.assets.open(path).use { inp -> tmp.outputStream().use { inp.copyTo(it, 1 shl 20) } }
        if (!tmp.renameTo(out)) error("could not write ${out.path}")
        return out
    }
}
