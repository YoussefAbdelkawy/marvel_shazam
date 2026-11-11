package com.yusef.marvelshazam.data

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test
import org.junit.runner.RunWith

@RunWith(AndroidJUnit4::class)
class AssetsTest {
    private val assets = Assets(InstrumentationRegistry.getInstrumentation().targetContext)

    @Test fun checkOk() = assertNull(assets.check())

    @Test fun truncatedFileIsReported() {
        val m = """{"files": {"dense/scales.f32": {"size": 1537, "sha256": ""}}}"""
        assertEquals("missing or wrong size: dense/scales.f32", assets.check(m))
    }

    @Test fun mapReadsLittleEndian() {
        val b = assets.map("dense/scales.f32")
        assertEquals(384 * 4, b.capacity())
        val s = b.asFloatBuffer()
        assert((0 until 384).all { s[it] > 0f })
    }
}
