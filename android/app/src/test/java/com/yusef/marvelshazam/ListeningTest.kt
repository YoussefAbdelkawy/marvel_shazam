package com.yusef.marvelshazam

import com.yusef.marvelshazam.search.Policy
import org.json.JSONObject
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.util.Random

/** Same cases as tests/test_asr_eval.py and tests/test_mobile_sim.py::test_should_answer. */
class ListeningTest {
    private val always2 = Policy(JSONObject("""{"window_s":5,"max_windows":3,"decide_at":2,"early_accept":null,"none_below":0.05}"""))
    private val early = Policy(JSONObject("""{"window_s":5,"max_windows":3,"decide_at":2,"early_accept":0.95,"none_below":0.05}"""))

    @Test fun cleanTranscript() {
        assertEquals("Thank you.", Listening.clean(" Thank you.  "))
        assertEquals("I am Groot we are", Listening.clean("[MUSIC] I am Groot (laughs) we are"))
        assertEquals("", Listening.clean("[BLANK_AUDIO]"))
        assertEquals("", Listening.clean("(upbeat music)\n"))
        assertEquals("la la Avengers, assemble!", Listening.clean("♪ la la ♪ Avengers,   assemble!"))
    }

    @Test fun quietAudioIsSilence() {
        val r = Random(0)
        assertTrue(Listening.isSilent(FloatArray(16000) { (r.nextGaussian() * 0.001).toFloat() }))
        assertFalse(Listening.isSilent(FloatArray(16000) { (r.nextGaussian() * 0.05).toFloat() }))
        assertTrue(Listening.isSilent(FloatArray(0)))
    }

    @Test fun shouldAnswer() {
        assertFalse(Listening.shouldAnswer(1, "match", 0.99, always2))     // no early answer when off
        assertTrue(Listening.shouldAnswer(2, "match", 0.60, always2))
        assertFalse(Listening.shouldAnswer(2, "unsure", 0.1, always2))
        assertFalse(Listening.shouldAnswer(2, "silence", 0.0, always2))
        assertTrue(Listening.shouldAnswer(3, "none", 0.01, always2))        // last window always answers
        assertTrue(Listening.shouldAnswer(1, "match", 0.96, early))
        assertFalse(Listening.shouldAnswer(1, "match", 0.94, early))
    }
}
