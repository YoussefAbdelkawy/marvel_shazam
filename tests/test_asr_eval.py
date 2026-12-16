import numpy as np
import pytest

POLICY = {"window_s": 5.0, "max_windows": 3, "decide_at": 2, "early_accept": None, "none_below": 0.05}


@pytest.mark.parametrize("raw,want", [
    (" Thank you.  ", "Thank you."),
    ("[MUSIC] I am Groot (laughs) we are", "I am Groot we are"),
    ("[BLANK_AUDIO]", ""),
    ("(upbeat music)\n", ""),
    ("♪ la la ♪ Avengers,   assemble!", "la la Avengers, assemble!"),
])
def test_clean_transcript(raw, want):
    from asr_eval import clean_transcript
    assert clean_transcript(raw) == want


def test_quiet_audio_is_treated_as_silence():
    from asr_eval import is_silent
    rng = np.random.default_rng(0)
    assert is_silent(rng.normal(0, 0.001, 16000).astype("f4"))
    assert not is_silent(rng.normal(0, 0.05, 16000).astype("f4"))


def _listen(transcripts, results):
    from asr_eval import listen
    heard = []

    def identify(text):
        heard.append(text)
        return results[len(heard) - 1]
    audio = np.zeros(16000 * 15, "f4")
    return listen(audio, lambda a: transcripts[len(a) // 80000 - 1], identify, POLICY), heard


def test_listen_answers_at_window_two_on_a_match():
    out, heard = _listen(["i am", "i am groot", "x"],
                         [{"status": "unsure"}, {"status": "match", "confidence": 0.7}, None])
    assert out["window"] == 2 and out["result"]["status"] == "match" and heard == ["i am", "i am groot"]


def test_listen_keeps_listening_to_window_three_when_unsure():
    out, _ = _listen(["a", "a b", "a b c"],
                     [{"status": "unsure"}, {"status": "unsure"}, {"status": "none"}])
    assert out["window"] == 3 and out["result"]["status"] == "none"


def test_listen_feeds_all_audio_heard_so_far():
    from asr_eval import listen
    lengths = []
    listen(np.zeros(16000 * 15, "f4"), lambda a: lengths.append(len(a)) or "x",
           lambda t: {"status": "unsure"}, POLICY)
    assert lengths == [80000, 160000, 240000]


def test_listen_short_clip_still_gets_three_windows():
    from asr_eval import listen
    lengths = []
    listen(np.zeros(16000 * 7, "f4"), lambda a: lengths.append(len(a)) or "",
           lambda t: {"status": "silence"}, POLICY)
    assert lengths == [80000, 112000, 112000]


def test_score_clips_counts_each_outcome():
    from asr_eval import score_clips
    rows = [{"kind": "tts", "label": "A (2001)", "answer": "A (2001)", "status": "match"},
            {"kind": "recorded", "label": "B (2002)", "answer": "C (2003)", "status": "match"},
            {"kind": "tts", "label": "B (2002)", "answer": "", "status": "none"},
            {"kind": "negative", "label": "", "answer": "A (2001)", "status": "match"},
            {"kind": "negative", "label": "", "answer": "", "status": "none"},
            {"kind": "negative", "label": "", "answer": "B (2002)", "status": "unsure"}]
    s = score_clips(rows)
    assert (s["marvel"], s["correct"], s["wrong"], s["no_match"]) == (3, 1, 1, 1)
    assert (s["negatives"], s["false_accepts"]) == (3, 1)        # "unsure" is not an accept
