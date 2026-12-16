"""
asr_eval.py  -  which whisper.cpp model should the phone ship? (Android plan, Task 7)

    python asr_eval.py clips                          # build app/test_audio/clips/ + clips.csv
    python asr_eval.py transcribe --models tiny.en-q8_0 base.en-q8_0 small.en-q5_1
    python asr_eval.py score      --models tiny.en-q8_0 base.en-q8_0 small.en-q5_1

Every clip is played through the phone's listening policy: transcribe the first 5 s, 10 s, 15 s
(always all audio heard so far), identify with mobile_sim after each window, stop when the policy
says so. Transcription uses whisper.cpp (pywhispercpp) with the decoding options of the phone
(ANDROID_SPEC 5.2), and is cached, so "score" can be re-run without re-transcribing.

Clip kinds: tts (dev queries read by Windows SAPI, with background noise), recorded (real
playback from a speaker; drop WAVs into app/test_audio/clips/recorded/ and list them in
recorded.csv as file,label), negative (non-Marvel speech, synthetic music, room noise).
Clips contain subtitle text or film audio, so app/test_audio/ is git-ignored.
"""
import argparse, csv, hashlib, json, re, subprocess, tempfile, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
CLIPS = ROOT / "app" / "test_audio" / "clips"
MODELS = ROOT / "index_data" / "whisper"
CACHE = ROOT / "index_data" / "asr_cache"
SR = 16000
CLIP_S = 15.0
SILENCE_RMS = 0.002                       # ANDROID_SPEC 5.2 energy gate

# official files of the whisper.cpp model repo: size and SHA-256 (from its LFS metadata)
WHISPER = {
    "tiny.en-q8_0": (43550795, "5bc2b3860aa151a4c6e7bb095e1fcce7cf12c7b020ca08dcec0c6d018bb7dd94"),
    "base.en-q8_0": (81781811, "a4d4a0768075e13cfd7e19df3ae2dbc4a68d37d36a7dad45e8410c9a34f8c87e"),
    "small.en-q5_1": (190098681, "bfdff4894dcb76bbf647d56263ea2a96645423f1669176f4844a1bf8e478ad30"),
    "small.en-q8_0": (264477561, "67a179f608ea6114bd3fdb9060e762b588a3fb3bd00c4387971be4d177958067"),
}
WHISPER_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{}.bin"

_BRACKETS = re.compile(r"\[[^\]]*\]|\([^)]*\)|\*[^*]*\*")
_SYMBOLS = re.compile(r"[♪♫]")


# ------------------------------------------------------------------ pure helpers (ported to Kotlin)
def clean_transcript(text):
    """Drop non-speech annotations ([MUSIC], (laughs), *sighs*, ♪) and collapse whitespace."""
    text = _SYMBOLS.sub(" ", _BRACKETS.sub(" ", text))
    return re.sub(r"\s+", " ", text).strip()


def is_silent(audio):
    return len(audio) == 0 or float(np.sqrt(np.mean(np.square(audio, dtype=np.float64)))) < SILENCE_RMS


def listen(audio, transcribe, identify, policy):
    """The phone's listening loop on a recorded clip: returns the window it answered at, the
    result shown and the transcript. transcribe(audio_so_far) -> text, identify(text) -> result."""
    from mobile_sim import should_answer
    step = int(policy["window_s"] * SR)
    for w in range(1, policy["max_windows"] + 1):
        text = transcribe(audio[:min(len(audio), w * step)])
        res = identify(text)
        if should_answer(w, res, policy):
            return {"window": w, "result": res, "transcript": text}
    raise AssertionError("policy never answered")          # should_answer is True at max_windows


def score_clips(rows):
    marvel = [r for r in rows if r["kind"] != "negative"]
    neg = [r for r in rows if r["kind"] == "negative"]
    return {"marvel": len(marvel),
            "correct": sum(r["status"] == "match" and r["answer"] == r["label"] for r in marvel),
            "wrong": sum(r["status"] == "match" and r["answer"] != r["label"] for r in marvel),
            "no_match": sum(r["status"] != "match" for r in marvel),
            "negatives": len(neg),
            "false_accepts": sum(r["status"] == "match" for r in neg)}


# ------------------------------------------------------------------ models
def fetch_whisper(name, out_dir=MODELS):
    """Download an official whisper.cpp model once and check its size and SHA-256.
    curl, not requests: on Windows it uses the system certificate store, which works behind
    TLS-inspecting antivirus/proxies where Python's certifi bundle fails. The hash check below is
    what proves the file is the official one."""
    size, sha = WHISPER[name]
    out = Path(out_dir) / f"ggml-{name}.bin"
    if out.exists() and out.stat().st_size == size:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp, h = out.with_suffix(".part"), hashlib.sha256()
    subprocess.run(["curl", "-sSfL", "--retry", "3", "-o", str(tmp), WHISPER_URL.format(name)],
                   check=True)
    with open(tmp, "rb") as f:
        for block in iter(lambda: f.read(1 << 22), b""):
            h.update(block)
    if tmp.stat().st_size != size or h.hexdigest() != sha:
        tmp.unlink()
        raise SystemExit(f"{name}: download does not match the official size/SHA-256")
    tmp.replace(out)
    return out


class Whisper:
    """whisper.cpp with the phone's settings: English, greedy, no timestamps, no context."""

    def __init__(self, name, threads=4):
        from pywhispercpp.model import Model
        self.model = Model(str(fetch_whisper(name)), redirect_whispercpp_logs_to=None,
                           n_threads=threads, language="en", no_context=True, no_timestamps=True,
                           single_segment=False, suppress_nst=True, print_progress=False,
                           print_realtime=False, greedy={"best_of": 1})

    def __call__(self, audio):
        if is_silent(audio):
            return ""
        segs = self.model.transcribe(np.ascontiguousarray(audio, np.float32))
        return clean_transcript(" ".join(s.text for s in segs))


# ------------------------------------------------------------------ clip set
def _tts(text, path):
    """Windows SAPI voice -> 16 kHz mono WAV."""
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, encoding="utf-8") as f:
        f.write(text)
    ps = ("Add-Type -AssemblyName System.Speech; "
          "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
          "$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, "
          "[System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, "
          "[System.Speech.AudioFormat.AudioChannel]::Mono); "
          f"$s.SetOutputToWaveFile('{path}', $fmt); "
          f"$s.Speak([IO.File]::ReadAllText('{f.name}')); $s.Dispose()")
    subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True)
    Path(f.name).unlink()


def _fit(audio, rng, noise_db=None):
    """Pad/cut to 15 s (speech starts at a random point in the first second), add noise at noise_db SNR."""
    n = int(CLIP_S * SR)
    out = np.zeros(n, np.float32)
    start = int(rng.uniform(0, 0.8) * SR)
    seg = audio[:n - start]
    out[start:start + len(seg)] = seg
    if noise_db is not None:
        noise = np.cumsum(rng.normal(size=n)).astype(np.float32)        # brown noise, like a room
        noise -= np.convolve(noise, np.ones(400) / 400, "same")
        p_sig = np.mean(seg ** 2) if len(seg) else 1e-6
        noise *= np.sqrt(p_sig / 10 ** (noise_db / 10) / np.mean(noise ** 2))
        out += noise
    return np.clip(out, -1, 1)


def _music(rng, seconds=CLIP_S):
    """Synthetic instrumental: chords with a beat. No speech, no copyrighted audio."""
    t = np.arange(int(seconds * SR)) / SR
    roots = rng.choice([110.0, 130.8, 146.8, 164.8, 196.0], 4)
    out = np.zeros_like(t)
    for i, f0 in enumerate(np.repeat(roots, int(np.ceil(seconds / 4)))[:int(np.ceil(seconds / 1))]):
        m = (t >= i) & (t < i + 1)
        for ratio in (1.0, 1.25, 1.5, 2.0):
            out[m] += np.sin(2 * np.pi * f0 * ratio * t[m]) * np.exp(-2 * (t[m] - i))
    beat = (np.sin(2 * np.pi * 2 * t) > 0.95) * rng.normal(size=len(t)) * 0.5
    out = out / np.abs(out).max() * 0.3 + beat * 0.2
    return out.astype(np.float32)


def make_clips(n_tts=20, n_neg_speech=10, n_music=5, n_noise=5, seed=0):
    import pandas as pd
    import soundfile as sf
    rng = np.random.default_rng(seed)
    CLIPS.mkdir(parents=True, exist_ok=True)
    q = pd.read_parquet(ROOT / "eval" / "dev.parquet")
    pos = q[~q.is_negative & ~q.noisy & (q.length == 40)].drop_duplicates("true_title")
    neg = q[q.is_negative & ~q.noisy & (q.length == 40)]
    rows = []

    def save(name, audio, kind, label=""):
        sf.write(CLIPS / name, audio, SR, subtype="PCM_16")
        rows.append({"file": name, "label": label, "kind": kind})

    for i, r in enumerate(pos.sample(n_tts, random_state=seed).itertuples()):
        raw = CLIPS / f"_tts{i}.wav"
        _tts(r.query, raw)
        audio, _ = sf.read(raw, dtype="float32")
        raw.unlink()
        save(f"tts_{i:02d}.wav", _fit(audio, rng, noise_db=rng.uniform(10, 25)), "tts", r.true_title)
    for i, r in enumerate(neg.sample(n_neg_speech, random_state=seed).itertuples()):
        raw = CLIPS / f"_neg{i}.wav"
        _tts(r.query, raw)
        audio, _ = sf.read(raw, dtype="float32")
        raw.unlink()
        save(f"neg_speech_{i:02d}.wav", _fit(audio, rng, noise_db=rng.uniform(10, 25)), "negative")
    for i in range(n_music):
        save(f"neg_music_{i:02d}.wav", _music(rng), "negative")
    for i in range(n_noise):
        level = [0.0005, 0.003, 0.01, 0.03, 0.05][i % 5]                  # silent room ... loud fan
        noise = np.cumsum(rng.normal(size=int(CLIP_S * SR))).astype(np.float32)
        noise -= np.convolve(noise, np.ones(400) / 400, "same")
        save(f"neg_noise_{i:02d}.wav", noise / noise.std() * level, "negative")
    rec = CLIPS / "recorded" / "recorded.csv"
    if rec.exists():
        for r in csv.DictReader(rec.open(encoding="utf-8")):
            rows.append({"file": f"recorded/{r['file']}", "label": r["label"],
                         "kind": "recorded" if r["label"] else "negative"})
    with open(CLIPS / "clips.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, ["file", "label", "kind"])
        w.writeheader()
        w.writerows(rows)
    print(f"{len(rows)} clips -> {CLIPS / 'clips.csv'}")


def load_clips():
    import soundfile as sf
    out = []
    for r in csv.DictReader((CLIPS / "clips.csv").open(encoding="utf-8")):
        audio, sr = sf.read(CLIPS / r["file"], dtype="float32", always_2d=True)
        audio = audio[:, 0]
        if sr != SR:
            audio = np.interp(np.arange(0, len(audio), sr / SR), np.arange(len(audio)), audio)
        out.append({**r, "audio": audio.astype(np.float32)})
    return out


# ------------------------------------------------------------------ the two stages
def transcribe_all(models, policy):
    CACHE.mkdir(parents=True, exist_ok=True)
    clips = load_clips()
    step = int(policy["window_s"] * SR)
    for name in models:
        cache_p = CACHE / f"{name}.json"
        cache = json.loads(cache_p.read_text()) if cache_p.exists() else {}
        todo = [c for c in clips if c["file"] not in cache]
        if not todo:
            continue
        asr = Whisper(name)
        for c in todo:
            texts, secs = [], []
            for w in range(1, policy["max_windows"] + 1):
                t0 = time.perf_counter()
                texts.append(asr(c["audio"][:min(len(c["audio"]), w * step)]))
                secs.append(time.perf_counter() - t0)
            cache[c["file"]] = {"text": texts, "secs": secs}
            cache_p.write_text(json.dumps(cache, indent=1))
        print(f"{name}: transcribed {len(todo)} clips")


def score_all(models, cfg):
    from mobile_sim import MobileSearcher
    sim = MobileSearcher(cfg)
    policy = cfg["policy"]
    clips = load_clips()
    report = {}
    for name in models:
        cache = json.loads((CACHE / f"{name}.json").read_text())
        rows = []
        for c in clips:
            texts = cache[c["file"]]["text"]
            step = int(policy["window_s"] * SR)
            got = listen(c["audio"], lambda a: texts[min(len(texts), -(-len(a) // step)) - 1],
                         sim.identify, policy)
            res = got["result"]
            rows.append({"file": c["file"], "kind": c["kind"], "label": c["label"],
                         "status": res["status"], "window": got["window"],
                         "answer": res["candidates"][0]["label"] if res.get("candidates") else "",
                         "transcript": got["transcript"]})
        s = score_clips(rows)
        secs = [x["secs"][1] for x in cache.values()]                  # 10 s of audio
        s["asr_seconds_10s_audio"] = round(float(np.mean(secs)), 2)
        s["model_mb"] = round(WHISPER[name][0] / 1e6)
        report[name] = {"summary": s, "rows": rows}
        print(f"{name:15s} Marvel {s['correct']}/{s['marvel']} correct, {s['wrong']} wrong, "
              f"{s['no_match']} no match | negatives {s['false_accepts']}/{s['negatives']} accepted "
              f"| {s['asr_seconds_10s_audio']} s per 10 s window (laptop) | {s['model_mb']} MB")
    (CACHE / "report.json").write_text(json.dumps(report, indent=1))
    return report


def main():
    import build_index as bi
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["clips", "transcribe", "score"])
    ap.add_argument("--models", nargs="+", default=["tiny.en-q8_0", "base.en-q8_0", "small.en-q5_1"])
    ap.add_argument("--config", default=str(ROOT / "configs" / "mobile.json"))
    a = ap.parse_args()
    cfg = bi.load_config(a.config)
    if a.stage == "clips":
        make_clips()
    elif a.stage == "transcribe":
        transcribe_all(a.models, cfg["policy"])
    else:
        score_all(a.models, cfg)


if __name__ == "__main__":
    main()
