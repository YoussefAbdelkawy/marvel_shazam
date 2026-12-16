# Marvel Shazam Android APK Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One sideloadable, fully offline Android APK that identifies the Marvel movie or episode playing from 5-15 s of dialogue, with the same shield UI as the desktop app.

**Architecture:** Python exports every model and index into flat binary assets and ships a pure-numpy simulator (`mobile_sim.py`) that reads only those assets; accuracy is proven on the simulator before any Android code exists. The Kotlin app is a port of that simulator (whisper.cpp + ONNX Runtime + a C++ int8 dot-product kernel + Kotlin BM25/voting/calibrator) checked against golden files the simulator writes. The UI is the existing `app/static/index.html` in a WebView behind a small JS adapter.

**Tech Stack:** Python 3.13 (onnx, onnxruntime, numpy, pytest) · Kotlin, Gradle Kotlin DSL, AGP · NDK + CMake · whisper.cpp (git submodule) · ONNX Runtime Android · androidx.webkit `WebViewAssetLoader`.

**Spec:** `docs/ANDROID_SPEC.md`. Read it with this plan. Where they disagree, the "Spec deltas" below win (the spec was written before the v2 catalog).

## Spec deltas (decided here)

| # | Spec says | This plan uses | Why |
|---|---|---|---|
| D1 | 291,310 chunks, 706 labels, model `bge-small-marvel-ft`, base config `configs/step6_finetune.json` | **410,786 chunks, 1,235 files**, model `models/bge-small-marvel-ft-v2`, base config = current `config.json` | The repo moved to the v2 catalog (commit 6e36df3). Never hard-code N; read it from the index. |
| D2 | `vectors.i8` 112 MB, postings 58 MB, total ≈ 305 MB | vectors **≈ 158 MB** (410,786 × 384), postings ≈ 80 MB (measure), total ≈ 390 MB | Follows from D1. S8 (≤ 450 MB) still holds; export fails if assets > 430 MB. |
| D3 | S1: dev SCORE ≥ 0.90 (vs 0.926 desktop v1 without reranker) | S1: run D ≥ **run A − 0.02**, where run A = desktop v2 without reranker, recalibrated (Task 2) | v2 numbers are not comparable with v1; the no-reranker v2 reference does not exist yet. |
| D4 | Tie rule "lower chunk_id first, same as Python" | `mobile_sim.py` **defines** the rule (score desc, then chunk_id asc) and Kotlin matches the sim | Desktop Python actually breaks RRF ties by dict insertion order; the sim is the mobile source of truth. |
| D5 | Chunk text compressed with zstd per title | **raw DEFLATE** (`zlib` in Python, `java.util.zip.Inflater` on Android) | No extra native dependency. |
| D6 | Early answer after 1 window if p ≥ 0.95 | Policy constants live in `search_config.json`; mobile ships `"early_accept": null` (always decide at window 2) | Spec open question 2 + HANDOFF next-step 4: always-2-windows was more accurate and safest. |
| D7 | arm64-v8a only | `release`: arm64-v8a only. `debug`/`parity`: arm64-v8a + x86_64 | Only x86_64 emulator images are installed; `dense_search.cpp` gets a scalar fallback. |
| D8 | SHA-256 of all assets checked | SHA-256 only in export + `parity` tests; app start checks **file sizes** against `manifest.json` | Hashing ~390 MB at every start breaks S6 (cold start ≤ 8 s). |
| D9 | Open question 4 | Keep "Type a line instead" on the phone | Needed for testing and for demos without audio. |

## Global Constraints

- Fully offline: `AndroidManifest.xml` requests `RECORD_AUDIO` only. No `INTERNET` permission.
- Min SDK 28. Target/compile SDK 36 (installed). Package `com.yusef.marvelshazam`.
- JDK: Android Studio's bundled JBR (`C:\Program Files\Android\Android Studio\jbr`). The `java` on PATH is 1.8 and must not be used; set `org.gradle.java.home` in `android/gradle.properties`.
- All search constants (k=20, dense_depth=50, bm25_depth=50, rrf_k=60, T, calibrator, thresholds, policy) come from `search_config.json`. Never hard-coded in Kotlin.
- `prepare_eval.py`, `evaluate.py`, `eval/` are frozen. Do not edit them. The test split is run **once**, in Task 14.
- Pin every version when it is first added (NDK, CMake, AGP, Kotlin, ONNX Runtime Android, whisper.cpp tag) in `android/gradle/libs.versions.toml`; look the current stable versions up with Context7, do not guess. Record them in `manifest.json`.
- Git: work on branch `feat/android-app` (cut from `feat/desktop-app`); never push to `main`; finish with a PR. `android/app/src/main/assets/`, `*.jks`, `android/local.properties`, `android/.gradle`, `android/**/build` are git-ignored.
- The APK contains subtitle text. It is for personal sideloading only: **never attach it to a public GitHub release**.
- Budgets (reference phone): tap-to-answer ≤ 12 s, per-window processing ≤ 2.5 s, cold start ≤ 8 s, peak PSS ≤ 1.2 GB, APK ≤ 450 MB, works in flight mode.

## Needed from Youssef (blocks the marked tasks)

1. **A reference phone** (arm64, Android 9+, 4 GB+ RAM) with USB debugging on. Needed from Task 9 (on-device parity) onwards. Tasks 1-8 need no phone.
2. **20 recordings** of real Marvel playback from a TV/laptop speaker at 1-2 m, 15 s each, plus 10 non-Marvel recordings (Task 7).

## Review Focus

Inputs the spec implies but its tests do not exercise; each has a test in the named task.

1. **Empty or 1-word transcript** (no bigrams, nothing to embed sensibly) → status `silence`/`none`, no crash, no division by zero. Tasks 6, 11.
2. **Loud music with no speech** (Whisper hallucinates "Thank you." / "[MUSIC]") → `none`, not a confident match. Tasks 7, 12.
3. **Every query word outside the BM25 vocabulary** → BM25 list empty, `bm25_top = 0`, dense-only result still produced. Tasks 6, 10.
4. **Assets missing or truncated** (interrupted install, low storage) → the UI shows an error state with the failing file name; no native crash from an out-of-range mmap read. Task 9.
5. **Mic permission denied, or revoked / app backgrounded mid-session** → session cancelled cleanly, "Microphone is off" state with a settings button. Tasks 12, 13.

## File Structure

```
configs/mobile.json            search settings for the phone (no reranker, own calibrator, policy)
export_android.py              writes every asset + manifest + golden files
mobile_sim.py                  MobileSearcher: numpy port of the phone pipeline, reads only assets
evaluate_mobile.py             runs frozen evaluate.py / tune.py with MobileSearcher swapped in
asr_eval.py                    compares whisper.cpp models on the audio clip set
tests/                         pytest (new): test_export_*.py, test_mobile_sim.py
RESULTS_MOBILE.md              runs A-E, model choice, parity, performance, 60-clip report
app/static/api.js              fetch()/bridge adapter shared by desktop and Android
android/                       layout exactly as spec section 7.2, plus:
  app/src/main/java/com/yusef/marvelshazam/search/Scoring.kt   pure functions (rrf, vote, features, calibrator, quote)
  app/src/main/java/com/yusef/marvelshazam/audio/AudioSource.kt  MicSource + FileSource
```

---

## Phase 1: prove accuracy in Python (no Android code)

### Task 1: Toolchain and empty app

**Files:**
- Create: `android/settings.gradle.kts`, `android/build.gradle.kts`, `android/gradle.properties`, `android/gradle/libs.versions.toml`, `android/app/build.gradle.kts`, `android/app/src/main/AndroidManifest.xml`, `android/app/src/main/java/com/yusef/marvelshazam/MainActivity.kt`, `android/app/src/main/assets/web/index.html` (one line: "hello")
- Modify: `.gitignore`

- [ ] **Step 1:** `git checkout -b feat/android-app`.
- [ ] **Step 2:** Install NDK (r27 LTS line) and CMake 3.22.1 with `%LOCALAPPDATA%\Android\Sdk\cmdline-tools\latest\bin\sdkmanager.bat` (install `cmdline-tools;latest` from Android Studio's SDK Manager first if that folder is missing). Verify: `ls $env:LOCALAPPDATA\Android\Sdk\ndk` and `...\cmake` each list one version.
- [ ] **Step 3:** Create the Gradle project. `app/build.gradle.kts`: `minSdk 28`, `compileSdk/targetSdk 36`, `ndk.abiFilters` per D7, `androidResources { noCompress += listOf("i8","bin","f32","u32","onnx") }`, build types `debug`, `release` (R8 on), `parity` (`initWith(debug)`, extra asset dir `src/parity/assets`). `MainActivity` shows a `WebView` loading `https://appassets.androidplatform.net/assets/web/index.html` through `WebViewAssetLoader`.
- [ ] **Step 4:** Append the git-ignore entries from Global Constraints.
- [ ] **Step 5:** Run `cd android; .\gradlew.bat assembleDebug`. Expected: `BUILD SUCCESSFUL`, `app/build/outputs/apk/debug/app-debug.apk` exists.
- [ ] **Step 6:** Start the x86_64 emulator (or plug in the phone), `adb install -r app-debug.apk`, launch. Expected: "hello" on screen. (`adb` is at `%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe`; it is not on PATH.)
- [ ] **Step 7:** Commit `chore(android): toolchain + empty WebView app`.

### Task 2: Mobile config and desktop reference (run A)

**Files:** Create `configs/mobile.json`, `RESULTS_MOBILE.md`. Install `pytest onnx` into `.venv`.

**Interfaces — Produces:** `configs/mobile.json` = `config.json` with `search.rerank: false`, calibrator refitted without `rerank_top` (12 features), and a new block:

```json
"policy": {"window_s": 5.0, "max_windows": 3, "decide_at": 2, "early_accept": null, "none_below": 0.05}
```

- [ ] **Step 1:** Copy `config.json` → `configs/mobile.json`, set `rerank: false`, add `policy`.
- [ ] **Step 2:** `python tune.py --config configs/mobile.json --write`. Expected: prints new T / thresholds; the written calibrator's `features` has 12 names and no `rerank_top`.
- [ ] **Step 3:** `python evaluate.py --run mobile_A --config configs/mobile.json`. Expected: last line `SCORE=<a>`. Record `<a>` as **run A** in `RESULTS_MOBILE.md`; S1 target = `<a> − 0.02`.
- [ ] **Step 4:** Commit.

### Task 3: ONNX export and int8 embedder

**Files:** Create `export_android.py`, `tests/test_export_onnx.py`.

**Interfaces — Produces:**
- `export_onnx(model_dir: str, out_dir: Path, int8: bool = True) -> Path` → writes `embed/model.int8.onnx` (and `embed/model.fp32.onnx`, kept outside the APK as fallback) + `embed/vocab.txt`. Opset 17; inputs `input_ids`, `attention_mask`, `token_type_ids` with dynamic batch/sequence; output = CLS vector (not normalised).
- `class OnnxEmbedder(model_path: Path, vocab_dir: Path)` with `encode(texts: list[str], batch_size: int = 64) -> np.ndarray` → float32 `[n, 384]`, L2-normalised, max length 128, 4 intra-op threads.
- CLI: `python export_android.py --config configs/mobile.json --out android/app/src/main/assets --steps onnx,vectors,bm25,chunks,config,whisper,golden,manifest` (each later task adds its step).

- [ ] **Step 1: failing tests**

```python
def test_fp32_onnx_matches_pytorch(dev_queries_500, tmp_path):   # fixture: 500 dev queries, fixed seed
    ref = bi.Embedder("models/bge-small-marvel-ft-v2").encode(dev_queries_500, progress=False)
    got = OnnxEmbedder(export_onnx(MODEL, tmp_path, int8=False), tmp_path / "embed").encode(dev_queries_500)
    assert (ref * got).sum(1).min() >= 0.9999

def test_int8_onnx_close_to_pytorch(...):      # same, int8=True
    assert (ref * got).sum(1).min() >= 0.999   # spec 5.4

def test_encode_empty_string_is_finite(...):
    assert np.isfinite(emb.encode([""])).all()
```

- [ ] **Step 2:** `pytest tests/test_export_onnx.py -v` → FAIL (import error).
- [ ] **Step 3:** Implement with `torch.onnx.export` on the underlying HF model and `onnxruntime.quantization.quantize_dynamic(weight_type=QInt8)`.
- [ ] **Step 4:** Tests pass. If the int8 test fails at 0.999, record the measured minimum and continue: the fallback ladder in Task 6 decides.
- [ ] **Step 5:** Commit.

### Task 4: Dense vectors and BM25 postings

**Files:** Modify `export_android.py`. Create `tests/test_export_index.py`.

**Interfaces — Produces:**
- `embed_chunks(df: pd.DataFrame, emb: OnnxEmbedder, cache_dir: Path) -> np.ndarray` — float32 `[N,384]`, cached per `text_hash` under `index_data/embeddings/mobile-<model file sha1[:8]>/` (same idea as `bi.embed_with_cache`). Full run ≈ 70 min on the laptop; run it in the background.
- `quantize_vectors(v: np.ndarray) -> tuple[np.ndarray, np.ndarray]` — `scales[d] = max|v[:,d]| / 127` (float32[384]); `q = round(v / scales)` clipped to [-127,127], int8. Files `dense/vectors.i8` (row = chunk_id, C order), `dense/scales.f32`.
- `export_bm25(texts: list[str], s: dict, out_dir: Path) -> dict` — builds `bi.BM25Index(texts, s["bm25_k1"], s["bm25_b"], s["bm25_epsilon"])` and writes `bm25/vocab.json` (`term → term_id`), `bm25/offsets.u32` (uint32[V+1]), `bm25/postings.bin` (per term, records of `<u4 chunk_id, <f2 weight>` sorted by chunk_id; weights taken from `weights_t`, rounded to float16 **here**). Returns `{"terms": V, "postings": P}`.
- All multi-byte values little-endian.

- [ ] **Step 1: failing tests**

```python
def test_quantize_roundtrip_scores():
    v = normalize(rng.normal(size=(1000, 384)).astype("f4")); q, s = quantize_vectors(v)
    assert q.dtype == np.int8 and s.shape == (384,)
    exact = v @ v[0]; approx = (q.astype("f4") @ (v[0] * s))       # spec 5.5 formula
    assert np.abs(exact - approx).max() < 0.01
    assert (np.argsort(-exact)[:10] == np.argsort(-approx)[:10]).mean() >= 0.9

def test_bm25_postings_reproduce_scores(tmp_path):
    texts = ["i am iron man", "i can do this all day", "we are groot", "iron man and groot"]
    export_bm25(texts, S, tmp_path)
    want = bi.BM25Index(texts).scores(["iron man groot"]).toarray()[0]
    got = scores_from_files(tmp_path, bi.norm("iron man groot"), n=4)   # test helper reading the 3 files
    assert np.allclose(want, got, atol=2e-3)                           # float16 rounding

def test_bm25_unknown_words_give_empty(tmp_path): ...   # query "zzzz qqqq" → all zeros
```

- [ ] **Step 2:** Run → FAIL. **Step 3:** Implement. **Step 4:** Run → PASS.
- [ ] **Step 5:** `python export_android.py --config configs/mobile.json --steps onnx,vectors,bm25` (background). Expected: `vectors.i8` is exactly `N × 384` bytes with N = row count of `chunks.parquet`; prints postings count and file sizes.
- [ ] **Step 6:** Commit code (assets are git-ignored).

### Task 5: Chunk metadata, text, config, manifest

**Files:** Modify `export_android.py`. Create `tests/test_export_chunks.py`.

**Interfaces — Produces:**
- `chunks/meta.bin`: N packed 17-byte records `<H label_id, <f vote_weight, B type (0 movie, 1 episode), <e position, <H doc_id, <I word_start, <H n_words>`.
- `chunks/labels.json`: list indexed by `label_id` of `{label, title, year, episode, kind}` (use `app.split_label`).
- `chunks/text.bin` + `chunks/text_index.bin`: per `doc_id` (one per `source_file`), the document's words joined by single spaces, UTF-8, raw-DEFLATE compressed; index = `<Q offset, <I compressed_len, <I raw_len>` per doc. Chunk text = `words[word_start : word_start + n_words]`.
- `search_config.json`: `{n_chunks, dim, k, dense_depth, bm25_depth, rrf_k, temperature, calibrator{features,mean,scale,coef,intercept}, threshold_by_length, buckets{short:11, mid:25}, policy{...}}`.
- `manifest.json`: `{git_commit, created, n_chunks, versions{...}, files{path: {size, sha256}}}`; export aborts if the total size > 430 MB.
- `word_start` is recomputed by re-running `bi.load_docs` → `bi.remove_recaps` → `bi.chunk_words` exactly as `bi.make_chunks` does.

- [ ] **Step 1: failing tests**

```python
def test_every_chunk_text_reconstructs(assets, df):      # the correctness gate for word_start
    r = AssetReader(assets)                              # tiny reader in the test helper module
    idx = np.random.default_rng(0).choice(len(df), 5000, replace=False)
    assert all(r.chunk_text(i) == df["text"].iat[i] for i in idx)

def test_meta_matches_parquet(assets, df): ...           # label, vote_weight (1e-6), type, n_words for all rows
def test_manifest_sizes_match_disk(assets): ...
def test_search_config_has_no_rerank_feature(assets):
    assert "rerank_top" not in cfg["calibrator"]["features"] and len(cfg["calibrator"]["features"]) == 12
```

- [ ] **Steps 2-4:** fail → implement → pass (the first test runs over the real export). **Step 5:** Commit.

### Task 6: Mobile simulator, runs B-D, recalibration (gate S1)

**Files:** Create `mobile_sim.py`, `evaluate_mobile.py`, `tests/test_mobile_sim.py`. Modify `configs/mobile.json`, `RESULTS_MOBILE.md`.

**Interfaces — Produces:**
- `class MobileSearcher(cfg: dict, assets: Path = ASSETS, vectors: str = "int8")` reading **only** files under `assets`. Same public surface as `bi.Searcher`: `.s`, `candidates(queries, franchise=None) -> list[dict]`, `decide(cands, **override) -> list[dict]`, `search_batch(queries)`; plus `chunk_text(cid) -> str`, `chunk_row(cid) -> dict`.
- Exact rules (the Kotlin port copies these): query vector float32 `q`; `qs = q * scales`; dense score = float32 dot of int8 row with `qs`; dense top-100 by (score desc, chunk_id asc); BM25 top-50 by (score desc, chunk_id asc), entries with score 0 excluded; RRF `1/(60 + rank + 1)` over dense[:50] and BM25; fused order by (fused desc, chunk_id asc), keep 20; `sim` for all 20 from the int8 formula; voting, features and calibrator in float64 with the formulas of `bi.Searcher.decide/features` (spec 5.7-5.8).
- `evaluate_mobile.py`: `python evaluate_mobile.py evaluate --run mobile_C --config configs/mobile.json [--split test] [--vectors fp32]` and `... tune --write`; it sets `bi.Searcher = MobileSearcher` and calls the unmodified `evaluate.main()` / `tune.main()`.

- [ ] **Step 1: failing tests**

```python
def test_sim_agrees_with_desktop_on_dev_sample(sim, desktop):      # 300 dev queries
    a = [r["ranking"][0][0] for r in desktop.search_batch(Q)]; b = [r["ranking"][0][0] for r in sim.search_batch(Q)]
    assert np.mean([x == y for x, y in zip(a, b)]) >= 0.97
def test_ties_break_by_lower_chunk_id(): ...                       # synthetic 3-chunk asset dir, equal scores
def test_empty_query_returns_no_match(sim):
    r = sim.search_batch([""])[0]; assert r["answer"] == bi.NO_MATCH and np.isfinite(r["confidence"]) or r["ranking"] == []
def test_one_word_query_has_zero_overlap_and_no_crash(sim): ...    # "avengers" → overlap2 == 0.0
def test_all_oov_query_uses_dense_only(sim): ...                   # "zzzz qqqq xxxx" → bm25_top == 0.0, 20 candidates
```

- [ ] **Steps 2-4:** fail → implement → pass.
- [ ] **Step 5:** Run B: `evaluate_mobile.py evaluate --run mobile_B --vectors fp32` (fp32 ONNX + fp32 vectors). Run C: `--run mobile_C`. Then `evaluate_mobile.py tune --write` and run D: `--run mobile_D`. Write A-D into `RESULTS_MOBILE.md`.
- [ ] **Step 6: gate.** D ≥ A − 0.02 → continue. Otherwise climb the ladder, re-exporting each time, and keep the smallest that passes: (1) fp32 ONNX + int8 vectors, (2) int8 ONNX + fp16 vectors (≈ 315 MB; then use `whisper tiny.en` or drop `golden/` to stay under 450 MB), (3) fp32 + fp16. Record the choice.
- [ ] **Step 7:** Re-run `export_android.py --steps config,manifest` (new calibrator). Commit.

### Task 7: Whisper model choice on real audio

**Files:** Create `asr_eval.py`, `app/test_audio/clips/clips.csv` (git-ignored folder). Modify `export_android.py` (step `whisper`), `RESULTS_MOBILE.md`.

**Interfaces — Produces:**
- Clip set: `clips.csv` with columns `file,label,kind` (`kind` ∈ `tts`, `recorded`, `negative`; `label` empty for negatives). 40 Marvel (20 TTS of dev queries via Windows SAPI + **20 recordings from Youssef**), 20 negatives (10 recorded non-Marvel, 5 music-only, 5 silence/room noise). All 16 kHz mono WAV, 15 s.
- `fetch_whisper(name: str, out_dir: Path) -> Path` downloads the official ggml file from the whisper.cpp model repo, verifies its SHA-256 against a table in the script, writes `asr/<name>.bin`.
- `python asr_eval.py --models tiny.en-q8_0 base.en-q8_0 small.en-q5_1` → runs each model through `pywhispercpp` (whisper.cpp bindings: same engine and decoding options as spec 5.2) on the first 5, 10 and 15 s of every clip, feeds the transcript to `MobileSearcher`, applies the `policy`, and prints per model: correct / wrong / no-match on Marvel clips, false accepts on negatives, mean seconds per window.

- [ ] **Step 1:** Build the clip set; ask Youssef for the recordings (the task can start with TTS + negatives).
- [ ] **Step 2:** Implement `asr_eval.py`; run it.
- [ ] **Step 3:** Choose the smallest model with ≥ 85 % correct on the 40 Marvel clips **and** ≤ 1 false accept on the 20 negatives (music-only clips must return `none`: Review Focus 2). Default expectation `base.en-q8_0`. Phone speed is confirmed in Task 12; note laptop time as a ratio only.
- [ ] **Step 4:** `export_android.py --steps whisper,manifest`. Record the table in `RESULTS_MOBILE.md`. Commit.

### Task 8: Golden files

**Files:** Modify `export_android.py` (step `golden`). Output to `android/app/src/parity/assets/golden/` and `android/app/src/test/resources/golden/`.

**Interfaces — Produces** (spec 9.2):
- `tokenizer.json`: 2,000 `{text, ids}` from HuggingFace `tokenizers` (dev queries clean + noisy, plus edge cases: `""`, apostrophes, digits, `S.H.I.E.L.D.`, curly quotes, accents, emoji, a 400-word string).
- `norm.json`: the same 2,000 strings → `bi.norm` tokens.
- `queries.json`: 500 dev queries (200 clean, 200 noisy, 100 negatives) each with `{query, vec8 (first 8 dims), dense_top10 [[id,score]], bm25_top10, fused20 [[id,score,sim]], features{12}, p, answer, top3, quote}` from `MobileSearcher`.
- `scoring.json`: 50 of those queries with the full dense top-100 and BM25 top-50 lists, so fusion/voting/features can be unit-tested on the JVM without models.

- [ ] **Step 1:** Implement and run `--steps golden`. Expected: four files, total < 6 MB.
- [ ] **Step 2:** `pytest tests -q` → all pass. Commit (golden files contain subtitle quotes → keep them git-ignored too; add `android/app/src/*/assets/golden/` and `android/app/src/test/resources/golden/` to `.gitignore`).

---

## Phase 2: Kotlin engine (parity with the simulator)

### Task 9: Assets, `norm`, WordPiece

**Files:** Create `data/Assets.kt`, `search/Norm.kt`, `search/WordPiece.kt`; tests `src/test/.../NormTest.kt`, `WordPieceTest.kt`, `src/androidTest/.../AssetsTest.kt`.

**Interfaces — Produces:**

```kotlin
object Norm { fun tokens(s: String): List<String> }          // lowercase; [^a-z0-9' ]+ → space; split on whitespace
class WordPiece(vocab: List<String>) { fun encode(text: String, maxLen: Int = 128): IntArray }  // [CLS]…[SEP], BERT uncased
class Assets(ctx: Context) {
    fun check(): String?                    // null = ok, else "missing or wrong size: <path>" (sizes vs manifest.json)
    fun map(path: String): ByteBuffer       // read-only mmap via AssetFileDescriptor, LITTLE_ENDIAN
    fun text(path: String): String
    fun copyOut(path: String): File         // for whisper.cpp, which needs a real file path
}
```

- [ ] **Step 1: failing JVM tests** — `NormTest.matchesGolden` and `WordPieceTest.matchesGolden` assert equality for all 2,000 entries (100 %, spec 5.3/5.6); `WordPieceTest.emptyStringIsClsSep` expects `[101, 102]`.
- [ ] **Step 2:** `.\gradlew.bat testDebugUnitTest` → FAIL. **Step 3:** Implement (lowercasing must use `Locale.ROOT`; accent stripping via `Normalizer.Form.NFD`). **Step 4:** PASS.
- [ ] **Step 5: failing device test** — `AssetsTest.checkOk`, and `AssetsTest.truncatedFileIsReported` (manifest fixture with a wrong size → `check()` returns a message naming the file; Review Focus 4). Implement `check()`/`map()`; if `openFd` fails (compressed asset), fall back to `copyOut` (spec risk "mmap of APK assets fails"). `.\gradlew.bat connectedParityAndroidTest` → PASS.
- [ ] **Step 6:** Commit.

### Task 10: Embedder, dense index, BM25

**Files:** Create `search/Embedder.kt`, `search/DenseIndex.kt`, `search/Bm25Index.kt`, `cpp/CMakeLists.txt`, `cpp/dense_search.cpp`, `cpp/jni_bridge.cpp`; test `src/androidTest/.../RetrievalParityTest.kt`.

**Interfaces — Produces:**

```kotlin
class Hits(val ids: IntArray, val scores: FloatArray)                    // best first
class Embedder(model: ByteBuffer, tok: WordPiece) : Closeable { fun embed(text: String): FloatArray }   // 384, L2-normalised
class DenseIndex(vectors: ByteBuffer, scales: FloatArray, val n: Int, val dim: Int) {
    fun top(q: FloatArray, k: Int): Hits                                 // (score desc, id asc)
    fun sims(q: FloatArray, ids: IntArray): FloatArray
    fun stats(h: Hits): Pair<Double, Double>                             // mean, population std of the top-100 scores
}
class Bm25Index(vocab: Map<String, Int>, offsets: ByteBuffer, postings: ByteBuffer, val n: Int) {
    fun top(query: String, k: Int): Hits                                 // zero-score chunks excluded; (score desc, id asc)
}
```

Native: `external fun nativeTop(vectors: ByteBuffer, n: Int, dim: Int, qs: FloatArray, k: Int, outIds: IntArray, outScores: FloatArray)`; 4 threads over row ranges, NEON on arm64, scalar on x86_64; every read bounds-checked against `vectors.capacity()`.

- [ ] **Step 1: failing device tests** over `golden/queries.json` (500 queries):

```kotlin
@Test fun embeddingMatches()  // |vec8 Δ| <= 2e-3 per dim for every query (cosine >= 0.999, spec 5.4)
@Test fun denseTop10Matches() // ids equal; a swap is allowed only where golden scores differ by < 1e-5
@Test fun bm25Top10Matches()  // same rule
@Test fun oovQueryGivesEmptyBm25()  // "zzzz qqqq" → ids.size == 0   (Review Focus 3)
@Test fun denseSearchUnder60ms()    // median of 20 runs, arm64 device only (spec 5.5)
```

- [ ] **Steps 2-4:** fail → implement (ONNX Runtime Android CPU EP, 4 intra-op threads; try the XNNPACK EP and keep it only if faster with parity intact) → pass on the phone. **Step 5:** Commit.

### Task 11: Fusion, voting, features, calibrator, quote → `Identifier`

**Files:** Create `search/Scoring.kt`, `search/ChunkStore.kt`, `search/Identifier.kt`, `search/Model.kt`; tests `src/test/.../ScoringTest.kt`, `src/androidTest/.../IdentifyParityTest.kt`.

**Interfaces — Produces:**

```kotlin
// Model.kt — mirrors the desktop /api/session JSON (spec 5.10); kotlinx.serialization
data class Candidate(val label: String, val title: String, val year: String, val episode: String,
                     val kind: String, val confidence: Double, val quote: String, val position: Double)
data class IdResult(val status: String, val confidence: Double?, val transcript: String, val candidates: List<Candidate>, val error: String? = null)
// ChunkStore.kt
class ChunkStore(meta: ByteBuffer, labels: String, text: ByteBuffer, textIndex: ByteBuffer) {
    fun labelId(cid: Int): Int; fun voteWeight(cid: Int): Float; fun kind(cid: Int): String
    fun position(cid: Int): Float; fun text(cid: Int): String; fun label(labelId: Int): LabelInfo }
// Scoring.kt — pure, no Android imports
fun lengthBucket(nWords: Int, cfg: SearchConfig): String                       // short <= 11, mid <= 25, else long
fun rrf(dense: IntArray, bm25: IntArray, rrfK: Int, k: Int): Pair<IntArray, DoubleArray>
fun vote(ids: IntArray, scores: DoubleArray, sims: DoubleArray, labelOf: (Int) -> Int, weightOf: (Int) -> Float, temperature: Double): Votes
fun features(query: String, votes: Votes, bestChunkText: String, denseMean: Double, denseStd: Double, bm25Top: Double, cfg: SearchConfig): Map<String, Double>
fun calibrate(f: Map<String, Double>, cal: Calibrator): Double
fun quoteAround(chunk: String, heard: String, words: Int = 26): String         // port of app.quote_around
// Identifier.kt
class Identifier(cfg: SearchConfig, emb: Embedder, dense: DenseIndex, bm25: Bm25Index, chunks: ChunkStore) {
    fun identify(text: String): IdResult }                                      // port of app.format_result on top of decide()
```

- [ ] **Step 1: failing JVM tests** on `golden/scoring.json`: fused top-20 ids equal; 12 features `|Δ| ≤ 1e-3`; `p` `|Δ| ≤ 1e-3`; `quoteAround` equal for all 50; plus `emptyQueryIsSilence` (`identify("")` path: status `silence`, no candidates) and `oneWordQueryHasZeroOverlap` (Review Focus 1).
- [ ] **Steps 2-4:** fail → implement (all voting/feature math in `Double`) → pass.
- [ ] **Step 5: device parity (S2)** — `IdentifyParityTest` over the 500 golden queries: top-1 identical ≥ 99.5 %, top-3 identical ≥ 98 %, answer (match vs no match) identical ≥ 99.5 %. Print the mismatches. PASS on the phone.
- [ ] **Step 6:** Commit. Record parity numbers in `RESULTS_MOBILE.md`.

---

## Phase 3: audio, UI, release

### Task 12: whisper.cpp, recorder, listening policy

**Files:** Add submodule `android/app/src/main/cpp/whisper` (pinned tag); modify `cpp/CMakeLists.txt`, `cpp/jni_bridge.cpp`; create `Asr.kt`, `audio/AudioSource.kt`, `ListenController.kt`; tests `src/test/.../PolicyTest.kt`, `src/androidTest/.../ClipTest.kt`.

**Interfaces — Produces:**

```kotlin
class Asr(modelFile: File, threads: Int = minOf(4, Runtime.getRuntime().availableProcessors())) : Closeable {
    fun transcribe(pcm: FloatArray): String }      // en, greedy, no timestamps, no_context; strips [..] and (..); RMS < 0.002 → ""
interface AudioSource { fun start(onBlock: (FloatArray) -> Unit); fun stop() }   // 100 ms blocks, 16 kHz mono float
class MicSource(ctx: Context) : AudioSource        // AudioRecord, VOICE_RECOGNITION then MIC
class FileSource(wav: File, realTime: Boolean) : AudioSource
data class SessionView(val id: String, val state: String, val window: Int, val maxWindows: Int,
                       val transcript: String, val level: Double, val result: IdResult?)
class ListenController(asr: Asr, id: Identifier, source: () -> AudioSource, policy: Policy, scope: CoroutineScope) {
    fun start(): String; fun view(id: String): SessionView?; fun cancel(id: String); fun cancelAll() }
fun shouldAnswer(window: Int, r: IdResult, p: Policy): Boolean   // pure; port of the condition in app.Session._run
```

States as on desktop: `listening`, `thinking`, `done`, `cancelled`. Recording never pauses while a window is processed; each window transcribes all audio heard so far.

- [ ] **Step 1: failing JVM tests** for `shouldAnswer`: with `early_accept = null`, window 1 + match p 0.99 → false; window 2 + match → true; window 2 + unsure → false; window 3 + anything → true. With `early_accept = 0.95`, window 1 + match p 0.96 → true.
- [ ] **Steps 2-3:** fail → implement policy → pass.
- [ ] **Step 4:** Build whisper.cpp through CMake (arm64: NEON + dotprod flags); `Asr` JNI. Device test `ClipTest` pushes the clip set (Task 7; `adb push` to the app's external files dir) through `ListenController` with `FileSource(realTime = false)` and writes `clips_report.json`: answer and per-stage milliseconds per clip.
- [ ] **Step 5: failing → passing device tests:** `musicOnlyClipIsNone` (Review Focus 2); `cancelMidWindowStopsSource` (state `cancelled`, `source.stop()` called once; Review Focus 5); `asrPlusSearchUnder2500ms` on a 10 s clip (S5). If S5 fails with the chosen model, switch to the next smaller one and redo Task 7 step 4.
- [ ] **Step 6:** Phone results must match `asr_eval.py` for ≥ 55 of 60 clips; record both columns in `RESULTS_MOBILE.md`. Commit.

### Task 13: UI in the WebView

**Files:** Create `app/static/api.js`, `Bridge.kt`; modify `app/static/index.html` (replace the five `fetch("/api/…")` calls at lines 179-230 with `Api.*`), `MainActivity.kt`, `android/app/build.gradle.kts` (copy `app/static/*` → `assets/web/` before `preBuild`).

**Interfaces — Produces:**
- `api.js`: `window.Api = { status(), listen(), session(id), cancel(id), identifyText(text) }`, each returning a Promise of the same JSON the desktop endpoints return. Uses `window.Shazam` when present, else `fetch`.
- `Bridge.kt`: `@JavascriptInterface fun status(): String`, `listen(): String`, `session(id: String): String`, `cancel(id: String): String`, `identifyText(text: String): String` (JSON strings). `listen()` returns `{"error":"mic_permission"}` when permission is missing.
- `MainActivity`: loads engine off the main thread (status stages `loading speech model`, `loading the Marvel index`, `ready`, `error`); requests `RECORD_AUDIO` on first tap; `onStop` → `cancelAll()`; back button cancels a running session; `FLAG_KEEP_SCREEN_ON` while listening; edge-to-edge with `env(safe-area-inset-*)` padding in the page; haptic tick on tap and on result.

- [ ] **Step 1:** Add `api.js`, switch `index.html` to it. Verify desktop first: `python app.py --browser --fake-mic app/test_audio/infinity_war.wav` → identifies as before.
- [ ] **Step 2:** Implement `Bridge` + `MainActivity`. Device UI test `UiStatesTest` (Espresso-Web): `identifyText("I can do this all day")` renders a result card with 3 candidates; `Assets.check()` failure renders the error state with the file name (Review Focus 4); denied permission renders "Microphone is off" with a button that opens app settings (Review Focus 5).
- [ ] **Step 3:** Manual check on the phone against a playing scene: listening → thinking → result. Commit.

### Task 14: Hardening, release build, final report

**Files:** Create `src/androidTest/.../PerfTest.kt`; modify `android/app/build.gradle.kts` (signing from `~/.android/marvel_shazam.properties`), `RESULTS_MOBILE.md`, `README.md` (short "Android" section), `HANDOFF.md`, `docs/ANDROID_SPEC.md` (status → implemented; apply the delta table).

- [ ] **Step 1:** `PerfTest`, 20 runs each on the phone: cold start to `ready` ≤ 8 s (S6); ASR at 5/10/15 s; embed; dense; BM25; decide; tap-to-answer ≤ 12 s (S4); peak PSS via `Debug.getPss()` ≤ 1.2 GB (S7). Fix what misses (first suspects: whisper threads, mmap vs copy, ORT session options).
- [ ] **Step 2:** Manual QA checklist, spec 9.5 (all ten items); record pass/fail.
- [ ] **Step 3:** Create the keystore `~/.android/marvel_shazam.jks` (Youssef types the password; it is never committed or echoed). `.\gradlew.bat assembleRelease`. Expected: signed `app-release.apk`, arm64 only, no `golden/`, size ≤ 450 MB (S8). Install; repeat the Task 13 manual check in **flight mode** (S9).
- [ ] **Step 4: test split, once (S3):** `python evaluate_mobile.py evaluate --split test --run mobile_E`. Record next to desktop v2 test (0.911).
- [ ] **Step 5:** Finish `RESULTS_MOBILE.md` (runs A-E, model choice, parity, 60-clip table, performance table, phone model). Update README/HANDOFF/spec.
- [ ] **Step 6:** `pytest tests -q`, `.\gradlew.bat testDebugUnitTest connectedParityAndroidTest` → all green. Commit, `git push -u origin feat/android-app`, `gh pr create` into `main`.

---

## Order and effort

| Phase | Tasks | Needs phone | Rough effort |
|---|---|---|---|
| 1. Accuracy in Python | 1-8 | no (emulator for Task 1) | 2-3 days, mostly re-embedding time |
| 2. Kotlin engine | 9-11 | yes | 3 days |
| 3. Audio, UI, release | 12-14 | yes | 3-4 days |

Task 6 is the go/no-go gate: if the mobile configuration cannot get within 0.02 of desktop, stop and rethink before writing Kotlin. The showcase plan (`2026-11-10-github-showcase.md`) can run in parallel with Phase 1; its phone visuals need Task 13.
