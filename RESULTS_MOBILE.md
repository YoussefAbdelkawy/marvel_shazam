# Mobile (Android) results

Catalog v2: 1,235 subtitle files, 410,786 chunks. Dev split unless stated. SCORE as in RESULTS.md.

## Accuracy

| run | engine | SCORE | note |
|---|---|---|---|
| desktop | full pipeline with reranker (`config.json`) | 0.919 | from README |
| A | desktop without reranker, recalibrated (`configs/mobile.json`) | **0.9042** | reference for the phone |

| B | phone pipeline, fp32 embedder + fp32 vectors | not run | diagnostic only; needed only if D had missed the gate |
| C | phone pipeline (`mobile_sim.py`): int8 embedder + int8 vectors, calibrator from A | 0.9058 | top-1 0.943, top-5 0.993, MRR 0.969 |
| **D** | as C, calibrator refitted on the phone pipeline (`evaluate_mobile.py tune --write`) | **0.9050** | top-1 0.943; thresholds short 0.251 / mid 0.157 / long 0.127 |

Target for the phone configuration (run D): at least A - 0.02 = **0.884**. **Passed** (D = 0.9050), so the
smallest configuration ships: int8 embedder + int8 vectors. The phone pipeline picks the same top-1 title
as the desktop pipeline on 99.7 % of 300 dev queries.

### Catalog v3 (2026-11-11): 31 mislabelled files removed

41 files labelled *Spider-Man (1978)* were checked: episodes 1-26 were really *Your Friendly Neighborhood
Spider-Man* and *Ultimate Spider-Man* (some exact copies), episodes 27-41 are the real Toei series and stay.
Five *Daredevil (2015)* files were copies of *Daredevil: Born Again* episodes. All 31 moved to `subs_wrong/`
(`missing_report.WRONG`; nothing deleted). Catalog: 1,201 files, 402,044 chunks.

The frozen dev set still asks 44 queries whose answer is one of the removed files; they can no longer be
answered. "Without the 44" leaves exactly those queries out of the same frozen set, so old and new runs compare.

| run | catalog | SCORE (frozen dev) | SCORE without the 44 | noisy top-1 | false accepts |
|---|---|---|---|---|---|
| desktop, reranker (`config.json`) | v2 | 0.9192 | 0.9289 | 0.943 | 0.028 |
| desktop, reranker (`config.json`) | **v3** | 0.9125 | **0.9357** | 0.950 | 0.028 |
| phone D (int8, calibrated on the simulator) | v2 | 0.9050 | 0.9076 | 0.923 | 0.030 |
| phone D | **v3** | 0.9067 | **0.9296** | 0.936 | 0.013 |

## Kotlin engine parity (emulator, x86_64)

`connectedParityAndroidTest` on the 500 golden queries from `mobile_sim.py` (catalog v3): top-1 500/500,
top-3 500/500, match/no-match status 500/500, dense and BM25 top-10 identical for all 500, embedding worst
difference 3e-8. JVM tests: WordPiece and `norm` equal the Python tokenizers on 2,000 strings; voting,
features and calibrator equal on the 50 scoring cases. Speed on a real arm64 phone is still to be measured.

## Embedding model on the phone

| variant | size | cosine vs PyTorch (500 dev queries, min / mean) |
|---|---|---|
| int8, default dynamic quantisation | 34 MB | 0.933 / 0.961 |
| **int8, per-channel (chosen)** | 34 MB | 0.990 / 0.995 |
| fp16 (fallback) | 67 MB | 1.000 / 1.000 |
| fp32 | 127 MB | 1.000 / 1.000 |

## Speech model (whisper.cpp)

`python asr_eval.py score`: the phone's listening loop (5 s windows, answer from window 2, at most 3) on
41 clips: 20 Windows-TTS dev quotes with background noise + 1 recorded playback (21 Marvel), and 20 negatives
(10 non-Marvel speech, 5 synthetic music, 5 room noise). Laptop time is a ratio only; phone speed is Task 12.

| model | size | Marvel correct | wrong | no match | false accepts (of 20) | s per 10 s window (laptop) |
|---|---|---|---|---|---|---|
| tiny.en-q8_0 | 44 MB | 18/21 | 3 | 0 | 1 | 0.26 |
| **base.en-q8_0 (chosen)** | 82 MB | **19/21 (90 %)** | 2 | 0 | **0** | 0.61 |
| small.en-q5_1 | 190 MB | 20/21 | 1 | 0 | 1 | 2.53 |

Gate: >= 85 % correct and <= 1 false accept. `base.en-q8_0` is the smallest model that passes both.

**Word floor (`policy.min_words = 5`).** On music and room noise every model invents a word or two ("you",
"the", "Bye!"), and the calibrator, fitted on queries of 10+ words, scored them as confident matches: before
the floor 8-10 of the 20 negatives were accepted. A transcript with fewer than 5 words is now never a match
(it shows as "unsure" and the app keeps listening). Real dialogue gave at least 14 words by window 2. Dev
SCORE is unaffected (every dev query has 10+ words).

Both base-model errors are a catalog problem, not the phone: the desktop pipeline gives the same answers.
The 41 files labelled "Spider Man (1978)" hold other series' subtitles (at least 6 are exact copies of
*Your Friendly Neighborhood Spider-Man* (2025), others match *Ultimate Spider-Man*).

Still to do: the 20 real Marvel playback recordings and 10 non-Marvel recordings (plan Task 7, step 1).

## Toolchain

AGP 9.0.1, Gradle 9.1.0, NDK 28.2.13676358, CMake 3.22.1, JDK 21 (Android Studio JBR).
