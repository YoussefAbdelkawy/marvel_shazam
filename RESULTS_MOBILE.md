# Mobile (Android) results

Catalog v2: 1,235 subtitle files, 410,786 chunks. Dev split unless stated. SCORE as in RESULTS.md.

## Accuracy

| run | engine | SCORE | note |
|---|---|---|---|
| desktop | full pipeline with reranker (`config.json`) | 0.919 | from README |
| A | desktop without reranker, recalibrated (`configs/mobile.json`) | **0.9042** | reference for the phone |

Target for the phone configuration (run D): at least A - 0.02 = **0.884**.

## Embedding model on the phone

| variant | size | cosine vs PyTorch (500 dev queries, min / mean) |
|---|---|---|
| int8, default dynamic quantisation | 34 MB | 0.933 / 0.961 |
| **int8, per-channel (chosen)** | 34 MB | 0.990 / 0.995 |
| fp16 (fallback) | 67 MB | 1.000 / 1.000 |
| fp32 | 127 MB | 1.000 / 1.000 |

## Toolchain

AGP 9.0.1, Gradle 9.1.0, NDK 28.2.13676358, CMake 3.22.1, JDK 21 (Android Studio JBR).
