"""Replace the readable subtitle text in the APK with hashed word pairs.

The phone only needs a chunk's text for one feature, "overlap2" (share of the heard word pairs found in
the best chunk). That needs the set of word pairs, not the words, so we ship 32-bit FNV-1a hashes of
"w1 w2" (build_index.norm tokens), sorted as signed int32 per chunk:
    chunks/bigrams.i32         all hashes, chunk after chunk
    chunks/bigram_offsets.u32  n_chunks + 1 start offsets (in hashes)
text.bin / text_index.bin stay on disk for the Python tools; build.gradle.kts keeps them out of the APK
and they are not listed in manifest.json.

    python tools/export_bigrams.py [assets_dir]      # default android/app/src/main/assets
"""
import hashlib
import json
import sys
import zlib
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
META = np.dtype([("label", "<u2"), ("w", "<f4"), ("type", "u1"), ("pos", "<f2"), ("doc", "<u2"),
                 ("start", "<i4"), ("n", "<u2")])
TEXT_INDEX = np.dtype([("off", "<i8"), ("clen", "<i4"), ("raw", "<i4")])
_NOT_WORD = None


def norm(s):
    import re
    global _NOT_WORD
    _NOT_WORD = _NOT_WORD or re.compile(r"[^a-z0-9' ]+")
    return _NOT_WORD.sub(" ", s.lower()).split()


def pair_hash(a: str, b: str) -> int:
    h = 0x811C9DC5
    for c in (a + " " + b).encode("utf-8"):
        h = ((h ^ c) * 16777619) & 0xFFFFFFFF
    return h - (1 << 32) if h >= (1 << 31) else h       # as signed int32


_CACHE: dict = {}


def chunk_bigrams(text: str) -> np.ndarray:
    w = norm(text)
    hs = []
    for a, b in zip(w, w[1:]):
        k = (a, b)
        h = _CACHE.get(k)
        if h is None:
            h = _CACHE[k] = pair_hash(a, b)
        hs.append(h)
    return np.unique(np.array(hs, dtype=np.int32))


def write(chunk_texts, out_chunks: Path):
    parts, offsets = [], [0]
    for t in chunk_texts:
        h = chunk_bigrams(t)
        parts.append(h)
        offsets.append(offsets[-1] + len(h))
    np.concatenate(parts).astype("<i4").tofile(out_chunks / "bigrams.i32")
    np.array(offsets, "<u4").tofile(out_chunks / "bigram_offsets.u32")


def texts_from_assets(chunks: Path):
    meta = np.fromfile(chunks / "meta.bin", META)
    idx = np.fromfile(chunks / "text_index.bin", TEXT_INDEX)
    blob = (chunks / "text.bin").read_bytes()
    cache = {}
    for r in meta:
        d = int(r["doc"])
        if d not in cache:
            cache.clear()
            off, clen, raw = idx[d]
            cache[d] = zlib.decompress(blob[off:off + clen], -15).decode("utf-8").split(" ")
        s = int(r["start"])
        yield " ".join(cache[d][s:s + int(r["n"])])


def entry(p: Path):
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    return {"size": p.stat().st_size, "sha256": h}


def main():
    assets = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "android/app/src/main/assets"
    chunks = assets / "chunks"
    write(texts_from_assets(chunks), chunks)
    m = json.loads((assets / "manifest.json").read_text())
    for name in ("text.bin", "text_index.bin"):
        m["files"].pop(f"chunks/{name}", None)
    for name in ("bigrams.i32", "bigram_offsets.u32"):
        m["files"][f"chunks/{name}"] = entry(chunks / name)
    m["files"] = dict(sorted(m["files"].items()))
    m["total_bytes"] = sum(f["size"] for f in m["files"].values())
    (assets / "manifest.json").write_text(json.dumps(m, indent=1))
    n = len(np.fromfile(chunks / "bigram_offsets.u32", "<u4")) - 1
    print(f"{n} chunks, bigrams {(chunks / 'bigrams.i32').stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
