"""
export_android.py  -  write everything the Android app ships: models, index, config, manifest

    python export_android.py --config configs/mobile.json                 # all steps
    python export_android.py --config configs/mobile.json --steps onnx,vectors,bm25

Output goes to android/app/src/main/assets/ (git-ignored: it contains subtitle text).
mobile_sim.py reads exactly these files, so the accuracy measured in Python is the accuracy
of what the phone gets. All multi-byte numbers are little-endian. See docs/ANDROID_SPEC.md.
"""
import argparse, json, time
from pathlib import Path

import numpy as np

import build_index as bi

ROOT = Path(__file__).resolve().parent
ASSETS = ROOT / "android" / "app" / "src" / "main" / "assets"
MAX_TOKENS = 128          # queries and 30/60-word chunks fit; longer text is truncated
STEPS = ["onnx", "vectors", "bm25", "chunks", "config", "whisper", "golden", "manifest"]


# ------------------------------------------------------------------ embedding model
def export_onnx(model_dir, out_dir, int8=True):
    """Fine-tuned bge-small -> embed/model.fp32.onnx (+ model.int8.onnx) + vocab.txt.
    The graph outputs the CLS vector; L2 normalisation is done by the caller."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    src = ROOT / model_dir
    out = Path(out_dir) / "embed"
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(str(src))
    vocab = sorted(tok.get_vocab().items(), key=lambda kv: kv[1])
    (out / "vocab.txt").write_text("\n".join(t for t, _ in vocab), encoding="utf-8", newline="\n")

    class Cls(torch.nn.Module):
        def __init__(self, bert):
            super().__init__()
            self.bert = bert

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.bert(input_ids=input_ids, attention_mask=attention_mask,
                             token_type_ids=token_type_ids).last_hidden_state[:, 0]

    model = Cls(AutoModel.from_pretrained(str(src)).eval())
    enc = tok(["hello there", "general kenobi you are a bold one"], padding=True, return_tensors="pt")
    fp32 = out / "model.fp32.onnx"
    axes = {0: "batch", 1: "seq"}
    with torch.no_grad():
        torch.onnx.export(
            model, (enc["input_ids"], enc["attention_mask"], enc["token_type_ids"]), str(fp32),
            input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["cls"],
            dynamic_axes={"input_ids": axes, "attention_mask": axes, "token_type_ids": axes,
                          "cls": {0: "batch"}},
            opset_version=17, dynamo=False)
    if not int8:
        return fp32
    from onnxruntime.quantization import QuantType, quantize_dynamic
    q = out / "model.int8.onnx"
    # per_channel matters: cosine vs PyTorch is 0.990 min with it, 0.933 without (500 dev queries)
    quantize_dynamic(str(fp32), str(q), weight_type=QuantType.QInt8, per_channel=True)
    return q


class OnnxEmbedder:
    """Runs an exported model the way the phone does: WordPiece from vocab.txt, CLS, L2-normalise."""

    def __init__(self, model_path, vocab_dir, threads=4):
        import onnxruntime as ort
        from tokenizers import BertWordPieceTokenizer
        self.tok = BertWordPieceTokenizer(str(Path(vocab_dir) / "vocab.txt"), lowercase=True)
        self.tok.enable_truncation(MAX_TOKENS)
        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])

    def encode(self, texts, batch_size=64):
        out = np.zeros((len(texts), 384), np.float32)
        order = np.argsort([len(t) for t in texts], kind="stable")     # similar lengths together
        for a in range(0, len(texts), batch_size):
            idx = order[a:a + batch_size]
            encs = self.tok.encode_batch([texts[i] for i in idx])
            width = max(len(e.ids) for e in encs)
            ids = np.zeros((len(encs), width), np.int64)
            mask = np.zeros_like(ids)
            for r, e in enumerate(encs):
                ids[r, :len(e.ids)] = e.ids
                mask[r, :len(e.ids)] = 1
            cls = self.sess.run(None, {"input_ids": ids, "attention_mask": mask,
                                       "token_type_ids": np.zeros_like(ids)})[0]
            out[idx] = cls
        return bi.normalize(out)


# ------------------------------------------------------------------ dense vectors
def embed_chunks(df, emb, cache_dir, batch_size=64, save_every=20000):
    """Embeds every chunk with the phone's model. Cached per text_hash and saved as it goes,
    so an interrupted run (about an hour on the laptop) continues where it stopped."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    vec_p, key_p = cache_dir / "vectors.npy", cache_dir / "keys.npy"
    if vec_p.exists():
        vecs, keys = np.load(vec_p), np.load(key_p, allow_pickle=False).astype(str)
    else:
        vecs, keys = np.zeros((0, 384), np.float32), np.array([], dtype=str)
    pos = {k: i for i, k in enumerate(keys)}
    text_of = dict(zip(df["text_hash"], df["text"]))
    todo = sorted(set(text_of) - pos.keys())
    print(f"vectors: {len(pos)} cached, {len(todo)} to embed", flush=True)
    t0 = time.time()
    for a in range(0, len(todo), save_every):
        part = todo[a:a + save_every]
        vecs = np.vstack([vecs, emb.encode([text_of[h] for h in part], batch_size)])
        keys = np.concatenate([keys, np.array(part)])
        np.save(vec_p, vecs)
        np.save(key_p, keys)
        done = a + len(part)
        print(f"  {done}/{len(todo)}  {time.time() - t0:.0f}s  "
              f"(about {(time.time() - t0) / done * (len(todo) - done) / 60:.0f} min left)", flush=True)
    pos = {k: i for i, k in enumerate(keys)}
    return bi.normalize(vecs[[pos[h] for h in df["text_hash"]]])


def quantize_vectors(v):
    """float32 [N, D] -> (int8 [N, D], float32 scales [D]); v[i, d] is about q[i, d] * scales[d]."""
    scales = (np.abs(v).max(0) / 127.0).astype(np.float32)
    scales[scales == 0] = 1.0
    q = np.clip(np.rint(v / scales), -127, 127).astype(np.int8)
    return q, scales


def export_vectors(v, out_dir):
    out = Path(out_dir) / "dense"
    out.mkdir(parents=True, exist_ok=True)
    q, scales = quantize_vectors(v)
    q.tofile(out / "vectors.i8")
    scales.astype("<f4").tofile(out / "scales.f32")
    return q, scales


# ------------------------------------------------------------------ BM25
POSTING = np.dtype([("id", "<u4"), ("w", "<f2")])       # 6 bytes, sorted by chunk id within a term


def export_bm25(texts, s, out_dir):
    """The desktop BM25Index, stored per term as (chunk_id, weight) postings. The weight already
    holds idf, tf saturation and length normalisation; it is rounded to float16 here, once."""
    out = Path(out_dir) / "bm25"
    out.mkdir(parents=True, exist_ok=True)
    bm = bi.BM25Index(texts, s["bm25_k1"], s["bm25_b"], s["bm25_epsilon"])
    w = bm.weights_t.tocsr()                             # terms x chunks
    w.sort_indices()
    rec = np.zeros(w.nnz, POSTING)
    rec["id"], rec["w"] = w.indices, w.data
    rec.tofile(out / "postings.bin")
    w.indptr.astype("<u4").tofile(out / "offsets.u32")
    vocab = {t: int(i) for t, i in bm.vec.vocabulary_.items()}
    (out / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False), encoding="utf-8")
    return {"terms": len(vocab), "postings": int(w.nnz)}


# ------------------------------------------------------------------ chunk metadata + text
META = np.dtype([("label", "<u2"), ("w", "<f4"), ("type", "u1"), ("pos", "<f2"),
                 ("doc", "<u2"), ("start", "<u4"), ("n", "<u2")])            # 17 bytes
TEXT_INDEX = np.dtype([("offset", "<u8"), ("clen", "<u4"), ("rawlen", "<u4")])


def chunk_spans(doc, cfg):
    """(start, end) word spans of one document, in the order build_index.make_chunks emits rows."""
    words = doc["text"].split()
    seen, spans = set(), []
    for size, stride in cfg["scales"]:
        for a, b in bi.chunk_words(words, size, stride, cfg["min_chunk_words"]):
            key = " ".join(bi.norm(" ".join(words[a:b])))
            if key not in seen:
                seen.add(key)
                spans.append((a, b))
    return words, spans


def export_chunks(df, docs, cfg, out_dir):
    """meta.bin (one 17-byte record per chunk), labels.json, and each document's words stored
    once (text.bin, raw DEFLATE per document). A chunk's text is words[start : start + n]."""
    import zlib
    from app import split_label
    out = Path(out_dir) / "chunks"
    out.mkdir(parents=True, exist_ok=True)
    stale = SystemExit("subtitle files no longer match the index: rebuild it first "
                       "(python build_index.py build), then export again")
    meta = np.zeros(len(df), META)
    texts, files = df["text"].to_numpy(), df["source_file"].to_numpy()
    blobs, index, row, doc_id = [], [], 0, 0
    for d in docs:
        words, spans = chunk_spans(d, cfg)
        if not spans:
            continue
        for a, b in spans:
            if row >= len(df) or files[row] != d["source_file"] or texts[row] != " ".join(words[a:b]):
                raise stale
            meta["doc"][row], meta["start"][row], meta["n"][row] = doc_id, a, b - a
            row += 1
        raw = " ".join(words).encode("utf-8")
        z = zlib.compressobj(9, zlib.DEFLATED, -15)
        blob = z.compress(raw) + z.flush()
        index.append((sum(map(len, blobs)), len(blob), len(raw)))
        blobs.append(blob)
        doc_id += 1
    if row != len(df):
        raise stale
    labels = [bi.title_label(t, s, e) for t, s, e in zip(df["title"], df["season"], df["episode"])]
    ids, infos = {}, []
    for lab, kind in zip(labels, df["type"]):
        if lab not in ids:
            ids[lab] = len(ids)
            infos.append({**split_label(lab), "label": lab, "kind": kind})
    meta["label"] = [ids[lab] for lab in labels]
    meta["w"] = df["vote_weight"].to_numpy()
    meta["type"] = (df["type"] != "movie").to_numpy()
    meta["pos"] = df["position"].to_numpy()
    meta.tofile(out / "meta.bin")
    (out / "labels.json").write_text(json.dumps(infos, ensure_ascii=False), encoding="utf-8")
    (out / "text.bin").write_bytes(b"".join(blobs))
    np.array(index, TEXT_INDEX).tofile(out / "text_index.bin")
    return {"chunks": len(df), "labels": len(infos), "docs": doc_id}


# ------------------------------------------------------------------ config + manifest
def write_search_config(cfg, out_dir, n_chunks):
    s = cfg["search"]
    sc = {"n_chunks": int(n_chunks), "dim": 384, "max_tokens": MAX_TOKENS,
          "k": s["k"], "dense_depth": s["dense_depth"], "bm25_depth": s["bm25_depth"],
          "dense_stats_depth": 100, "rrf_k": s["rrf_k"], "scoring": s["scoring"],
          "temperature": s["temperature"], "calibrator": s["calibrator"],
          "threshold": s["threshold"], "threshold_by_length": s["threshold_by_length"],
          "buckets": {name: n for n, name in bi.LENGTH_BUCKETS[:2]}, "policy": cfg["policy"]}
    (Path(out_dir) / "search_config.json").write_text(json.dumps(sc, indent=1, default=float))
    return sc


def write_manifest(out_dir, n_chunks, max_bytes=430_000_000):
    """Size + SHA-256 of every exported file. web/ (the UI) and golden/ are not part of it."""
    import hashlib, subprocess
    out = Path(out_dir)
    files = {}
    for p in sorted(out.rglob("*")):
        rel = p.relative_to(out).as_posix()
        if p.is_file() and rel != "manifest.json" and rel.split("/")[0] not in ("web", "golden"):
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for block in iter(lambda: f.read(1 << 22), b""):
                    h.update(block)
            files[rel] = {"size": p.stat().st_size, "sha256": h.hexdigest()}
    total = sum(f["size"] for f in files.values())
    if total > max_bytes:
        raise SystemExit(f"export too large: {total / 1e6:.0f} MB > {max_bytes / 1e6:.0f} MB")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()
    m = {"git_commit": commit, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
         "n_chunks": int(n_chunks), "total_bytes": total, "files": files}
    (out / "manifest.json").write_text(json.dumps(m, indent=1))
    return m


# ------------------------------------------------------------------ main
def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "configs" / "mobile.json"))
    ap.add_argument("--out", default=str(ASSETS))
    ap.add_argument("--steps", default=",".join(STEPS))
    ap.add_argument("--embedder", default="model.int8.onnx",
                    help="file in embed/ used for the index and on the phone (fallback: model.fp32.onnx)")
    a = ap.parse_args()
    cfg = bi.load_config(a.config)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    steps = a.steps.split(",")
    df = pd.read_parquet(bi.index_dir(cfg) / "chunks.parquet")
    print(f"index: {len(df)} chunks from {df['source_file'].nunique()} files")
    if "onnx" in steps:
        p = export_onnx(cfg["model"], out)
        print(f"onnx: {p.name}  {p.stat().st_size / 1e6:.1f} MB")
    if "vectors" in steps:
        emb = OnnxEmbedder(out / "embed" / a.embedder, out / "embed")
        cache = ROOT / cfg["work_dir"] / "embeddings" / f"mobile-{Path(a.embedder).stem}"
        v = embed_chunks(df, emb, cache)
        export_vectors(v, out)
        np.save(cache / "aligned.fp32.npy", v)            # run B (unquantised vectors) reads this
        print(f"vectors: {v.shape} -> dense/vectors.i8  {v.size / 1e6:.0f} MB")
    if "bm25" in steps:
        info = export_bm25(df["text"].tolist(), cfg["search"], out)
        print(f"bm25: {info}  {(out / 'bm25' / 'postings.bin').stat().st_size / 1e6:.0f} MB")
    if "chunks" in steps:
        docs, _, _ = bi.load_docs(cfg, verbose=False)
        excl = set(cfg.get("exclude_files") or [])
        info = export_chunks(df, [d for d in docs if d["source_file"] not in excl], cfg, out)
        print(f"chunks: {info}")
    if "config" in steps:
        write_search_config(cfg, out, len(df))
        print("config: search_config.json")
    if "manifest" in steps:
        m = write_manifest(out, len(df))
        print(f"manifest: {len(m['files'])} files, {m['total_bytes'] / 1e6:.0f} MB")


if __name__ == "__main__":
    main()
