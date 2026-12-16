"""
mobile_sim.py  -  the phone's search pipeline in numpy, reading only the exported asset files

Nothing here touches chunks.parquet, FAISS or PyTorch: if a number comes out of this module, the
Android app can produce the same number from the same files. The Kotlin code is a port of this
file, and the golden files that check the port are written from it.
"""
import json, zlib
from pathlib import Path

import numpy as np

import build_index as bi
from export_android import ASSETS, META, POSTING, TEXT_INDEX


class AssetReader:
    """Memory-maps the exported files. Each part is opened on first use."""

    def __init__(self, assets=ASSETS, n_chunks=None):
        self.dir = Path(assets)
        cfg_p = self.dir / "search_config.json"
        self.cfg = json.loads(cfg_p.read_text()) if cfg_p.exists() else {}
        self.n = int(n_chunks if n_chunks is not None else self.cfg["n_chunks"])
        self._cache, self._docs = {}, {}

    def _get(self, name, make):
        if name not in self._cache:
            self._cache[name] = make()
        return self._cache[name]

    # ---- BM25
    @property
    def vocab(self):
        return self._get("vocab", lambda: json.loads(
            (self.dir / "bm25" / "vocab.json").read_text(encoding="utf-8")))

    @property
    def offsets(self):
        return self._get("offsets", lambda: np.fromfile(self.dir / "bm25" / "offsets.u32", "<u4"))

    @property
    def postings(self):
        return self._get("postings", lambda: np.memmap(self.dir / "bm25" / "postings.bin", POSTING, "r"))

    def bm25_scores(self, query):
        """float32 score of every chunk: sum over query words of (times in query) x weight."""
        acc = np.zeros(self.n, np.float32)
        counts = {}
        for w in bi.norm(query):
            counts[w] = counts.get(w, 0) + 1
        for w in sorted(counts):                       # fixed order: float sums are reproducible
            t = self.vocab.get(w)
            if t is not None:
                p = self.postings[self.offsets[t]:self.offsets[t + 1]]
                acc[p["id"]] += np.float32(counts[w]) * p["w"].astype(np.float32)
        return acc

    # ---- chunks
    @property
    def meta(self):
        return self._get("meta", lambda: np.fromfile(self.dir / "chunks" / "meta.bin", META))

    @property
    def labels(self):
        return self._get("labels", lambda: json.loads(
            (self.dir / "chunks" / "labels.json").read_text(encoding="utf-8")))

    def label(self, cid):
        return self.labels[int(self.meta["label"][cid])]["label"]

    def _doc_words(self, doc):
        if doc not in self._docs:
            idx = self._get("tindex", lambda: np.fromfile(self.dir / "chunks" / "text_index.bin", TEXT_INDEX))
            blob = self._get("text", lambda: np.memmap(self.dir / "chunks" / "text.bin", np.uint8, "r"))
            o, n = int(idx["offset"][doc]), int(idx["clen"][doc])
            self._docs[doc] = zlib.decompress(bytes(blob[o:o + n]), -15).decode("utf-8").split(" ")
        return self._docs[doc]

    def chunk_text(self, cid):
        m = self.meta[cid]
        return " ".join(self._doc_words(int(m["doc"]))[int(m["start"]):int(m["start"]) + int(m["n"])])


# ------------------------------------------------------------------ ranking rules (ported 1:1 to Kotlin)
def top_ids(scores, k, positive_only=False):
    """Ids of the k best scores: higher score first, lower chunk id first on equal scores."""
    scores = np.asarray(scores)
    ids = np.flatnonzero(scores > 0) if positive_only else np.arange(len(scores))
    if len(ids) > k:                                    # cut first, but keep everything tied at the cut
        kth = np.partition(scores[ids], len(ids) - k)[len(ids) - k]
        ids = ids[scores[ids] >= kth]
    order = np.lexsort((ids, -scores[ids].astype(np.float64)))
    return ids[order][:k].astype(np.int64)


def rrf(dense_ids, bm25_ids, rrf_k, k):
    """Reciprocal Rank Fusion of two best-first id lists -> (ids, fused scores), best first."""
    fused = {}
    for ranked in (dense_ids, bm25_ids):
        for r, i in enumerate(ranked):
            fused[int(i)] = fused.get(int(i), 0.0) + 1.0 / (rrf_k + r + 1)
    order = sorted(fused, key=lambda i: (-fused[i], i))[:k]
    return np.array(order, dtype=np.int64), np.array([fused[i] for i in order])


# ------------------------------------------------------------------ the searcher
class MobileSearcher:
    """Same interface as build_index.Searcher (candidates / decide / search_batch), so the frozen
    evaluate.py and tune.py can run on it. vectors="int8" is what ships; "fp32" (unquantised
    vectors + fp32 model) exists only to measure what quantisation costs."""

    STATS_DEPTH = 100                                   # dense scores used for sim_gap / sim_z

    def __init__(self, cfg, assets=ASSETS, vectors="int8"):
        from export_android import OnnxEmbedder
        self.cfg, self.s = cfg, cfg["search"]
        self.r = AssetReader(assets)
        n = self.r.n
        model = "model.int8.onnx" if vectors == "int8" else "model.fp32.onnx"
        self.embedder = OnnxEmbedder(Path(assets) / "embed" / model, Path(assets) / "embed")
        if vectors == "int8":
            q = np.memmap(Path(assets) / "dense" / "vectors.i8", np.int8, "r").reshape(n, -1)
            self.scales = np.fromfile(Path(assets) / "dense" / "scales.f32", "<f4")
            self.vecs = q.astype(np.float32)            # int8 values; scores use q . (query * scales)
        else:
            cache = bi.ROOT / cfg["work_dir"] / "embeddings" / f"mobile-{Path(model).stem}"
            self.vecs, self.scales = np.load(cache / "aligned.fp32.npy"), np.ones(384, np.float32)
        self.labels = np.array([self.r.labels[i]["label"] for i in self.r.meta["label"]])
        self.weights = self.r.meta["w"].astype(np.float64)

    def candidates(self, queries, franchise=None):
        s, queries, out = self.s, list(queries), []
        live = [i for i, t in enumerate(queries) if bi.norm(t)]          # nothing heard -> no search
        qv = self.embedder.encode([queries[i] for i in live]) if live else np.zeros((0, 384), "f4")
        row = {i: r for r, i in enumerate(live)}
        for a in range(0, len(live), 32):
            block = live[a:a + 32]
            scores = self.vecs @ (qv[[row[i] for i in block]] * self.scales).T      # [N, block]
            for col, i in enumerate(block):
                out.append((i, self._one(queries[i], scores[:, col])))
        empty = lambda t: {"query": t, "cid": np.zeros(0, np.int64), "score": np.zeros(0),
                           "sim": np.zeros(0), "dense_top": 0.0, "dense_mean": 0.0,
                           "dense_std": 0.0, "bm25_top": 0.0}
        done = dict(out)
        return [done.get(i) or empty(t) for i, t in enumerate(queries)]

    def _one(self, query, dense):
        s = self.s
        d_ids = top_ids(dense, max(self.STATS_DEPTH, s["dense_depth"]))
        d_sims = dense[d_ids].astype(np.float64)
        bm = self.r.bm25_scores(query)
        b_ids = top_ids(bm, s["bm25_depth"], positive_only=True)
        cid, fused = rrf(d_ids[:s["dense_depth"]], b_ids, s["rrf_k"], s["k"])
        return {"query": query, "cid": cid, "score": fused, "sim": dense[cid].astype(np.float64),
                "dense_top": float(d_sims[0]), "dense_mean": float(d_sims.mean()),
                "dense_std": float(d_sims.std()),
                "bm25_top": float(bm[b_ids[0]]) if len(b_ids) else 0.0}

    def trace(self, query):
        """Everything the phone computes for one query, step by step (for the golden files)."""
        qv = self.embedder.encode([query])[0]
        dense = self.vecs @ (qv * self.scales)
        d_ids = top_ids(dense, max(self.STATS_DEPTH, self.s["dense_depth"]))
        bm = self.r.bm25_scores(query)
        b_ids = top_ids(bm, self.s["bm25_depth"], positive_only=True)
        cand = self._one(query, dense)
        return {"vec": qv, "dense_ids": d_ids, "dense_scores": dense[d_ids], "bm25_ids": b_ids,
                "bm25_scores": bm[b_ids], "cand": cand, "decision": self.decide([cand])[0],
                "shown": self.identify(query)}

    def features(self, cand, ranking, best, best_sim, votes_total):
        """build_index.Searcher.features, with the chunk text read from the exported files."""
        top = ranking[0][0]
        qw = bi.norm(cand["query"])
        best_text = bi.norm(self.r.chunk_text(best[top][1]))
        bigrams = lambda w: {(a, b) for a, b in zip(w, w[1:])}
        qb = bigrams(qw)
        bucket = bi.length_bucket(len(qw))
        return {"share": ranking[0][1] / votes_total if votes_total > 0 else 0.0,
                "margin": ((ranking[0][1] - (ranking[1][1] if len(ranking) > 1 else 0.0))
                           / votes_total if votes_total > 0 else 0.0),
                "n_titles": len(ranking) / max(len(cand["cid"]), 1),
                "top_score": best[top][0],
                "top_sim": best_sim[top],
                "sim_gap": best_sim[top] - cand["dense_mean"],
                "sim_z": (best_sim[top] - cand["dense_mean"]) / (cand["dense_std"] + 1e-6),
                "overlap2": len(qb & bigrams(best_text)) / max(len(qb), 1),
                "log_words": float(np.log(max(len(qw), 1))),
                "len_short": float(bucket == "short"),
                "len_mid": float(bucket == "mid"),
                "bm25_per_word": cand["bm25_top"] / max(len(qw), 1)}

    # voting, calibration and thresholds are the desktop code itself, not a copy
    decide = bi.Searcher.decide
    calibrated = staticmethod(bi.Searcher.calibrated)

    def search_batch(self, queries, franchise=None):
        return self.decide(self.candidates(queries, franchise))

    def identify(self, text, none_below=None, min_words=None):
        """What the app shows for one transcript: app.format_result, read from the exported files.
        Fewer than min_words words is never a match: Whisper invents a word or two ("you", "Bye!")
        on music and noise, and the calibrator was only fitted on queries of 10+ words."""
        from app import quote_around
        words = bi.norm(text)
        if not words:
            return {"status": "silence", "transcript": text.strip(), "candidates": []}
        r = self.search_batch([text])[0]
        policy = self.cfg.get("policy", {})
        if none_below is None:
            none_below = policy.get("none_below", 0.05)
        if min_words is None:
            min_words = policy.get("min_words", 0)
        p = float(np.clip(r["confidence"], 0, 1))
        if r["answer"] == bi.NO_MATCH and p < none_below:
            return {"status": "none", "transcript": text, "confidence": p, "candidates": []}
        top = r["ranking"][:3]
        first = top[0][1] or 1.0
        cands = []
        for label, vote in top:
            cid = r["best"][label][1]
            info = self.r.labels[int(self.r.meta["label"][cid])]
            cands.append({**info, "confidence": round(p * vote / first, 4),
                          "quote": quote_around(self.r.chunk_text(cid), text),
                          "position": round(float(self.r.meta["pos"][cid]), 4)})
        status = "match" if r["answer"] != bi.NO_MATCH and len(words) >= min_words else "unsure"
        return {"status": status, "transcript": text, "confidence": p, "candidates": cands}


def should_answer(window, res, policy):
    """Listening policy (app.Session._run): answer now, or keep listening for another window?"""
    is_match = res.get("status") == "match"
    early = policy.get("early_accept")
    if window >= policy["max_windows"]:
        return True
    if is_match and window >= policy["decide_at"]:
        return True
    return bool(is_match and early is not None and res.get("confidence", 0.0) >= early)
