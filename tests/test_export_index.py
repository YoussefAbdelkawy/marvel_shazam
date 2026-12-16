"""Dense vectors, BM25 postings, chunk metadata/text, config and manifest: written by
export_android, read back with mobile_sim.AssetReader (the same reader the simulator uses)."""
import hashlib, json

import numpy as np
import pytest

import build_index as bi
from conftest import ROOT

S = {"bm25_k1": 1.5, "bm25_b": 0.75, "bm25_epsilon": 0.25}
TEXTS = ["i am iron man", "i can do this all day", "we are groot", "iron man and groot",
         "avengers assemble", "wakanda forever", "i love you three thousand", "hulk smash"]


# ---------------------------------------------------------------- dense
def test_quantize_roundtrip_scores():
    from export_android import quantize_vectors
    rng = np.random.default_rng(0)
    v = bi.normalize(rng.normal(size=(1000, 384)).astype("f4"))
    q, s = quantize_vectors(v)
    assert q.dtype == np.int8 and q.shape == v.shape and s.shape == (384,) and s.dtype == np.float32
    exact = v @ v[0]
    approx = q.astype("f4") @ (v[0] * s)                      # spec 5.5 formula
    assert np.abs(exact - approx).max() < 0.01
    assert len(set(np.argsort(-exact)[:10]) & set(np.argsort(-approx)[:10])) >= 9


def test_quantize_handles_all_zero_dimension():
    from export_android import quantize_vectors
    v = np.zeros((4, 384), "f4"); v[:, 0] = 1.0
    q, s = quantize_vectors(v)
    assert np.isfinite(s).all() and (q[:, 1:] == 0).all() and (q[:, 0] == 127).all()


# ---------------------------------------------------------------- bm25
def test_bm25_postings_reproduce_scores(tmp_path):
    from export_android import export_bm25
    from mobile_sim import AssetReader
    info = export_bm25(TEXTS, S, tmp_path)
    want = bi.BM25Index(TEXTS).scores(["iron man groot"]).toarray()[0]
    got = AssetReader(tmp_path, n_chunks=len(TEXTS)).bm25_scores("iron man groot")
    assert info["terms"] == len(json.loads((tmp_path / "bm25" / "vocab.json").read_text()))
    assert np.allclose(want, got, atol=2e-3)                  # float16 rounding only
    assert (got > 0).sum() == 3


def test_bm25_repeated_query_word_counts_twice(tmp_path):
    from export_android import export_bm25
    from mobile_sim import AssetReader
    export_bm25(TEXTS, S, tmp_path)
    r = AssetReader(tmp_path, n_chunks=len(TEXTS))
    assert np.allclose(r.bm25_scores("groot groot"), 2 * r.bm25_scores("groot"), atol=1e-6)


def test_bm25_unknown_words_give_all_zero(tmp_path):
    from export_android import export_bm25
    from mobile_sim import AssetReader
    export_bm25(TEXTS, S, tmp_path)
    assert not AssetReader(tmp_path, n_chunks=len(TEXTS)).bm25_scores("zzzz qqqq").any()


# ---------------------------------------------------------------- chunks
CFG = {"scales": [[30, 15], [60, 30]], "min_chunk_words": 12, "shingle_words": 5}


def _docs():
    rng = np.random.default_rng(1)
    words = [f"w{i}" for i in range(400)]
    mk = lambda n: " ".join(rng.choice(words, n))
    base = {"franchise": "marvel", "file_hash": "x"}
    return [
        {**base, "title_key": "movie__a_2001", "title": "A (2001)", "type": "movie",
         "season": np.nan, "episode": np.nan, "source_file": "movie__a_2001.txt", "text": mk(500)},
        {**base, "title_key": "show__b_2002", "title": "B (2002)", "type": "show",
         "season": 1.0, "episode": 2.0, "source_file": "show__b_2002__s01e02.txt", "text": mk(137)},
        {**base, "title_key": "show__b_2002", "title": "B (2002)", "type": "show",
         "season": 1.0, "episode": 3.0, "source_file": "show__b_2002__s01e03.txt", "text": mk(5)},
        {**base, "title_key": "movie__c_2003", "title": "C (2003)", "type": "movie",
         "season": np.nan, "episode": np.nan, "source_file": "movie__c_2003.txt",
         "text": "don’t stop — café Ω " * 20},
    ]


@pytest.fixture()
def chunk_assets(tmp_path):
    from export_android import export_chunks
    docs = _docs()
    df = bi.add_vote_weights(bi.make_chunks(docs, CFG), CFG)
    export_chunks(df, docs, CFG, tmp_path)
    return tmp_path, df


def test_every_chunk_text_reconstructs(chunk_assets):
    from mobile_sim import AssetReader
    out, df = chunk_assets
    r = AssetReader(out, n_chunks=len(df))
    assert [r.chunk_text(i) for i in range(len(df))] == df["text"].tolist()


def test_meta_matches_dataframe(chunk_assets):
    from mobile_sim import AssetReader
    out, df = chunk_assets
    r = AssetReader(out, n_chunks=len(df))
    labels = [bi.title_label(t, s, e) for t, s, e in zip(df["title"], df["season"], df["episode"])]
    assert [r.label(i) for i in range(len(df))] == labels
    assert np.allclose(r.meta["w"], df["vote_weight"], atol=1e-6)
    assert (r.meta["n"] == df["n_words"]).all()
    assert np.allclose(r.meta["pos"], df["position"], atol=1e-3)
    info = r.labels[int(r.meta["label"][len(df) - 1])]
    assert set(info) == {"label", "title", "year", "episode", "kind"}


def test_meta_record_is_17_bytes(chunk_assets):
    out, df = chunk_assets
    assert (out / "chunks" / "meta.bin").stat().st_size == 17 * len(df)


def test_export_fails_when_docs_do_not_match_index(tmp_path):
    from export_android import export_chunks
    docs = _docs()
    df = bi.add_vote_weights(bi.make_chunks(docs, CFG), CFG)
    docs[0]["text"] = docs[0]["text"] + " extra words changed the subtitle file"
    with pytest.raises(SystemExit, match="rebuild"):
        export_chunks(df, docs, CFG, tmp_path)


# ---------------------------------------------------------------- config + manifest
def test_search_config_is_mobile(tmp_path):
    from export_android import write_search_config
    cfg = bi.load_config(str(bi.ROOT / "configs" / "mobile.json"))
    write_search_config(cfg, tmp_path, n_chunks=123)
    sc = json.loads((tmp_path / "search_config.json").read_text())
    assert sc["n_chunks"] == 123 and sc["dim"] == 384 and sc["k"] == 20 and sc["rrf_k"] == 60
    assert "rerank_top" not in sc["calibrator"]["features"] and len(sc["calibrator"]["features"]) == 12
    assert set(sc["threshold_by_length"]) == {"short", "mid", "long"}
    assert sc["buckets"] == {"short": 11, "mid": 25}
    assert sc["policy"]["decide_at"] == 2 and sc["policy"]["early_accept"] is None


def test_manifest_lists_every_file_with_hash(tmp_path):
    from export_android import write_manifest
    (tmp_path / "dense").mkdir()
    (tmp_path / "dense" / "scales.f32").write_bytes(b"abc")
    (tmp_path / "web").mkdir()
    (tmp_path / "web" / "index.html").write_text("ui")           # UI is not an exported asset
    m = write_manifest(tmp_path, n_chunks=5)
    assert m["files"] == {"dense/scales.f32": {"size": 3, "sha256": hashlib.sha256(b"abc").hexdigest()}}
    assert m["n_chunks"] == 5 and len(m["git_commit"]) == 40
    assert json.loads((tmp_path / "manifest.json").read_text()) == m


def test_manifest_skips_the_dev_only_fp32_model(tmp_path):
    """model.fp32.onnx is kept for tests and run B but never ships (build.gradle ignores it too)."""
    from export_android import write_manifest
    (tmp_path / "embed").mkdir()
    (tmp_path / "embed" / "model.fp32.onnx").write_bytes(b"big")
    (tmp_path / "embed" / "model.int8.onnx").write_bytes(b"small")
    assert set(write_manifest(tmp_path, n_chunks=1)["files"]) == {"embed/model.int8.onnx"}


def test_gradle_keeps_the_fp32_model_out_of_the_apk():
    gradle = (ROOT / "android" / "app" / "build.gradle.kts").read_text()
    assert "model.fp32.onnx" in gradle and "ignoreAssetsPattern" in gradle


def test_whisper_step_ships_exactly_the_chosen_model(tmp_path, monkeypatch):
    import asr_eval
    from export_android import export_whisper
    src = tmp_path / "models"
    src.mkdir()
    (src / "ggml-base.en-q8_0.bin").write_bytes(b"base")
    monkeypatch.setattr(asr_eval, "fetch_whisper", lambda name: src / f"ggml-{name}.bin")
    out = tmp_path / "assets"
    (out / "asr").mkdir(parents=True)
    (out / "asr" / "tiny.en-q8_0.bin").write_bytes(b"old choice")
    p = export_whisper("base.en-q8_0", out)
    assert p == out / "asr" / "base.en-q8_0.bin" and p.read_bytes() == b"base"
    assert [f.name for f in (out / "asr").iterdir()] == ["base.en-q8_0.bin"]


def test_manifest_refuses_oversized_export(tmp_path):
    from export_android import write_manifest
    (tmp_path / "big.bin").write_bytes(b"x" * 2000)
    with pytest.raises(SystemExit, match="too large"):
        write_manifest(tmp_path, n_chunks=1, max_bytes=1000)
