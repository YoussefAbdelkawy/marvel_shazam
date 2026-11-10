import numpy as np
import pandas as pd
import pytest

import build_index as bi
from conftest import ROOT
from export_android import ASSETS

needs_assets = pytest.mark.skipif(
    not (ASSETS / "dense" / "vectors.i8").exists() or not (ASSETS / "manifest.json").exists(),
    reason="run export_android.py first")


# ---------------------------------------------------------------- pure ranking rules
def test_top_ids_breaks_ties_by_lower_chunk_id():
    from mobile_sim import top_ids
    scores = np.array([0.5, 0.9, 0.5, 0.9, 0.1], np.float32)
    assert top_ids(scores, 4).tolist() == [1, 3, 0, 2]


def test_top_ids_can_drop_zero_scores():
    from mobile_sim import top_ids
    scores = np.array([0.0, 2.0, 0.0, 1.0], np.float32)
    assert top_ids(scores, 3, positive_only=True).tolist() == [1, 3]


def test_rrf_sums_both_lists_and_breaks_ties_by_lower_id():
    from mobile_sim import rrf
    ids, fused = rrf(np.array([9, 3]), np.array([7, 3]), rrf_k=60, k=20)
    assert ids.tolist() == [3, 7, 9]                       # 9 and 7 tie at 1/61: lower id first
    assert fused[0] == pytest.approx(2 / 62) and fused[1] == fused[2] == pytest.approx(1 / 61)


def test_rrf_keeps_only_k():
    from mobile_sim import rrf
    ids, _ = rrf(np.arange(50), np.arange(100, 150), rrf_k=60, k=20)
    assert len(ids) == 20


# ---------------------------------------------------------------- the real exported index
@pytest.fixture(scope="module")
def cfg():
    return bi.load_config(str(ROOT / "configs" / "mobile.json"))


@pytest.fixture(scope="module")
def sim(cfg):
    from mobile_sim import MobileSearcher
    return MobileSearcher(cfg)


@pytest.fixture(scope="module")
def dev300():
    q = pd.read_parquet(ROOT / "eval" / "dev.parquet")
    return q[~q.is_negative].sample(300, random_state=1)


@needs_assets
def test_sim_agrees_with_desktop_on_dev_sample(sim, cfg, dev300):
    queries = dev300["query"].tolist()
    a = [r["ranking"][0][0] for r in bi.Searcher(cfg).search_batch(queries)]
    b = [r["ranking"][0][0] if r["ranking"] else "" for r in sim.search_batch(queries)]
    agree = np.mean([x == y for x, y in zip(a, b)])
    print(f"top-1 agreement with desktop (no reranker): {agree:.3f}")
    assert agree >= 0.95


@needs_assets
def test_candidates_have_the_desktop_shape(sim):
    c = sim.candidates(["I can do this all day"])[0]
    assert len(c["cid"]) == len(c["score"]) == len(c["sim"]) == 20
    assert {"query", "dense_top", "dense_mean", "dense_std", "bm25_top"} <= set(c)
    assert (np.diff(c["score"]) <= 0).all()


@needs_assets
def test_known_quote_finds_its_movie(sim):
    r = sim.search_batch(["I love you three thousand dad I love you tons"])[0]
    assert "Endgame" in r["ranking"][0][0]


@needs_assets
def test_empty_query_is_no_match_without_error(sim):
    r = sim.search_batch(["", "   ", "..."])
    assert all(x["answer"] == bi.NO_MATCH and x["ranking"] == [] for x in r)


@needs_assets
def test_one_word_query_has_zero_overlap_and_finite_features(sim):
    r = sim.search_batch(["avengers"])[0]
    assert r["conf"]["overlap2"] == 0.0
    assert all(np.isfinite(v) for v in r["conf"].values())


@needs_assets
def test_all_unknown_words_fall_back_to_dense_only(sim):
    c = sim.candidates(["zzzzqq qqqqzz xxxxqq"])[0]
    assert c["bm25_top"] == 0.0 and len(c["cid"]) == 20
    r = sim.decide([c])[0]
    assert np.isfinite(r["confidence"])
