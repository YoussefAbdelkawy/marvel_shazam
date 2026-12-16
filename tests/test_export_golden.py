"""Golden files: the reference answers the Kotlin port is tested against (ANDROID_SPEC 9.2)."""
import json

import numpy as np
import pytest

import build_index as bi
from conftest import MODEL, ROOT
from export_android import ASSETS

needs_assets = pytest.mark.skipif(
    not (ASSETS / "dense" / "vectors.i8").exists() or not (ASSETS / "manifest.json").exists(),
    reason="run export_android.py first")


@pytest.fixture(scope="module")
def strings():
    from export_android import golden_strings
    return golden_strings(2000)


def test_golden_strings_include_the_edge_cases(strings):
    assert len(strings) == 2000 and len(set(strings)) == 2000
    for s in ["", "S.H.I.E.L.D.", "don’t", "café", "I'm Groot!!! 3000"]:
        assert s in strings
    assert max(len(s.split()) for s in strings) >= 300            # longer than 128 tokens


def test_vocab_wordpiece_equals_the_model_tokenizer(strings, tmp_path):
    """Kotlin re-implements the plain vocab.txt WordPiece; it must equal what the model uses."""
    from transformers import AutoTokenizer
    from export_android import golden_tokenizer
    model_tok = AutoTokenizer.from_pretrained(str(ROOT / MODEL))
    got = golden_tokenizer(strings, ASSETS / "embed")
    want = [model_tok(s, truncation=True, max_length=128)["input_ids"] for s in strings]
    bad = [g["text"] for g, w in zip(got, want) if g["ids"] != w]
    assert not bad, f"{len(bad)} differ, e.g. {bad[:3]}"
    assert got[strings.index("")]["ids"] == [101, 102]
    assert max(len(g["ids"]) for g in got) == 128


def test_golden_norm_is_build_index_norm(strings):
    from export_android import golden_norm
    g = golden_norm(strings)
    assert [x["tokens"] for x in g] == [bi.norm(s) for s in strings]


@needs_assets
def test_golden_queries_match_the_simulator(tmp_path):
    from export_android import write_golden
    from mobile_sim import MobileSearcher
    cfg = bi.load_config(str(ROOT / "configs" / "mobile.json"))
    sim = MobileSearcher(cfg)
    write_golden(sim, tmp_path, n_strings=50, n_queries=12, n_scoring=4)
    q = json.loads((tmp_path / "queries.json").read_text(encoding="utf-8"))
    assert len(q) == 12
    one = q[0]
    assert set(one) >= {"query", "vec8", "norm", "dense_top10", "bm25_top10", "fused20", "features",
                        "p", "answer", "top3", "status", "quote"}
    assert len(one["vec8"]) == 8 and len(one["fused20"]) <= 20 and len(one["features"]) == 12
    again = sim.search_batch([one["query"]])[0]
    assert one["p"] == pytest.approx(again["confidence"], abs=1e-12)
    assert [c for c, _, _ in one["fused20"]] == sim.candidates([one["query"]])[0]["cid"].tolist()
    s = json.loads((tmp_path / "scoring.json").read_text(encoding="utf-8"))
    assert len(s) == 4 and len(s[0]["dense_top100"]) == 100 and len(s[0]["bm25_top50"]) <= 50
    assert {"dense_mean", "dense_std", "bm25_top", "best_text"} <= set(s[0])
