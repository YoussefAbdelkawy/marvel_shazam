"""Shared fixtures. Tests run against the real model and the real dev queries (no mocks)."""
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

MODEL = "models/bge-small-marvel-ft-v2"


@pytest.fixture(scope="session")
def dev_queries_500():
    q = pd.read_parquet(ROOT / "eval" / "dev.parquet")
    return q["query"].sample(500, random_state=0).tolist()


@pytest.fixture(scope="session")
def pytorch_vectors(dev_queries_500):
    import build_index as bi
    return bi.Embedder(MODEL).encode(dev_queries_500, progress=False)
