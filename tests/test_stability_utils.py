import numpy as np
import pandas as pd
import pytest

from xai.data import check_plausible, load_manifest, prepare_features
from xai.stability import neighbors, topk_jaccard, FRACTIONS

MANIFEST = "data/raw/dados/features.json"


@pytest.fixture(scope="module")
def data():
    m = load_manifest(MANIFEST)
    tr = prepare_features(pd.read_csv("data/raw/dados/treino.csv"), m)
    return m, tr


def test_original_data_is_plausible(data):
    m, tr = data
    assert check_plausible(tr, m).mean() > 0.999


def test_neighbors_are_plausible(data):
    m, tr = data
    rng = np.random.default_rng(0)
    scale = tr[FRACTIONS].std()
    for i in range(20):
        nb = neighbors(tr.iloc[i], 10, 0.05, rng, scale, m)
        assert check_plausible(nb, m).all()
        assert (nb["setor"] == tr.iloc[i]["setor"]).all()


def test_jaccard_identity():
    a = np.array([3.0, -2.0, 1.0, 0.1])
    assert topk_jaccard(a, a, 2) == 1.0


def test_json_output_is_strict():
    import json
    from xai.logging_utils import dump_json
    s = dump_json({"a": float("nan"), "b": [np.float64(1.5), np.inf], "c": np.int64(3)})
    assert json.loads(s) == {"a": None, "b": [1.5, None], "c": 3}
