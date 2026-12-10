import numpy as np
import pandas as pd
import pytest
from catboost import Pool

from xai import fidelity as F
from xai.data import check_plausible, load_manifest, load_model, prepare_features
from xai.explain import TreeShapCatBoost, raw_logodds


@pytest.fixture(scope="module")
def setup():
    m = load_manifest("data/raw/dados/features.json")
    model = load_model("data/raw/modelo/catboost.cbm", m)
    tr = prepare_features(pd.read_csv("data/raw/dados/treino.csv"), m)
    va = prepare_features(pd.read_csv("data/raw/dados/validacao.csv").head(40), m)
    return m, model, tr, va


def test_reference_is_plausible(setup):
    m, _, tr, _ = setup
    ref = F.reference_values(tr).to_frame().T.astype(tr.dtypes.to_dict())
    assert check_plausible(ref, m).all()


def test_deletion_explanation_beats_random(setup):
    m, model, tr, va = setup
    cat = m["categorical_features"]
    f = lambda Z: raw_logodds(model, Z, cat)  # noqa: E731
    phi, _ = TreeShapCatBoost(model, cat).explain(va)
    curves = F.run_deletion(f, va, phi, F.reference_values(tr), 5, 5, np.random.default_rng(0))
    assert F.aopc(curves["phi_desc"]).mean() > F.aopc(curves["aleatoria"]).mean() > F.aopc(curves["phi_asc_inversa"]).mean()


def test_treeshap_deterministic_and_modes_equal(setup):
    m, model, _, va = setup
    cat = m["categorical_features"]
    ex = TreeShapCatBoost(model, cat)
    a, _ = ex.explain(va)
    b, _ = ex.explain(va)
    assert np.array_equal(a, b)
    p = Pool(va, cat_features=cat)
    u = model.get_feature_importance(p, type="ShapValues", shap_mode="UsePreCalc")
    n = model.get_feature_importance(p, type="ShapValues", shap_mode="NoPreCalc")
    np.testing.assert_allclose(u, n, atol=1e-12)
