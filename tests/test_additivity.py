import numpy as np
import pandas as pd

from xai.data import load_manifest, load_model, prepare_features
from xai.explain import TreeShapCatBoost, check_additivity, raw_logodds, sigmoid


def test_treeshap_additivity_and_proba():
    m = load_manifest("data/raw/dados/features.json")
    model = load_model("data/raw/modelo/catboost.cbm", m)
    X = prepare_features(pd.read_csv("data/raw/dados/validacao.csv").head(200), m)
    phi, phi0 = TreeShapCatBoost(model, m["categorical_features"]).explain(X)
    raw = raw_logodds(model, X, m["categorical_features"])
    assert check_additivity(phi, phi0, raw) < 1e-6
    np.testing.assert_allclose(sigmoid(raw), model.predict_proba(X)[:, 1], rtol=1e-10)
