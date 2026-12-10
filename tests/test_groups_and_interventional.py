import numpy as np
import pandas as pd
import pytest

from xai.cases import select_cases
from xai.data import load_manifest, load_model, prepare_features
from xai.explain import TreeShapCatBoost, TreeShapInterventional, raw_logodds
from xai.groups import GROUPS, aggregate, group_positions, group_shapley


@pytest.fixture(scope="module")
def setup():
    m = load_manifest("data/raw/dados/features.json")
    model = load_model("data/raw/modelo/catboost.cbm", m)
    tr = prepare_features(pd.read_csv("data/raw/dados/treino.csv"), m)
    va = prepare_features(pd.read_csv("data/raw/dados/validacao.csv").head(20), m)
    f = lambda Z: raw_logodds(model, Z, m["categorical_features"])  # noqa: E731
    return m, model, tr, va, f


def test_groups_are_a_partition(setup):
    m = setup[0]
    pos = group_positions(m["features"])
    assert len(pos) == len(m["features"]) and set(pos) == set(range(len(GROUPS)))


def test_group_sum_keeps_additivity(setup):
    m, model, _, va, f = setup
    phi, phi0 = TreeShapCatBoost(model, m["categorical_features"]).explain(va)
    np.testing.assert_allclose(aggregate(phi, m["features"]).sum(1) + phi0, f(va), atol=1e-9)


def test_interventional_reference_is_background_mean(setup):
    m, model, tr, va, f = setup
    bg = tr.iloc[:50]
    phi, phi0 = TreeShapInterventional(model, m["categorical_features"]).fit(bg).explain(va)
    np.testing.assert_allclose(phi0, f(bg).mean(), atol=1e-9)
    np.testing.assert_allclose(phi.sum(1) + phi0, f(va), atol=1e-9)


def _singleton_game(setup, free, i=0):
    m, model, tr, va, f = setup
    feats = m["features"]
    x = va.iloc[[i]]
    bg = tr.iloc[:4].copy()
    for c in feats:
        if c not in free:
            bg[c] = x[c].iloc[0]
    bg = bg.astype(va.dtypes.to_dict())
    groups = {c: [c] for c in free} | {"resto": [c for c in feats if c not in free]}
    q, v0, vall = group_shapley(f, x, bg, groups)
    np.testing.assert_allclose(q.sum(1), vall - v0, atol=1e-9)          # eficiência
    assert abs(q[0, -1]) < 1e-9                                          # jogador nulo
    phi, _ = TreeShapInterventional(model, m["categorical_features"]).fit(bg).explain(x)
    return np.abs(q[0, :len(free)] - [phi[0, feats.index(c)] for c in free]).max()


def test_group_shapley_matches_catboost_on_numeric_singletons(setup):
    """Fundo igual ao cliente fora de algumas features numéricas: as outras viram jogadores
    nulos, e o Shapley exato por força bruta coincide com o Independent TreeSHAP do CatBoost."""
    free = ["comprometimento_receita", "atrasos_12m", "receita_mensal", "valor_solicitado", "margem_liquida"]
    assert _singleton_game(setup, free) < 1e-9


def test_categorical_attribution_is_close_but_not_exact(setup):
    """Com setor e canal variando, o CatBoost reparte o crédito das features internas que
    combinam categorias (setor x canal, canal x variação da receita); a diferença para o
    Shapley exato é pequena, mas não nula. Documentado no REPORT."""
    assert _singleton_game(setup, ["setor", "canal_origem", "receita_mensal"]) < 0.02


def test_cases_have_increasing_risk():
    rng = np.random.default_rng(0)
    proba = rng.beta(2, 6, 500)
    sel = select_cases(proba, pd.Series([f"S{i}" for i in range(500)]))
    assert list(sel.caso) == ["baixo", "intermediario", "alto"]
    assert sel.proba.is_monotonic_increasing and sel.solicitacao_id.is_unique


def test_config_swap_to_interventional(setup):
    """Trocar o explicador é só trocar o arquivo de configuração."""
    from xai.config import load_config
    from xai.explain import build_main_explainer
    m, model, tr, va, f = setup
    base, swap = load_config("configs/default.yaml"), load_config("configs/intervencional.yaml")
    assert swap["explainers"]["main"] == "treeshap_interventional"
    assert swap["seed"] == base["seed"] and swap["fidelity"] == base["fidelity"]
    assert swap["paths"]["outputs"] != base["paths"]["outputs"]
    ex = build_main_explainer(swap, model, m["categorical_features"], tr)
    assert len(ex.background) == swap["explainers"]["background_main"]
    phi, phi0 = ex.explain(va)
    np.testing.assert_allclose(phi.sum(1) + phi0, f(va), atol=1e-9)
