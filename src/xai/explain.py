"""Etapa 2. Explicadores com interface comum.

Todo explicador devolve (phi, phi0) na escala de LOG-ODDS:
    phi.shape == (n, d), phi0.shape == (n,)   e   f(x) = phi0 + phi.sum(1).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_pool(X: pd.DataFrame, cat_features: list[str]):
    from catboost import Pool
    return Pool(X, cat_features=cat_features)


def raw_logodds(model, X: pd.DataFrame, cat_features: list[str], threads: int = 2) -> np.ndarray:
    return model.predict(make_pool(X, cat_features), prediction_type="RawFormulaVal",
                         thread_count=threads)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z)))


class TreeShapCatBoost:
    """TreeSHAP nativo do CatBoost. Exato para o ensemble de árvores e determinístico.

    A referência implícita é a distribuição de TREINO guardada nas folhas
    (pesos das folhas), então phi0 ~ média do log-odds no treino.
    """
    name = "treeshap"

    def __init__(self, model, cat_features, threads: int = 2):
        self.model, self.cat_features, self.threads = model, cat_features, threads

    def fit(self, X_background=None):
        return self

    def explain(self, X: pd.DataFrame):
        sv = self.model.get_feature_importance(make_pool(X, self.cat_features),
                                               type="ShapValues", thread_count=self.threads)
        return sv[:, :-1], sv[:, -1]


class TreeShapInterventional:
    """TreeSHAP intervencional ("Independent Tree SHAP") nativo do CatBoost.

    A referência é EXPLÍCITA: uma amostra de linhas do treino (o fundo). Uma feature
    "não revelada" recebe o valor de cada linha do fundo, e a saída é a média sobre o
    fundo. Por isso phi0 = média de f no fundo e o resultado depende do sorteio do fundo.
    O CatBoost exige rótulos nos Pools desse cálculo; eles não são usados (model_output=Raw).
    """
    name = "treeshap_interventional"

    def __init__(self, model, cat_features, threads: int = 2):
        self.model, self.cat_features, self.threads = model, cat_features, threads
        self.background = None

    def fit(self, X_background: pd.DataFrame):
        from catboost import Pool
        self.background = X_background.reset_index(drop=True)
        self._bg_pool = Pool(self.background, cat_features=self.cat_features,
                             label=np.zeros(len(self.background)))
        return self

    def explain(self, X: pd.DataFrame):
        from catboost import Pool
        if self.background is None:
            raise RuntimeError("chame fit(X_background) antes de explain")
        pool = Pool(X, cat_features=self.cat_features, label=np.zeros(len(X)))
        sv = self.model.get_feature_importance(pool, type="ShapValues", reference_data=self._bg_pool,
                                               model_output="Raw", thread_count=self.threads)
        return sv[:, :-1], sv[:, -1]


def build_main_explainer(cfg: dict, model, cat_features, X_train: pd.DataFrame, threads: int | None = None):
    """O explicador de `explainers.main`, pronto para uso.

    Se ele precisa de fundo (intervencional), sorteia `background_main` linhas do treino com
    um gerador próprio, derivado da semente, sem consumir o gerador principal."""
    threads = cfg["model"]["thread_count"] if threads is None else threads
    ex = build_explainer(cfg["explainers"]["main"], model, cat_features, threads)
    if isinstance(ex, TreeShapInterventional):
        rng = np.random.default_rng([cfg["seed"], 6])
        idx = rng.choice(len(X_train), cfg["explainers"]["background_main"], replace=False)
        return ex.fit(X_train.iloc[np.sort(idx)])
    return ex.fit()


def build_explainer(name: str, model, cat_features, threads: int = 2):
    if name == "treeshap":
        return TreeShapCatBoost(model, cat_features, threads)
    if name == "treeshap_interventional":
        return TreeShapInterventional(model, cat_features, threads)
    raise NotImplementedError(f"explicador {name} não implementado")


def check_additivity(phi: np.ndarray, phi0: np.ndarray, raw: np.ndarray, atol: float = 1e-6) -> float:
    err = float(np.max(np.abs(phi.sum(1) + phi0 - raw)))
    if err > atol:
        raise AssertionError(f"aditividade violada, erro máximo {err:.2e}")
    return err
