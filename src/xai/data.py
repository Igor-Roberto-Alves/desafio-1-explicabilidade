"""Etapas 0 e 1. Carga do modelo e dos dados, integridade e domínios plausíveis.

O contrato de entrada replica `predizer.py` do pacote oficial: só as 19 features
de `features.json`, na ordem do treino, categorias como texto.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .logging_utils import file_sha256


# ---------------------------------------------------------------- carga
def load_manifest(path: str | Path) -> dict:
    m = json.loads(Path(path).read_text(encoding="utf-8"))
    if m["id"] in m["features"] or m["target"] in m["features"]:
        raise ValueError("ID e alvo não podem ser features")
    return m


def load_model(path: str | Path, manifest: dict):
    from catboost import CatBoostClassifier

    model = CatBoostClassifier()
    model.load_model(str(path), format="cbm")
    if model.feature_names_ != manifest["features"]:
        raise ValueError("modelo e manifesto com features incompatíveis")
    return model


def prepare_features(frame: pd.DataFrame, manifest: dict) -> pd.DataFrame:
    """Mesmas validações do predizer.py oficial."""
    missing = sorted(set(manifest["features"]) - set(frame.columns))
    if missing:
        raise ValueError(f"features ausentes: {missing}")
    X = frame.loc[:, manifest["features"]].copy()
    if X.isna().any().any():
        raise ValueError("features com valores ausentes")
    for c in manifest["numeric_features"]:
        X[c] = pd.to_numeric(X[c], errors="raise")
    if not np.isfinite(X[manifest["numeric_features"]].to_numpy(float)).all():
        raise ValueError("features numéricas não finitas")
    for c in manifest["categorical_features"]:
        if not X[c].isin(manifest["categorical_values"][c]).all():
            raise ValueError(f"categoria desconhecida em {c}")
        X[c] = X[c].astype(str)
    return X


def verify_hashes(paths: dict, expected: dict) -> dict:
    out = {}
    for key, sha in expected.items():
        got = file_sha256(paths[key])
        out[key] = got == sha
        if got != sha:
            raise ValueError(f"hash divergente para {key}: {got}")
    return out


# ---------------------------------------------------------------- domínios
# Restrições do DICIONARIO_DADOS.md. São usadas para gerar perturbações plausíveis.
BOUNDS = {
    "receita_mensal": (2000, 300000),
    "variacao_receita_3m": (-0.65, 0.65),
    "volatilidade_receita_6m": (0.025, 0.65),
    "tempo_atividade_meses": (6, 240),
    "margem_liquida": (-0.15, 0.50),
    "comprometimento_receita": (0.001, 0.90),
    "percentual_vendas_cartao": (0.03, 0.99),
    "taxa_chargeback_90d": (0.0, 0.20),
    "atrasos_12m": (0, 12),
    "consultas_credito_6m": (0, 20),
    "ticket_medio": (10, 2500),
}
INTEGER = ["tempo_atividade_meses", "atrasos_12m", "consultas_credito_6m",
           "prazo_meses", "relacionamento_meses"]
DISCRETE_LEVELS = {"prazo_meses": [6, 12, 18, 24]}
MONETARY = ["receita_mensal", "saldo_medio", "despesas_fixas_mensais", "divida_atual",
            "valor_solicitado", "ticket_medio"]
# Razões em relação à receita (relações explícitas do dicionário)
RATIO_BOUNDS = {
    "despesas_fixas_mensais": (0.10, 0.85),
    "divida_atual": (0.0, 9.0),
    "valor_solicitado": (0.10, 4.0),
}


def check_plausible(X: pd.DataFrame, manifest: dict) -> pd.Series:
    """True por linha se todas as restrições explícitas do dicionário valem.
    Tolerância pequena porque os CSVs foram arredondados."""
    ok = pd.Series(True, index=X.index)
    tol = 1e-6
    for c, (lo, hi) in BOUNDS.items():
        ok &= X[c].between(lo - tol, hi + tol)
    for c in INTEGER:
        ok &= (X[c] % 1 == 0)
    ok &= X["prazo_meses"].isin(DISCRETE_LEVELS["prazo_meses"])
    ok &= X["relacionamento_meses"] <= X["tempo_atividade_meses"]
    ok &= X["saldo_medio"] > 0
    r = X["receita_mensal"]
    for c, (lo, hi) in RATIO_BOUNDS.items():
        ok &= (X[c] / r).between(lo - 1e-3, hi + 1e-3)
    for c in manifest["categorical_features"]:
        ok &= X[c].isin(manifest["categorical_values"][c])
    return ok


def spearman_correlations(X: pd.DataFrame) -> pd.DataFrame:
    return X.select_dtypes("number").corr(method="spearman")
