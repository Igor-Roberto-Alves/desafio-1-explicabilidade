"""Etapa 6. Custo de execução: preparação vs explicação, com aquecimento e repetições.

TreeSHAP nativo (path-dependent) NÃO usa amostra de referência explícita: a
"referência" são as coberturas das folhas guardadas no modelo durante o treino
(12.600 linhas). Por isso não há parâmetro de tamanho de fundo a variar aqui.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd


def bench(fn, warmup: int = 1, repeats: int = 5) -> dict:
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    q1, med, q3 = np.percentile(ts, [25, 50, 75])
    return {"median_s": float(med), "iqr_s": float(q3 - q1), "min_s": float(ts.min()),
            "max_s": float(ts.max()), "repeats": repeats}


def run_timing(model_path: str, manifest: dict, X_test: pd.DataFrame, cfg: dict, logger,
               explainer=None) -> pd.DataFrame:
    from catboost import Pool

    from .data import load_model

    T = cfg["timing"]
    threads, w, R = T["threads"], T["warmup"], T["repeats"]
    cat = manifest["categorical_features"]
    rows = []

    def rec(etapa, n, res, **extra):
        res = {"etapa": etapa, "n_linhas": n, "threads": threads, **res, **extra}
        if n:
            res["ms_por_linha"] = 1000 * res["median_s"] / n
        rows.append(res)
        logger.log("timing", **{k: (round(v, 6) if isinstance(v, float) else v) for k, v in res.items()})

    # Preparação: carregar o modelo do disco (inclui validação do contrato de features)
    rec("preparacao: carregar modelo", 0, bench(lambda: load_model(model_path, manifest), w, R))
    model = load_model(model_path, manifest)

    # Primeira chamada de SHAP num modelo recém-carregado (pode incluir pré-cálculos internos)
    cold, pool1 = [], Pool(X_test.iloc[[0]], cat_features=cat)
    for _ in range(R):
        m_ = load_model(model_path, manifest)
        t0 = time.perf_counter()
        m_.get_feature_importance(pool1, type="ShapValues", thread_count=threads)
        cold.append(time.perf_counter() - t0)
    q1, med, q3 = np.percentile(cold, [25, 50, 75])
    rec("explicacao: 1a chamada SHAP apos carregar (fria), 1 linha", 1,
        {"median_s": float(med), "iqr_s": float(q3 - q1), "min_s": float(min(cold)),
         "max_s": float(max(cold)), "repeats": R})

    for b in T["batch_sizes"]:
        Xb = X_test if b == -1 else X_test.iloc[:b]
        n = len(Xb)
        rec("preparacao: montar Pool", n, bench(lambda: Pool(Xb, cat_features=cat), w, R))
        pool = Pool(Xb, cat_features=cat)
        for mode in ("Auto", "UsePreCalc", "NoPreCalc"):
            rec(f"explicacao: TreeSHAP shap_mode={mode} (Pool pronto)", n, bench(
                lambda: model.get_feature_importance(pool, type="ShapValues", thread_count=threads,
                                                     shap_mode=mode), w, R), shap_mode=mode)
        rec("contexto: predict log-odds (Pool pronto)", n, bench(
            lambda: model.predict(pool, prediction_type="RawFormulaVal", thread_count=threads), w, R))

    # Explicação por caso: cada linha separadamente, Pool + SHAP (fluxo realista de 1 solicitação)
    def one_by_one(k=20):
        for i in range(k):
            model.get_feature_importance(Pool(X_test.iloc[[i]], cat_features=cat),
                                         type="ShapValues", thread_count=threads)
    res = bench(one_by_one, w, R)
    res = {k: (v / 20 if k.endswith("_s") else v) for k, v in res.items()}
    rec("explicacao por caso: Pool + TreeSHAP, 1 linha (média de 20)", 1, res)

    # Com outro método principal, mede também o custo por caso dele.
    if explainer is not None and explainer.name != "treeshap":
        def main_one_by_one(k=20):
            for i in range(k):
                explainer.explain(X_test.iloc[[i]])
        res = bench(main_one_by_one, w, R)
        res = {k: (v / 20 if k.endswith("_s") else v) for k, v in res.items()}
        rec(f"explicacao por caso: {explainer.name}, 1 linha (média de 20)", 1, res)
    return pd.DataFrame(rows)
