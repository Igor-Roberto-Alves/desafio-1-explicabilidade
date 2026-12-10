"""Etapas 7 e 8. Comparações (extensões opcionais do enunciado).

Etapa 7. TreeSHAP intervencional x path-dependent (o método principal):
  - tamanho do fundo: tempo, phi0 e erro de amostragem contra o fundo = treino inteiro;
  - concordância por feature e por grupo com o path-dependent;
  - fidelidade nos MESMOS 300 casos, subconjuntos e linhas de referência da Etapa 4.
Etapa 8. Explicação por grupos:
  - quanto da atribuição das features em reais se cancela dentro do grupo;
  - Shapley exato com o grupo como jogador (intervencional) x soma do path-dependent.

Nada aqui consome o gerador principal de números aleatórios: os resultados das etapas
0 a 6 não mudam quando esta etapa é ligada ou desligada.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from . import fidelity as F
from .explain import TreeShapInterventional
from .groups import GROUPS, aggregate, cancellation, group_positions, group_shapley
from .stability import rank_spearman, topk_jaccard


def _agreement(a: np.ndarray, b: np.ndarray, k: int) -> dict:
    """Concordância linha a linha entre duas matrizes de atribuição."""
    sp = [rank_spearman(x, y) for x, y in zip(a, b)]
    jac = [topk_jaccard(x, y, k) for x, y in zip(a, b)]
    top1 = np.argmax(np.abs(a), 1) == np.argmax(np.abs(b), 1)
    return {"spearman_mediana": float(np.median(sp)), "jaccard_topk_medio": float(np.mean(jac)),
            "top1_igual_frac": float(top1.mean())}


def _rel_l1(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.abs(a - b).sum(1) / np.abs(b).sum(1)


def run_interventional(model, cat, feats, X_train, Xf, phif, f, ref, curves, inf_masks, inf_bg_rows,
                       cfg, seed, logger):
    C = cfg["explainers"]
    rng = np.random.default_rng([seed, 7])
    threads = cfg["model"]["thread_count"]
    gpos = group_positions(feats)
    k, kg = cfg["stability"]["top_k"], 3

    # --- fundo = treino inteiro: referência sem erro de amostragem
    full = TreeShapInterventional(model, cat, threads).fit(X_train)
    t0 = time.perf_counter()
    phi_full, phi0_full = full.explain(Xf)
    t_full = time.perf_counter() - t0
    g_full = aggregate(phi_full, feats)

    rows, by_size = [], {}
    for B in C["background_sizes"]:
        draws = []
        for d in range(C["background_draws"]):
            idx = rng.choice(len(X_train), B, replace=False)
            ex = TreeShapInterventional(model, cat, threads).fit(X_train.iloc[idx])
            ex.explain(Xf.iloc[:5])                                      # aquecimento
            t0 = time.perf_counter()
            p, p0 = ex.explain(Xf)
            dt = time.perf_counter() - t0
            t1 = time.perf_counter()
            for i in range(10):
                ex.explain(Xf.iloc[[i]])
            dt1 = (time.perf_counter() - t1) / 10
            g = aggregate(p, feats)
            rows.append({"fundo": B, "sorteio": d, "phi0": float(p0[0]),
                         "tempo_lote_s": dt, "ms_por_linha_lote": 1000 * dt / len(Xf), "ms_por_caso": 1000 * dt1,
                         "erro_rel_l1_mediana_vs_treino": float(np.median(_rel_l1(p, phi_full))),
                         "jaccard_top5_vs_treino": _agreement(p, phi_full, k)["jaccard_topk_medio"],
                         "erro_rel_l1_grupos_mediana_vs_treino": float(np.median(_rel_l1(g, g_full))),
                         "jaccard_top3_grupos_vs_treino": _agreement(g, g_full, kg)["jaccard_topk_medio"]})
            draws.append((idx, p, p0))
        by_size[B] = draws
        logger.log("interventional_background", fundo=B, **{
            c: round(float(np.mean([r[c] for r in rows if r["fundo"] == B])), 4)
            for c in ("phi0", "ms_por_caso", "erro_rel_l1_mediana_vs_treino", "jaccard_top5_vs_treino",
                      "erro_rel_l1_grupos_mediana_vs_treino", "jaccard_top3_grupos_vs_treino")})
    rows.append({"fundo": len(X_train), "sorteio": 0, "phi0": float(phi0_full[0]), "tempo_lote_s": t_full,
                 "ms_por_linha_lote": 1000 * t_full / len(Xf), "erro_rel_l1_mediana_vs_treino": 0.0,
                 "jaccard_top5_vs_treino": 1.0, "erro_rel_l1_grupos_mediana_vs_treino": 0.0,
                 "jaccard_top3_grupos_vs_treino": 1.0})
    fundo_tab = pd.DataFrame(rows)

    # --- método intervencional "de uso": fundo principal, primeiro sorteio
    bg_idx, phi_i, phi0_i = by_size[C["background_main"]][0]
    g_path, g_int = aggregate(phif, feats), aggregate(phi_i, feats)
    conc = {
        "por_feature": _agreement(phi_i, phif, k),
        "por_grupo": _agreement(g_int, g_path, kg),
        "por_feature_treino_inteiro": _agreement(phi_full, phif, k),
        "por_grupo_treino_inteiro": _agreement(g_full, g_path, kg),
    }
    logger.log("interventional_vs_path", **{f"{a}_{b}": round(v, 4) for a, d in conc.items() for b, v in d.items()})

    # --- fidelidade nas mesmas condições da Etapa 4
    ref_rows = F._ref_frame(ref, len(Xf), Xf.columns)
    K = cfg["fidelity"]["k_max"]
    fid = {}
    for name, p in (("path_dependent", phif), ("intervencional", phi_i)):
        cv = {"phi_desc": F.deletion_curves(f, Xf, np.argsort(-p, axis=1), ref_rows, K),
              "phi_asc_inversa": F.deletion_curves(f, Xf, np.argsort(p, axis=1), ref_rows, K)}
        r_cmp = np.random.default_rng([seed, 8])                         # mesma permutação nos dois
        inf_m = F.infidelity_summary(F.infidelity(f, Xf, p, ref_rows, len(inf_masks["mediana"]), None,
                                                  masks=inf_masks["mediana"]), r_cmp)
        r_cmp = np.random.default_rng([seed, 9])
        inf_b = F.infidelity_summary(F.infidelity(f, Xf, p, inf_bg_rows, len(inf_masks["linha"]), None,
                                                  masks=inf_masks["linha"]), r_cmp)
        fid[name] = {"aopc_phi_desc": float(F.aopc(cv["phi_desc"]).mean()),
                     "aopc_inversa": float(F.aopc(cv["phi_asc_inversa"]).mean()),
                     "aopc_aleatoria": float(F.aopc(curves["aleatoria"]).mean()),
                     "r2_mediana": inf_m["r2_vs_identidade"], "pearson_mediana": inf_m["pearson_global"],
                     "r2_linha_treino": inf_b["r2_vs_identidade"], "pearson_linha_treino": inf_b["pearson_global"]}
    fid_tab = pd.DataFrame(fid).T
    logger.log("interventional_fidelity", **{f"{m}_{c}": round(v, 4) for m, d in fid.items() for c, v in d.items()})

    canc = {"path_dependent": cancellation(phif, feats), "intervencional": cancellation(phi_i, feats)}
    idx_rs = [feats.index(c) for c in GROUPS["valores_rs"]]
    canc_sum = {}
    for name, p in (("path_dependent", phif), ("intervencional", phi_i)):
        bruto = np.abs(p[:, idx_rs]).sum(1)                    # soma dos |phi| das features em R$
        liquido = np.abs(p[:, idx_rs].sum(1))                  # |phi| do grupo
        canc_sum[name] = {"fracao_mediana": float(np.median(canc[name])),
                          "frac_acima_1_3": float((canc[name] > 1 / 3).mean()),
                          "massa_cancelada_mediana": float(np.median(bruto - liquido)),
                          "contribuicao_liquida_mediana": float(np.median(liquido)),
                          "soma_abs_features_mediana": float(np.median(bruto))}
    logger.log("group_cancellation", **{f"{m}_{c}": round(v, 4) for m, d in canc_sum.items() for c, v in d.items()})

    return {"fundo": fundo_tab, "fidelidade": fid_tab, "concordancia": conc, "cancelamento": canc_sum,
            "phi0_treino_inteiro": float(phi0_full[0]), "tempo_treino_inteiro_s": t_full,
            "bg_main_idx": bg_idx, "phi_main": phi_i, "phi0_main": phi0_i}


def run_groups(model, cat, feats, X_train, X_test, phi, sel_pos, idx_f, bg_idx, f, cfg, logger, seed):
    """Shapley por grupos (grupo = jogador) x soma do path-dependent nos mesmos grupos."""
    threads = cfg["model"]["thread_count"]
    bg = X_train.iloc[bg_idx].reset_index(drop=True)
    names = list(GROUPS)
    pos = np.concatenate([np.asarray(sel_pos), idx_f])
    Xg = X_test.iloc[pos].reset_index(drop=True)
    t0 = time.perf_counter()
    q, v0, vall = group_shapley(f, Xg, bg)
    dt = (time.perf_counter() - t0) / len(Xg)
    np.testing.assert_allclose(q.sum(1), vall - v0, atol=1e-9)           # eficiência
    g_path = aggregate(phi[pos], feats)
    iv = TreeShapInterventional(model, cat, threads).fit(bg)
    g_int = aggregate(iv.explain(Xg)[0], feats)
    n3 = len(sel_pos)
    agree = _agreement(q[n3:], g_path[n3:], 3)
    agree["dif_abs_max_mediana"] = float(np.median(np.abs(q[n3:] - g_path[n3:]).max(1)))
    agree["ms_por_caso"] = 1000 * dt
    agree["coalizoes"] = 2 ** len(names)
    agree["fundo"] = len(bg)
    logger.log("group_shapley", **{k: round(v, 4) if isinstance(v, float) else v for k, v in agree.items()})
    casos = []
    for j in range(n3):
        for gi, g in enumerate(names):
            casos.append({"caso_pos": int(pos[j]), "grupo": g, "path_soma": g_path[j, gi],
                          "intervencional_soma": g_int[j, gi], "grupo_como_jogador": q[j, gi]})
    return {"concordancia": agree, "casos": pd.DataFrame(casos), "phi0_intervencional": float(v0[0])}
