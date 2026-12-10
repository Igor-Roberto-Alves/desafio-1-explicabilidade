"""Etapa 5. Estabilidade por perturbação plausível (e repetição).

TreeSHAP nativo é determinístico. Repeti-lo dá resultados idênticos, o que NÃO
garante estabilidade a pequenas mudanças da entrada. Por isso o foco é a perturbação.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from .data import BOUNDS, MONETARY, RATIO_BOUNDS, check_plausible

FRACTIONS = ["variacao_receita_3m", "volatilidade_receita_6m", "margem_liquida",
             "comprometimento_receita", "percentual_vendas_cartao", "taxa_chargeback_90d"]
FIXED = ["setor", "canal_origem", "prazo_meses", "atrasos_12m", "consultas_credito_6m"]


def plausible_neighbor(x: pd.Series, noise_frac: float, rng, frac_scale: pd.Series) -> pd.Series:
    """Vizinho plausível de x.

    - monetárias: ruído multiplicativo  v * (1 + N(0, noise_frac))
    - frações: ruído aditivo N(0, noise_frac * escala da feature no treino)
    - meses (atividade, relacionamento): +-1 mês com probabilidade noise_frac*10
    - categorias, prazo, contagens de atrasos e consultas ficam FIXAS (mudanças discretas
      não são "pequenas")
    Depois reimpõe os limites e as relações explícitas do dicionário.
    """
    xt = x.copy()
    for c in MONETARY:
        xt[c] = x[c] * (1 + rng.normal(0, noise_frac))
    for c in FRACTIONS:
        xt[c] = x[c] + rng.normal(0, noise_frac * frac_scale[c])
    for c in ("tempo_atividade_meses", "relacionamento_meses"):
        if rng.random() < min(1.0, noise_frac * 10):
            xt[c] = x[c] + rng.choice([-1, 1])
    # limites
    for c, (lo, hi) in BOUNDS.items():
        xt[c] = float(np.clip(xt[c], lo, hi))
    r = xt["receita_mensal"]
    for c, (lo, hi) in RATIO_BOUNDS.items():
        xt[c] = float(np.clip(xt[c], lo * r, hi * r))
    xt["saldo_medio"] = max(xt["saldo_medio"], 0.01 * r)
    xt["tempo_atividade_meses"] = int(np.clip(round(xt["tempo_atividade_meses"]), 6, 240))
    xt["relacionamento_meses"] = int(np.clip(round(xt["relacionamento_meses"]), 0, xt["tempo_atividade_meses"]))
    return xt


def neighbors(x: pd.Series, n: int, noise_frac: float, rng, frac_scale, manifest) -> pd.DataFrame:
    nb = pd.DataFrame([plausible_neighbor(x, noise_frac, rng, frac_scale) for _ in range(n)])
    nb = nb.astype(x.to_frame().T.infer_objects().dtypes.to_dict())
    assert check_plausible(nb, manifest).all(), "vizinho implausível gerado"
    return nb


def rank_spearman(a: np.ndarray, b: np.ndarray) -> float:
    return float(spearmanr(np.abs(a), np.abs(b)).statistic)


def topk_jaccard(a: np.ndarray, b: np.ndarray, k: int) -> float:
    ta, tb = set(np.argsort(-np.abs(a))[:k]), set(np.argsort(-np.abs(b))[:k])
    return len(ta & tb) / len(ta | tb)


def perturbation_stability(explain, f, X: pd.DataFrame, phi: np.ndarray, noise_frac: float,
                           n_neighbors: int, top_k: int, manifest, frac_scale, rng,
                           group_pos: np.ndarray | None = None, top_k_groups: int = 3) -> pd.DataFrame:
    """Para cada instância de X gera vizinhos plausíveis e compara a explicação.

    explain(X) -> (phi, phi0); f(X) -> log-odds. Retorna uma linha por vizinho com
    spearman (|phi|), jaccard top-k, variação relativa L1 e |delta f| em log-odds.
    Com `group_pos` (grupo de cada feature), mede também a explicação somada por grupo.
    """
    X = X.reset_index(drop=True)
    nbs, owner = [], []
    for i in range(len(X)):
        nb = neighbors(X.iloc[i], n_neighbors, noise_frac, rng, frac_scale, manifest)
        nbs.append(nb)
        owner += [i] * n_neighbors
    NB = pd.concat(nbs, ignore_index=True)
    phi_nb, _ = explain(NB)
    f_x, f_nb = f(X), f(NB)
    owner = np.asarray(owner)
    if group_pos is not None:
        G = np.zeros((phi.shape[1], group_pos.max() + 1))
        G[np.arange(phi.shape[1]), group_pos] = 1.0
        gphi, gphi_nb = phi @ G, phi_nb @ G
    recs = []
    for r in range(len(NB)):
        i = owner[r]
        a, b = phi[i], phi_nb[r]
        rec = {
            "inst": i,
            "spearman_abs_phi": rank_spearman(a, b),
            "jaccard_topk": topk_jaccard(a, b, top_k),
            "var_rel_l1": float(np.abs(a - b).sum() / np.abs(a).sum()),
            "delta_f_logodds": float(abs(f_x[i] - f_nb[r])),
            "top1_igual": bool(np.argmax(np.abs(a)) == np.argmax(np.abs(b))),
        }
        if group_pos is not None:
            ga, gb = gphi[i], gphi_nb[r]
            rec["jaccard_topk_grupos"] = topk_jaccard(ga, gb, top_k_groups)
            rec["top1_grupo_igual"] = bool(np.argmax(np.abs(ga)) == np.argmax(np.abs(gb)))
        recs.append(rec)
    return pd.DataFrame(recs)


def classify_changes(df: pd.DataFrame, jacc_thr: float = 0.6, df_thr: float = 0.10) -> pd.Series:
    """Rótulo por vizinho.
    - estavel: top-k quase igual
    - esperada: explicação mudou E a previsão mudou (|delta f| >= df_thr)
    - problematica: explicação mudou com previsão praticamente igual
    """
    changed = df["jaccard_topk"] < jacc_thr
    out = np.where(~changed, "estavel", np.where(df["delta_f_logodds"] >= df_thr, "esperada", "problematica"))
    return pd.Series(out, index=df.index)


def summarize(df: pd.DataFrame) -> dict:
    extra = {}
    if "jaccard_topk_grupos" in df:
        extra = {"jaccard_topk_grupos_medio": float(df.jaccard_topk_grupos.mean()),
                 "top1_grupo_igual_frac": float(df.top1_grupo_igual.mean())}
    return extra | {
        "spearman_mediana": float(df.spearman_abs_phi.median()),
        "spearman_p10": float(df.spearman_abs_phi.quantile(0.10)),
        "jaccard_topk_medio": float(df.jaccard_topk.mean()),
        "var_rel_l1_mediana": float(df.var_rel_l1.median()),
        "var_rel_l1_p90": float(df.var_rel_l1.quantile(0.90)),
        "delta_f_mediana": float(df.delta_f_logodds.median()),
        "delta_f_p90": float(df.delta_f_logodds.quantile(0.90)),
        "top1_igual_frac": float(df.top1_igual.mean()),
    }


def plot_stability(df: pd.DataFrame, group_col: str, out_path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = list(dict.fromkeys(df[group_col]))
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4))
    for ax, (col, lab) in zip(axes, [("spearman_abs_phi", "Spearman de |φ|"),
                                     ("var_rel_l1", "‖Δφ‖₁ / ‖φ‖₁"),
                                     ("delta_f_logodds", "|Δf| da previsão (log-odds)")]):
        ax.boxplot([df.loc[df[group_col] == g, col] for g in groups], tick_labels=groups, showfliers=False)
        ax.set_title(lab, fontsize=9)
        ax.tick_params(labelsize=8)
        ax.tick_params(axis="x", labelrotation=35)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
