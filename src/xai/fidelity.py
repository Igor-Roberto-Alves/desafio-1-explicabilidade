"""Etapa 4. Fidelidade da explicação ao MODELO.

Dois critérios quantitativos, ambos em log-odds:

1. Curva de deleção / AOPC. Substitui as k features mais importantes segundo a
   explicação por um valor de referência do TREINO e mede a queda de f(x).
   Compara a ordem da explicação com ordens aleatórias e com a ordem inversa.
2. Infidelidade por subconjuntos. Para subconjuntos aleatórios S, compara a
   queda prevista pela explicação, sum_{i in S} phi_i, com a queda real
   f(x) - f(x com S substituído pela referência).

O que mede: se a explicação ordena/quantifica bem o efeito de "retirar" features
segundo um procedimento de substituição escolhido. O que NÃO mede: verdade no mundo
real, utilidade para pessoas, causalidade. Hipóteses: a referência de substituição
é razoável e o modelo é avaliado em pontos possivelmente fora da distribuição
(features correlacionadas são alteradas isoladamente). A referência implícita do
TreeSHAP path-dependent (cobertura das folhas no treino) NÃO é a mediana usada aqui,
então mesmo uma explicação perfeita para sua própria definição não zera o erro.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# ---------------------------------------------------------------- referência
def reference_values(X_train: pd.DataFrame, how: str = "median") -> pd.Series:
    """Mediana para numéricas (inteiros arredondados) e moda para categóricas, do TREINO."""
    ref = {}
    for c in X_train.columns:
        s = X_train[c]
        if pd.api.types.is_numeric_dtype(s):
            v = s.median()
            ref[c] = int(round(v)) if pd.api.types.is_integer_dtype(s) else float(v)
        else:
            ref[c] = s.mode().iloc[0]
    # prazo é discreto {6,12,18,24}: a mediana já pertence ao conjunto (verificado no log)
    return pd.Series(ref, dtype=object)


def _replace(X: pd.DataFrame, mask: np.ndarray, ref_rows: pd.DataFrame) -> pd.DataFrame:
    """Linhas de X com as colunas marcadas em `mask` (n, d) trocadas por `ref_rows` (n, d)."""
    out = X.copy()
    for j, c in enumerate(X.columns):
        m = mask[:, j]
        if m.any():
            out.loc[m, c] = ref_rows[c].to_numpy()[m]
    return out.astype(X.dtypes.to_dict())


def _ref_frame(ref: pd.Series, n: int, columns) -> pd.DataFrame:
    return pd.DataFrame({c: [ref[c]] * n for c in columns})


# ---------------------------------------------------------------- deleção
def deletion_curves(f, X: pd.DataFrame, orders: np.ndarray, ref_rows: pd.DataFrame, k_max: int) -> np.ndarray:
    """f(x^(k)) para k=0..k_max. `orders` (n, d) dá a ordem de remoção por instância.
    Retorna (n, k_max+1) em log-odds."""
    n, d = orders.shape
    curves = np.empty((n, k_max + 1))
    mask = np.zeros((n, d), bool)
    curves[:, 0] = f(X)
    rows = np.arange(n)
    for k in range(1, k_max + 1):
        mask[rows, orders[:, k - 1]] = True
        curves[:, k] = f(_replace(X, mask, ref_rows))
    return curves


def aopc(curves: np.ndarray) -> np.ndarray:
    """Area Over the Perturbation Curve por instância: média_k [f(x) - f(x^(k))], k=0..K."""
    return (curves[:, [0]] - curves).mean(1)


def run_deletion(f, X, phi, ref, k_max, n_random, rng):
    """Curvas para as ordens: phi decrescente (MoRF, mais aumenta o risco primeiro),
    |phi| decrescente, phi crescente (inversa) e aleatórias."""
    n, d = phi.shape
    ref_rows = _ref_frame(ref, n, X.columns)
    orders = {
        "phi_desc": np.argsort(-phi, axis=1),
        "abs_phi_desc": np.argsort(-np.abs(phi), axis=1),
        "phi_asc_inversa": np.argsort(phi, axis=1),
    }
    curves = {name: deletion_curves(f, X, o, ref_rows, k_max) for name, o in orders.items()}
    rand = []
    for _ in range(n_random):
        o = np.argsort(rng.random((n, d)), axis=1)
        rand.append(deletion_curves(f, X, o, ref_rows, k_max))
    curves["aleatoria"] = np.mean(rand, axis=0)          # média sobre ordens, por instância
    curves["_aleatoria_todas"] = np.stack(rand)          # (R, n, K+1) para a banda
    return curves


# ---------------------------------------------------------------- infidelidade
def infidelity(f, X, phi, ref_rows: pd.DataFrame, n_subsets: int, rng, masks=None) -> pd.DataFrame:
    """Para cada instância e subconjunto S (cada feature entra com prob. 1/2):
    previsto = sum_{i in S} phi_i ; real = f(x) - f(x_{S <- ref}).
    `ref_rows` (n, d) permite referência fixa (mediana) ou amostrada do treino.
    `masks` reutiliza os subconjuntos de outra chamada (comparar métodos nos mesmos S);
    os usados ficam em `df.attrs["masks"]`."""
    n, d = phi.shape
    f0 = f(X)
    recs, used = [], []
    for s in range(n_subsets):
        mask = masks[s] if masks is not None else rng.random((n, d)) < 0.5
        used.append(mask)
        fs = f(_replace(X, mask, ref_rows))
        recs.append(pd.DataFrame({"inst": np.arange(n), "subset": s, "size": mask.sum(1),
                                  "previsto": (phi * mask).sum(1), "real": f0 - fs}))
    out = pd.concat(recs, ignore_index=True)
    out.attrs["masks"] = used
    return out


def infidelity_summary(df: pd.DataFrame, rng) -> dict:
    prev, real = df["previsto"].to_numpy(), df["real"].to_numpy()
    # linha de base: atribuições embaralhadas entre instâncias mantêm a escala mas perdem a informação local
    perm = rng.permutation(len(prev))
    per_inst = df.groupby("inst").apply(lambda g: np.corrcoef(g.previsto, g.real)[0, 1], include_groups=False)
    return {
        "pearson_global": float(np.corrcoef(prev, real)[0, 1]),
        "pearson_por_instancia_mediana": float(np.nanmedian(per_inst)),
        "mse": float(np.mean((prev - real) ** 2)),
        "mse_linha_base_embaralhada": float(np.mean((prev[perm] - real) ** 2)),
        "var_real": float(np.var(real)),
        "r2_vs_identidade": float(1 - np.mean((prev - real) ** 2) / np.var(real)),
    }


def background_ref_rows(X_train: pd.DataFrame, n: int, rng) -> pd.DataFrame:
    """Uma linha do treino sorteada por instância: referência 'intervencional' amostrada."""
    idx = rng.integers(0, len(X_train), n)
    return X_train.iloc[idx].reset_index(drop=True)


# ---------------------------------------------------------------- figura
def plot_deletion(curves: dict, out_path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    K = curves["phi_desc"].shape[1] - 1
    ks = np.arange(K + 1)
    fig, ax = plt.subplots(figsize=(6.5, 4))
    styles = {"phi_desc": ("ordem por φ (maior primeiro)", "#d62728"),
              "abs_phi_desc": ("ordem por |φ|", "#ff7f0e"),
              "phi_asc_inversa": ("ordem inversa (menor φ primeiro)", "#1f77b4")}
    for name, (lab, col) in styles.items():
        ax.plot(ks, curves[name].mean(0), marker="o", ms=3, label=lab, color=col)
    allr = curves["_aleatoria_todas"].mean(1)              # (R, K+1): média sobre instâncias por ordem
    ax.plot(ks, allr.mean(0), color="gray", label="ordem aleatória (média)")
    ax.fill_between(ks, np.percentile(allr, 5, 0), np.percentile(allr, 95, 0), color="gray", alpha=0.25,
                    label="aleatória, faixa 5–95%")
    ax.set_xlabel("k features substituídas pela referência do treino")
    ax.set_ylabel("log-odds médio previsto")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
