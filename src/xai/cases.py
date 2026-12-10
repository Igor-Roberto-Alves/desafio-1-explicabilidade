"""Etapa 3. Seleção reproduzível dos três casos, waterfall e texto para leigos."""
from __future__ import annotations

import numpy as np
import pandas as pd

LABELS = ["baixo", "intermediario", "alto"]

# Nomes legíveis para o texto ao leigo
PRETTY = {
    "receita_mensal": "receita mensal",
    "variacao_receita_3m": "variação da receita em 3 meses",
    "volatilidade_receita_6m": "instabilidade da receita",
    "tempo_atividade_meses": "tempo de atividade",
    "margem_liquida": "margem de lucro",
    "saldo_medio": "saldo médio em conta",
    "despesas_fixas_mensais": "despesas fixas",
    "divida_atual": "dívida atual",
    "comprometimento_receita": "parte da receita já comprometida com dívidas",
    "percentual_vendas_cartao": "participação do cartão nas vendas",
    "taxa_chargeback_90d": "taxa de contestações (chargeback)",
    "atrasos_12m": "atrasos nos últimos 12 meses",
    "consultas_credito_6m": "consultas de crédito recentes",
    "valor_solicitado": "valor solicitado",
    "prazo_meses": "prazo",
    "ticket_medio": "ticket médio",
    "relacionamento_meses": "tempo de relacionamento",
    "setor": "setor",
    "canal_origem": "canal de origem",
}


def select_cases(proba: np.ndarray, ids: pd.Series, quantiles=(0.05, 0.5, 0.95)) -> pd.DataFrame:
    """Para cada quantil q da probabilidade prevista no teste, a instância mais próxima.
    Empates resolvidos pelo menor índice (determinístico)."""
    rows = []
    for lab, q in zip(LABELS, quantiles):
        target = float(np.quantile(proba, q))
        i = int(np.argmin(np.abs(proba - target)))
        rows.append({"caso": lab, "quantil": q, "alvo_quantil": target,
                     "pos": i, "solicitacao_id": ids.iloc[i], "proba": float(proba[i])})
    return pd.DataFrame(rows)


def fmt_value(name: str, v) -> str:
    if isinstance(v, str):
        return v
    if name in ("receita_mensal", "saldo_medio", "despesas_fixas_mensais", "divida_atual",
                "valor_solicitado", "ticket_medio"):
        return f"R$ {v:,.0f}".replace(",", ".")
    if name in ("variacao_receita_3m", "volatilidade_receita_6m", "margem_liquida",
                "comprometimento_receita", "percentual_vendas_cartao", "taxa_chargeback_90d"):
        return f"{100 * v:.1f}%"
    return f"{v:g}"


def sequential_pp(phi_row: np.ndarray, phi0: float, order: np.ndarray) -> np.ndarray:
    """Pontos percentuais ao aplicar as contribuições na ordem dada (depende da ordem)."""
    z = phi0 + np.concatenate([[0.0], np.cumsum(phi_row[order])])
    p = 1 / (1 + np.exp(-z))
    return np.diff(p) * 100


def narrative(case: str, x: pd.Series, phi_row: np.ndarray, phi0: float, proba: float,
              feature_names: list[str], top: int = 3, min_abs: float = 0.05) -> str:
    """Texto para leigos montado com os GRUPOS de features (`groups.aggregate`).

    Listar features monetárias isoladas repetiria o artefato da razão (por exemplo,
    "o valor pedido reduziu o risco"); somadas no grupo, a divisão interna não aparece.
    Só entram grupos com |phi| >= min_abs (log-odds), no máximo `top` por sentido.
    """
    from .groups import GROUP_SHORT, GROUPS, aggregate, describe_group

    names = list(GROUPS)
    g = aggregate(phi_row[None, :], feature_names)[0]
    order = np.argsort(-np.abs(g))
    up = [i for i in order if g[i] >= min_abs][:top]
    down = [i for i in order if g[i] <= -min_abs][:top]

    def lst(idx):
        items = [f"{GROUP_SHORT[names[i]]} ({describe_group(names[i], x, short=True)})" for i in idx]
        return "; ".join(items) if items else "nenhum fator com peso relevante"

    pct = lambda v: f"{100 * v:.1f}%".replace(".", ",")          # noqa: E731
    head = f"Caso de risco {case}: o" if case else "O"
    return (
        f"{head} modelo estima {pct(proba)} de chance de atraso acima de 30 dias em 90 dias "
        f"(referência: {pct(1 / (1 + np.exp(-phi0)))}). Pesaram para cima: {lst(up)}. "
        f"Pesaram para baixo: {lst(down)}. Os valores em reais entram juntos porque o modelo os lê "
        f"em relação à receita. Isso mostra como o modelo pondera os dados; não é certeza nem diz o "
        f"que mudar."
    )


def plot_waterfall(phi_row, phi0, feature_names, x_row, title, out_path, top: int = 8, labels=None):
    """Waterfall em log-odds. `labels` (um por posição de phi_row) substitui os rótulos
    "feature = valor", por exemplo para os grupos."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    idx = np.argsort(-np.abs(phi_row))
    shown, rest = idx[:top], idx[top:]
    vals = list(phi_row[shown]) + ([phi_row[rest].sum()] if len(rest) else [])
    if labels is None:
        labels = [f"{feature_names[i]} = {fmt_value(feature_names[i], x_row.iloc[i])}" for i in shown]
    else:
        labels = [labels[i] for i in shown]
    if len(rest):
        labels.append(f"outras {len(rest)} features")
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(vals) + 1.6))
    cur = phi0
    for k, (v, lab) in enumerate(zip(vals, labels)):
        ax.barh(k, v, left=cur, color="#d62728" if v > 0 else "#1f77b4")
        ax.text(cur + v, k, f" {v:+.2f}", va="center", ha="left" if v > 0 else "right", fontsize=8)
        cur += v
    cum = phi0 + np.concatenate([[0.0], np.cumsum(vals)])
    lo, hi = cum.min(), cum.max()
    pad = 0.15 * (hi - lo + 1e-9)
    ax.set_xlim(lo - pad, hi + pad)
    ax.set_yticks(range(len(vals)), labels, fontsize=8)
    ax.invert_yaxis()
    ax.axvline(phi0, color="gray", ls="--", lw=0.8)
    ax.axvline(cur, color="black", lw=0.8)
    p0, pf = 1 / (1 + np.exp(-phi0)), 1 / (1 + np.exp(-cur))
    ax.set_xlabel(f"log-odds   (referência {phi0:.2f} → p={p0:.1%};  previsão {cur:.2f} → p={pf:.1%})")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
