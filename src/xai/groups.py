"""Explicação por grupos de features.

Motivação: o dicionário define despesas, dívida e valor solicitado em relação à receita,
e o saldo também é lido em relação a ela. Com essas features separadas, o SHAP reparte
o efeito de uma razão entre numerador e denominador e produz sinais enganosos (por
exemplo, "pedir R$ 7 mil reduz o risco"). Juntando as features monetárias num grupo, a
divisão interna deixa de importar.

Duas formas de calcular a contribuição de um grupo:
- `aggregate`: soma dos phi das features do grupo. Custo zero, mesma referência do
  método principal, aditividade preservada. É a usada nos textos para leigos.
- `group_shapley`: o grupo é UM jogador. Valor de Shapley exato sobre os G grupos
  (2^G coalizões), com v(S) = média de f sobre um fundo do treino em que só os grupos de
  S têm os valores do cliente (jogo intervencional). Serve de verificação independente.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Grupos definidos a priori pelo significado no dicionário e pelas correlações do treino
# (receita-despesas 0,91; receita-valor 0,83; receita-saldo 0,76).
GROUPS: dict[str, list[str]] = {
    "valores_rs": ["receita_mensal", "saldo_medio", "despesas_fixas_mensais", "divida_atual",
                   "valor_solicitado"],
    "comprometimento": ["comprometimento_receita"],
    "historico_credito": ["atrasos_12m", "consultas_credito_6m"],
    "tendencia_receita": ["variacao_receita_3m", "volatilidade_receita_6m"],
    "margem": ["margem_liquida"],
    "perfil_vendas": ["percentual_vendas_cartao", "taxa_chargeback_90d", "ticket_medio"],
    "maturidade": ["tempo_atividade_meses", "relacionamento_meses"],
    "contrato_origem": ["prazo_meses", "setor", "canal_origem"],
}

GROUP_PRETTY = {
    "valores_rs": "valores do negócio em reais, vistos em conjunto",
    "comprometimento": "parte da receita já comprometida com dívidas",
    "historico_credito": "histórico de crédito",
    "tendencia_receita": "tendência da receita",
    "margem": "margem de lucro",
    "perfil_vendas": "perfil das vendas",
    "maturidade": "tempo de atividade e de relacionamento",
    "contrato_origem": "prazo, setor e canal",
}

# Nomes curtos para o texto ao leigo
GROUP_SHORT = {
    "valores_rs": "valores em reais",
    "comprometimento": "receita comprometida com dívidas",
    "historico_credito": "histórico de crédito",
    "tendencia_receita": "tendência da receita",
    "margem": "margem de lucro",
    "perfil_vendas": "perfil das vendas",
    "maturidade": "tempo de atividade",
    "contrato_origem": "prazo, setor e canal",
}


def _brl(v: float) -> str:
    return f"R$ {v:,.0f}".replace(",", ".")


def _pct(v: float, nd: int = 1) -> str:
    return f"{100 * v:.{nd}f}%".replace(".", ",")


def _num(v: float, nd: int = 1) -> str:
    return f"{v:.{nd}f}".replace(".", ",")


def _trend(v: float) -> str:
    if abs(v) < 0.005:
        return "receita estável em 3 meses"
    return f"{'queda' if v < 0 else 'alta'} de {_pct(abs(v), 0)} em 3 meses"


def describe_group(name: str, x: pd.Series, short: bool = False) -> str:
    """Valores do cliente que compõem o grupo, em linguagem simples (`short` para o texto ao leigo)."""
    if short:
        return _describe_short(name, x)
    if name == "valores_rs":
        r = x["receita_mensal"]
        return (f"receita de {_brl(r)} por mês, saldo de {_brl(x['saldo_medio'])}, "
                f"dívida de {_brl(x['divida_atual'])} e pedido de {_brl(x['valor_solicitado'])}, "
                f"{_num(x['valor_solicitado'] / r)} vez a receita")
    if name == "comprometimento":
        return _pct(x["comprometimento_receita"])
    if name == "historico_credito":
        a, c = int(x["atrasos_12m"]), int(x["consultas_credito_6m"])
        return (f"{a} {'atraso' if a == 1 else 'atrasos'} em 12 meses e "
                f"{c} {'consulta' if c == 1 else 'consultas'} em 6 meses")
    if name == "tendencia_receita":
        return f"{_trend(x['variacao_receita_3m'])}, instabilidade de {_pct(x['volatilidade_receita_6m'], 0)}"
    if name == "margem":
        return _pct(x["margem_liquida"])
    if name == "perfil_vendas":
        return (f"{_pct(x['percentual_vendas_cartao'], 0)} das vendas no cartão, contestações de "
                f"{_pct(x['taxa_chargeback_90d'])}, ticket de {_brl(x['ticket_medio'])}")
    if name == "maturidade":
        return f"{int(x['tempo_atividade_meses'])} meses de atividade, {int(x['relacionamento_meses'])} de relacionamento"
    if name == "contrato_origem":
        return f"prazo de {int(x['prazo_meses'])} meses, setor {x['setor']}, canal {x['canal_origem']}"
    raise KeyError(name)


def _describe_short(name: str, x: pd.Series) -> str:
    if name == "valores_rs":
        return (f"receita de {_brl(x['receita_mensal'])}, saldo de {_brl(x['saldo_medio'])}, "
                f"pedido de {_num(x['valor_solicitado'] / x['receita_mensal'])} vez a receita")
    if name == "historico_credito":
        a, c = int(x["atrasos_12m"]), int(x["consultas_credito_6m"])
        return f"{a} {'atraso' if a == 1 else 'atrasos'} em 12 meses, {c} {'consulta' if c == 1 else 'consultas'} em 6"
    if name == "tendencia_receita":
        return _trend(x["variacao_receita_3m"])
    if name == "perfil_vendas":
        return f"{_pct(x['percentual_vendas_cartao'], 0)} no cartão, contestações de {_pct(x['taxa_chargeback_90d'])}"
    if name == "maturidade":
        return f"{int(x['tempo_atividade_meses'])} meses"
    if name == "contrato_origem":
        return f"prazo de {int(x['prazo_meses'])} meses, setor {x['setor']}"
    return describe_group(name, x)


def group_positions(features: list[str], groups: dict[str, list[str]] = GROUPS) -> np.ndarray:
    """Para cada feature, o índice do seu grupo. Falha se a partição não for exata."""
    names = list(groups)
    pos = []
    for c in features:
        owners = [i for i, g in enumerate(names) if c in groups[g]]
        if len(owners) != 1:
            raise ValueError(f"{c} pertence a {len(owners)} grupos")
        pos.append(owners[0])
    if sum(len(v) for v in groups.values()) != len(features):
        raise ValueError("grupos com features que o modelo não usa")
    return np.array(pos)


def aggregate(phi: np.ndarray, features: list[str], groups: dict[str, list[str]] = GROUPS) -> np.ndarray:
    """(n, d) -> (n, G): soma dos phi dentro de cada grupo."""
    pos = group_positions(features, groups)
    out = np.zeros((phi.shape[0], len(groups)))
    for j, g in enumerate(pos):
        out[:, g] += phi[:, j]
    return out


def cancellation(phi: np.ndarray, features: list[str], group: str = "valores_rs") -> np.ndarray:
    """Fração da massa de atribuição do grupo que se cancela internamente:
    (soma |phi_i| - |soma phi_i|) / soma |phi_i|. 0 = todos com o mesmo sinal."""
    idx = [features.index(c) for c in GROUPS[group]]
    a = np.abs(phi[:, idx]).sum(1)
    return np.where(a > 0, (a - np.abs(phi[:, idx].sum(1))) / np.where(a > 0, a, 1), 0.0)


def _coalitions(k: int) -> np.ndarray:
    """(2^k, k) booleano; a linha s tem o bit i ligado se o grupo i está revelado."""
    return ((np.arange(2 ** k)[:, None] >> np.arange(k)) & 1).astype(bool)


def _shapley_weights(k: int) -> np.ndarray:
    return np.array([math.factorial(s) * math.factorial(k - s - 1) / math.factorial(k) for s in range(k)])


def group_shapley(f, X: pd.DataFrame, background: pd.DataFrame, groups: dict[str, list[str]] = GROUPS,
                  chunk: int = 8):
    """Shapley exato com grupos como jogadores, jogo intervencional.

    v(S) = média sobre o fundo de f(x_S, z_resto). Retorna (phi (n, G), v0 (n,), v_all (n,)),
    com phi.sum(1) == v_all - v0 (eficiência) e v_all == f(x).
    """
    features = list(X.columns)
    pos = group_positions(features, groups)
    k, B = len(groups), len(background)
    M = _coalitions(k)
    colmask = M[:, pos]                                   # (2^k, d)
    size = M.sum(1)
    w = _shapley_weights(k)
    bg = {c: background[c].to_numpy() for c in features}
    dtypes = X.dtypes.to_dict()
    phis, v0s, vall = [], [], []
    for start in range(0, len(X), chunk):
        part = X.iloc[start:start + chunk]
        data = {c: np.concatenate([np.where(colmask[:, j][:, None], part[c].iloc[r], bg[c][None, :]).ravel()
                                   for r in range(len(part))])
                for j, c in enumerate(features)}
        fz = np.asarray(f(pd.DataFrame(data).astype(dtypes))).reshape(len(part), 2 ** k, B).mean(2)
        for v in fz:
            phi = np.zeros(k)
            for i in range(k):
                without = np.where(~M[:, i])[0]
                phi[i] = (w[size[without]] * (v[without + (1 << i)] - v[without])).sum()
            phis.append(phi)
            v0s.append(v[0])
            vall.append(v[-1])
    return np.array(phis), np.array(v0s), np.array(vall)
