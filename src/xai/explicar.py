"""Explica uma ou mais solicitações pelo ID, com o método de `explainers.main` da configuração
(TreeSHAP path-dependent em `configs/default.yaml`).

    uv run python -m xai.explicar --id S0006518
    uv run python -m xai.explicar --id S0006518 S0017059 --top 8 --figuras outputs/demo
    make explain ID=S0006518

Procura o ID em treino, validação e teste e avisa quando não é do teste: o modelo foi
treinado com o treino e as escolhas do método usaram a validação.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import cases as C
from .config import load_config
from .data import load_manifest, load_model, prepare_features, verify_hashes
from .explain import build_main_explainer, check_additivity, raw_logodds, sigmoid
from .groups import GROUP_PRETTY, GROUPS, aggregate, describe_group

SPLITS = {"train": "treino", "valid": "validação", "test": "teste"}


def _n(v: float) -> str:
    return f"{v:+.2f}".replace(".", ",").replace("-", "−")


def _p(v: float) -> str:
    return f"{100 * v:.1f}%".replace(".", ",")


def find_rows(ids: list[str], paths: dict, id_col: str) -> pd.DataFrame:
    found = []
    for key, label in SPLITS.items():
        frame = pd.read_csv(paths[key])
        hit = frame[frame[id_col].isin(ids)].assign(_conjunto=label)
        found.append(hit)
    out = pd.concat(found, ignore_index=True)
    missing = sorted(set(ids) - set(out[id_col]))
    if missing:
        raise SystemExit(f"ID não encontrado em treino, validação ou teste: {', '.join(missing)}")
    return out.set_index(id_col).loc[ids].reset_index()


def report(sid: str, conjunto: str, x: pd.Series, phi: np.ndarray, phi0: float, f: float,
           feats: list[str], top: int) -> str:
    g = aggregate(phi[None, :], feats)[0]
    names = list(GROUPS)
    lines = [f"Solicitação {sid} ({conjunto}) · risco previsto {_p(sigmoid(f))} (log-odds {_n(f)})",
             f"Referência φ₀ = {_n(phi0)} log-odds ({_p(sigmoid(phi0))}). Contribuições em log-odds, não em pontos percentuais."]
    if conjunto != "teste":
        lines.append(f"Aviso: solicitação da {conjunto}; "
                     + ("o modelo foi treinado com ela." if conjunto == "treino"
                        else "esse conjunto foi usado nas escolhas do método."))
    lines += ["", "Por grupo (soma dos φ das features do grupo):"]
    for i in np.argsort(-np.abs(g)):
        lines.append(f"  {_n(g[i]):>6}  {GROUP_PRETTY[names[i]]}: {describe_group(names[i], x)}")
    lines += ["", f"Por feature (as {top} maiores em |φ|; dentro de \"valores em reais\" a divisão é instável):"]
    for i in np.argsort(-np.abs(phi))[:top]:
        lines.append(f"  {_n(phi[i]):>6}  {feats[i]} = {C.fmt_value(feats[i], x.iloc[i])}")
    lines += ["", "Para quem não conhece o método:", "  " + C.narrative("", x, phi, phi0, sigmoid(f), feats)]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--id", nargs="+", required=True, help="um ou mais solicitacao_id")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--top", type=int, default=6)
    ap.add_argument("--figuras", help="pasta para salvar os waterfalls (por feature e por grupo)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    P = cfg["paths"]
    verify_hashes(P, cfg["expected_sha256"])
    m = load_manifest(P["manifest"])
    feats, cat = m["features"], m["categorical_features"]
    model = load_model(P["model"], m)
    rows = find_rows(args.id, P, m["id"])
    X = prepare_features(rows, m)
    threads = cfg["model"]["thread_count"]
    X_train = prepare_features(pd.read_csv(P["train"]), m)
    ex = build_main_explainer(cfg, model, cat, X_train, threads)
    print(f"Método: {ex.name} (explainers.main em {args.config})\n")
    phi, phi0 = ex.explain(X)
    raw = raw_logodds(model, X, cat, threads)
    check_additivity(phi, phi0, raw)

    out = Path(args.figuras) if args.figuras else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for i, sid in enumerate(rows[m["id"]]):
        x = X.iloc[i]
        print(report(sid, rows["_conjunto"].iloc[i], x, phi[i], phi0[i], raw[i], feats, args.top))
        print()
        if out:
            title = f"{sid} · p = {sigmoid(raw[i]):.1%}"
            C.plot_waterfall(phi[i], phi0[i], feats, x, title, out / f"waterfall_{sid}.png")
            C.plot_waterfall(aggregate(phi[[i]], feats)[0], phi0[i], list(GROUPS), x, title + " · por grupos",
                             out / f"waterfall_grupos_{sid}.png", labels=[GROUP_PRETTY[n] for n in GROUPS])
            print(f"Figuras em {out}/waterfall_{sid}.png e waterfall_grupos_{sid}.png\n")


if __name__ == "__main__":
    main()
