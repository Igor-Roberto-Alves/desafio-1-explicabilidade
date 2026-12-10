"""Orquestrador. Um comando gera figuras, tabelas e logs do relatório.

    uv run python -m xai.run_all --config configs/default.yaml [--quick]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import cases as C
from . import compare as CMP
from . import fidelity as F
from . import stability as S
from .groups import GROUP_PRETTY, GROUPS, aggregate, describe_group, group_positions
from .timing import run_timing
from .config import load_config
from .data import (check_plausible, load_manifest, load_model, prepare_features,
                   spearman_correlations, verify_hashes)
from .explain import build_main_explainer, check_additivity, raw_logodds, sigmoid
from .logging_utils import RunLogger, dump_json, environment_manifest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config, quick=args.quick)
    P = cfg["paths"]
    out = Path(P["outputs"])
    for d in ("figures", "tables", "logs"):
        (out / d).mkdir(parents=True, exist_ok=True)
    log = RunLogger(out / "logs")
    rng = np.random.default_rng(cfg["seed"])
    threads = cfg["model"]["thread_count"]

    # ---------------- Etapa 0. integridade e ambiente
    print(f"Pipeline de explicabilidade · config {args.config}{' (quick)' if args.quick else ''} · log em {log.path}")
    log.section(0, "integridade dos arquivos e ambiente")
    with log.timed("hashes"):
        verify_hashes(P, cfg["expected_sha256"])
    (out / "logs" / "run_manifest.json").write_text(dump_json(
        {"config": cfg, "environment": environment_manifest()}, indent=2, ensure_ascii=False))

    m = load_manifest(P["manifest"])
    cat = m["categorical_features"]
    feats = m["features"]
    model = load_model(P["model"], m)
    raw_df = {k: pd.read_csv(P[k]) for k in ("train", "valid", "test")}
    X = {k: prepare_features(v, m) for k, v in raw_df.items()}
    log.log("data", **{f"rows_{k}": len(v) for k, v in X.items()}, features=len(feats), trees=model.tree_count_)

    # ---------------- Etapa 1. exploração focada
    log.section(1, "exploração focada nos dados")
    plaus = {k: float(check_plausible(v, m).mean()) for k, v in X.items()}
    log.log("plausibility_original", **plaus)
    corr = spearman_correlations(X["train"])
    corr.to_csv(out / "tables" / "spearman_treino.csv")
    pairs = (corr.where(np.triu(np.ones(corr.shape, bool), 1)).stack()
             .rename("rho").reset_index().assign(abs=lambda d: d.rho.abs())
             .sort_values("abs", ascending=False).head(10))
    pairs.to_csv(out / "tables" / "top_correlacoes.csv", index=False)
    log.log("top_correlations", pairs=pairs[["level_0", "level_1", "rho"]].round(3).values.tolist())

    # ---------------- Etapa 2. explicação TreeSHAP em log-odds
    log.section(2, "explicação do teste e aditividade")
    ex = build_main_explainer(cfg, model, cat, X["train"], threads)
    log.log("explainer", main=ex.name,
            background_rows=0 if getattr(ex, "background", None) is None else len(ex.background))
    with log.timed("explain_test", n=len(X["test"])):
        phi, phi0 = ex.explain(X["test"])
    raw = raw_logodds(model, X["test"], cat, threads)
    err = check_additivity(phi, phi0, raw)
    proba = sigmoid(raw)
    np.testing.assert_allclose(proba, model.predict_proba(X["test"], thread_count=threads)[:, 1], rtol=1e-10)
    raw_train = raw_logodds(model, X["train"], cat, threads)
    log.log("additivity", max_abs_err=err, phi0=float(phi0[0]),
            mean_logodds_train=float(raw_train.mean()), p_ref=float(sigmoid(phi0[0])))
    imp = pd.Series(np.abs(phi).mean(0), index=feats).sort_values(ascending=False)
    imp.rename("mean_abs_shap_logodds").to_csv(out / "tables" / "importancia_global_teste.csv")
    log.log("global_importance_top5", top=imp.head(5).round(4).to_dict())

    # ---------------- Etapa 3. três casos
    log.section(3, "três casos e textos para leigos")
    sel = C.select_cases(proba, raw_df["test"][m["id"]], cfg["cases"]["quantiles"])
    texts = {}
    for _, r in sel.iterrows():
        i = int(r.pos)
        x = X["test"].iloc[i]
        C.plot_waterfall(phi[i], phi0[i], feats, x,
                         f"Caso {r.caso} · {r.solicitacao_id} · p = {r.proba:.1%}",
                         out / "figures" / f"waterfall_{r.caso}.png")
        texts[r.caso] = C.narrative(r.caso, x, phi[i], phi0[i], r.proba, feats)
        contrib = pd.DataFrame({"feature": feats, "valor": x.values, "phi_logodds": phi[i]}) \
            .sort_values("phi_logodds", key=np.abs, ascending=False)
        contrib.to_csv(out / "tables" / f"caso_{r.caso}.csv", index=False)
        g = aggregate(phi[[i]], feats)[0]
        C.plot_waterfall(g, phi0[i], list(GROUPS), x,
                         f"Caso {r.caso} por grupos · {r.solicitacao_id} · p = {r.proba:.1%}",
                         out / "figures" / f"waterfall_grupos_{r.caso}.png",
                         labels=[GROUP_PRETTY[n] for n in GROUPS])
        pd.DataFrame({"grupo": list(GROUPS), "phi_logodds": g,
                      "valores": [describe_group(n, x) for n in GROUPS]}) \
            .sort_values("phi_logodds", key=np.abs, ascending=False) \
            .to_csv(out / "tables" / f"caso_{r.caso}_grupos.csv", index=False)
    sel.to_csv(out / "tables" / "casos_selecionados.csv", index=False)
    (out / "tables" / "casos_textos.json").write_text(json.dumps(texts, indent=2, ensure_ascii=False))
    log.log("cases", ids=sel.solicitacao_id.tolist(), probas=sel.proba.round(4).tolist())

    f = lambda Z: raw_logodds(model, Z, cat, threads)          # noqa: E731
    resumo = {"phi0_logodds": float(phi0[0]), "p_ref": float(sigmoid(phi0[0])),
              "prevalencia_teste": float(raw_df["test"][m["target"]].mean()),
              "p_media_treino": float(sigmoid(raw_train).mean()),
              "additivity_max_err": err, "casos": sel.to_dict("records")}

    # ---------------- Etapa 4. fidelidade (amostra aleatória do teste)
    log.section(4, "fidelidade, deleção e infidelidade")
    FC = cfg["fidelity"]
    idx_f = np.sort(rng.choice(len(X["test"]), FC["n_instances"], replace=False))
    Xf = X["test"].iloc[idx_f].reset_index(drop=True)
    phif = phi[idx_f]
    ref = F.reference_values(X["train"], FC["replacement"])
    log.log("reference", **{k: str(v) for k, v in ref.items()})
    with log.timed("fidelity_deletion", n=len(Xf), k_max=FC["k_max"], n_random=FC["n_random_orders"]):
        curves = F.run_deletion(f, Xf, phif, ref, FC["k_max"], FC["n_random_orders"], rng)
    aopc_tab = pd.DataFrame({k: F.aopc(v) for k, v in curves.items() if not k.startswith("_")})
    rand_aopc_per_order = (curves["_aleatoria_todas"][:, :, [0]] - curves["_aleatoria_todas"]).mean(2).mean(1)
    aopc_sum = {
        **{f"aopc_{k}": float(v) for k, v in aopc_tab.mean().items()},
        "aopc_aleatoria_p95_entre_ordens": float(np.percentile(rand_aopc_per_order, 95)),
        "frac_instancias_phi_desc_maior_que_aleatoria": float((aopc_tab.phi_desc > aopc_tab.aleatoria).mean()),
    }
    aopc_tab.to_csv(out / "tables" / "fidelidade_aopc_por_instancia.csv", index=False)
    pd.DataFrame({k: v.mean(0) for k, v in curves.items() if not k.startswith("_")}) \
        .rename_axis("k").to_csv(out / "tables" / "fidelidade_curvas_medias.csv")
    F.plot_deletion(curves, out / "figures" / "fidelidade_delecao.png",
                    f"Curva de deleção, {len(Xf)} instâncias do teste, referência = mediana/moda do treino")
    log.log("fidelity_aopc", **{k: round(v, 4) for k, v in aopc_sum.items()})

    inf_tabs = {}
    with log.timed("fidelity_infidelity", subsets=FC["infidelity_subsets"]):
        inf_med = F.infidelity(f, Xf, phif, F._ref_frame(ref, len(Xf), Xf.columns), FC["infidelity_subsets"], rng)
        inf_tabs["mediana_treino"] = F.infidelity_summary(inf_med, rng)
        inf_masks, inf_bg_rows = {"mediana": inf_med.attrs["masks"]}, None
        if FC.get("infidelity_background"):
            inf_bg_rows = F.background_ref_rows(X["train"], len(Xf), rng)
            inf_bg = F.infidelity(f, Xf, phif, inf_bg_rows, FC["infidelity_subsets"], rng)
            inf_tabs["linha_sorteada_treino"] = F.infidelity_summary(inf_bg, rng)
            inf_masks["linha"] = inf_bg.attrs["masks"]
    pd.DataFrame(inf_tabs).T.to_csv(out / "tables" / "fidelidade_infidelidade.csv")
    for k, v in inf_tabs.items():
        log.log("fidelity_infidelity", referencia=k, **{a: round(b, 4) for a, b in v.items()})
    resumo["fidelidade"] = {"aopc": aopc_sum, "infidelidade": inf_tabs, "n_instancias": len(Xf)}

    # ---------------- Etapa 5. estabilidade
    log.section(5, "estabilidade, repetição e perturbação plausível")
    SC = cfg["stability"]
    # 5a. repetição: TreeSHAP nativo é determinístico
    reps = [ex.explain(X["test"])[0] for _ in range(SC["repeats"])]
    rep_diff = max(float(np.max(np.abs(r - phi))) for r in reps)
    phi_1thread = build_main_explainer(cfg, model, cat, X["train"], 1).explain(X["test"])[0]
    thr_diff = float(np.max(np.abs(phi_1thread - phi)))
    log.log("stability_repeat", repeats=SC["repeats"], max_abs_diff=rep_diff, max_abs_diff_1_vs_2_threads=thr_diff)

    frac_scale = X["train"][S.FRACTIONS].std()
    explain_fn = lambda Z: ex.explain(Z)                         # noqa: E731
    # 5b. seleção do ruído na VALIDAÇÃO
    idx_v = np.sort(rng.choice(len(X["valid"]), SC["n_instances"], replace=False))
    Xv = X["valid"].iloc[idx_v].reset_index(drop=True)
    phiv, _ = ex.explain(Xv)
    sweep = []
    for nf in SC["noise_grid"]:
        dfv = S.perturbation_stability(explain_fn, f, Xv, phiv, nf, SC["n_neighbors"], SC["top_k"], m, frac_scale, rng)
        sweep.append({"noise_frac": nf, **S.summarize(dfv)})
    sweep = pd.DataFrame(sweep)
    sweep.to_csv(out / "tables" / "estabilidade_validacao_ruido.csv", index=False)
    ok = sweep[sweep.delta_f_mediana <= SC["max_median_delta_f"]]
    selected = float(ok.noise_frac.max()) if len(ok) else float(sweep.noise_frac.min())
    log.log("stability_noise_selection", grid=SC["noise_grid"], selected_on_valid=selected,
            frozen_in_config=SC["noise_frac"], consistent=selected == SC["noise_frac"],
            delta_f_mediana=sweep.delta_f_mediana.round(4).tolist())
    nf = SC["noise_frac"]

    # 5c. teste com o ruído congelado: amostra aleatória + os 3 casos
    idx_t = np.sort(rng.choice(len(X["test"]), SC["n_instances"], replace=False))
    idx_all = np.concatenate([idx_t, sel.pos.to_numpy()])
    Xt = X["test"].iloc[idx_all].reset_index(drop=True)
    dft = S.perturbation_stability(explain_fn, f, Xt, phi[idx_all], nf, SC["n_neighbors"], SC["top_k"], m, frac_scale, rng,
                                   group_pos=group_positions(feats))
    t1, t2 = np.quantile(proba, [1 / 3, 2 / 3])
    p_inst = proba[idx_all]
    grupo = np.where(p_inst < t1, "risco baixo", np.where(p_inst < t2, "risco médio", "risco alto"))
    grupo = np.concatenate([grupo[:len(idx_t)], ["caso " + c for c in sel.caso]])
    dft["grupo"] = grupo[dft.inst]
    dft["mudanca"] = S.classify_changes(dft, SC["jaccard_change_thr"], SC["delta_f_change_thr"])
    dft.to_csv(out / "tables" / "estabilidade_teste_vizinhos.csv", index=False)
    by_group = dft.groupby("grupo").apply(lambda g: pd.Series(S.summarize(g)), include_groups=False)
    mix = pd.crosstab(dft.grupo, dft.mudanca, normalize="index")
    by_group = by_group.join(mix)
    by_group.to_csv(out / "tables" / "estabilidade_teste_por_grupo.csv")
    sample_df = dft[dft.inst < len(idx_t)]
    resumo["estabilidade"] = {"repeticao_max_diff": rep_diff, "threads_1_vs_2_max_diff": thr_diff,
                              "ruido_validacao": sweep.to_dict("records"), "ruido_selecionado": selected,
                              "ruido_congelado": nf, "teste_geral": S.summarize(sample_df),
                              "teste_mudancas": sample_df.mudanca.value_counts(normalize=True).to_dict(),
                              "teste_por_grupo": by_group.reset_index().to_dict("records")}
    S.plot_stability(dft.assign(grupo=pd.Categorical(dft.grupo, ["risco baixo", "risco médio", "risco alto",
                                                              "caso baixo", "caso intermediario", "caso alto"],
                                                     ordered=True)).sort_values("grupo")
                     .assign(grupo=lambda d: d.grupo.astype(str).str.replace("intermediario", "interm.")),
                     "grupo", out / "figures" / "estabilidade_perturbacao.png",
                     f"Perturbação plausível no teste (ruído {nf:.0%}, {SC['n_neighbors']} vizinhos por instância)")
    log.log("stability_test", noise_frac=nf, **{k: round(v, 4) for k, v in S.summarize(sample_df).items()})

    # ---------------- Etapa 6. tempo
    log.section(6, "tempo de execução")
    tt = run_timing(P["model"], m, X["test"], cfg, log, explainer=ex)
    tt.to_csv(out / "tables" / "tempos.csv", index=False)
    resumo["tempos"] = tt.to_dict("records")

    # ---------------- Etapas 7 e 8. comparações (geradores próprios; não alteram 0 a 6)
    # As comparações tomam o path-dependent como base; com outro método principal, ficam desligadas.
    if (ex.name == "treeshap" and "treeshap_interventional" in cfg["explainers"]["compare"]
            and FC.get("infidelity_background")):
        log.section(7, "comparação com o TreeSHAP intervencional")
        with log.timed("interventional_comparison"):
            iv = CMP.run_interventional(model, cat, feats, X["train"], Xf, phif, f, ref, curves, inf_masks,
                                        inf_bg_rows, cfg, cfg["seed"], log)
        iv["fundo"].to_csv(out / "tables" / "intervencional_fundo.csv", index=False)
        iv["fidelidade"].to_csv(out / "tables" / "intervencional_fidelidade.csv")
        log.section(8, "SHAP por grupos")
        with log.timed("group_shapley"):
            gr = CMP.run_groups(model, cat, feats, X["train"], X["test"], phi, sel.pos.to_numpy(), idx_f,
                                iv["bg_main_idx"], f, cfg, log, cfg["seed"])
        gr["casos"].assign(caso=lambda d: d.caso_pos.map(dict(zip(sel.pos, sel.caso)))) \
            .to_csv(out / "tables" / "grupos_casos_metodos.csv", index=False)
        fundo_resumo = iv["fundo"].groupby("fundo").mean(numeric_only=True).drop(columns="sorteio")
        fundo_resumo["phi0_desvio_entre_sorteios"] = iv["fundo"].groupby("fundo").phi0.std()
        resumo["intervencional"] = {
            "fundo_por_tamanho": fundo_resumo.reset_index().to_dict("records"),
            "phi0_treino_inteiro": iv["phi0_treino_inteiro"],
            "concordancia_com_path": iv["concordancia"], "fidelidade": iv["fidelidade"].to_dict("index"),
            "cancelamento_grupo_valores_rs": iv["cancelamento"]}
        resumo["grupos"] = {"definicao": GROUPS, "shapley_grupo_vs_soma_path": gr["concordancia"],
                            "phi0_intervencional_fundo_principal": gr["phi0_intervencional"]}
    resumo["ambiente"] = environment_manifest()
    (out / "tables" / "resumo.json").write_text(dump_json(resumo, indent=2, ensure_ascii=False))
    log.section("fim", "resultados gravados")
    log.log("done", outputs=str(out), log=str(log.path))


if __name__ == "__main__":
    main()
