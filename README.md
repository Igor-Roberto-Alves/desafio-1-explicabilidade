# Desafio 1 · Explicabilidade de risco de crédito

> CloudWalk × IMPA Tech: estágio em HPC, MLOps e AI Research.
> Relatório de 2 páginas: [`REPORT.md`](REPORT.md) ([PDF](REPORT.pdf)).
> Documentação completa, com o raciocínio de cada etapa: [`DOCUMENTACAO.pdf`](DOCUMENTACAO.pdf).

## Overview
**Pergunta:** uma explicação local representa bem o classificador CatBoost de risco de crédito entregue, permanece
estável e custa pouco? O modelo é usado como veio; nada é retreinado.

**Método:** TreeSHAP path-dependent nativo do CatBoost, em log-odds, avaliado por fidelidade (deleção e
infidelidade), estabilidade (perturbação plausível) e tempo. Os textos para leigos usam **grupos de features**,
porque as features em reais são definidas em relação à receita e, separadas, recebem sinais enganosos.

**Resultados em três linhas:** a explicação reproduz o modelo exatamente (erro 6·10⁻¹⁵) e ordena bem o que importa
(AOPC 1,11 contra 0,13 ao acaso); é estável a ruído plausível de 5% (top-5 com Jaccard 0,93) e custa ~6 ms por caso.
O TreeSHAP intervencional tem a mesma fidelidade, mas muda a feature principal em 18% dos casos; por grupo, os dois
concordam em 90%.

## Architecture
```
data/raw ──► data.py ──► explain.py ──┬─► cases.py      3 casos, waterfalls, texto para leigos por grupos
 modelo e    carga,      path-dep. e   ├─► fidelity.py   deleção/AOPC, infidelidade
 CSVs        domínios    intervenc.    ├─► stability.py  repetição, perturbação plausível
                           │           ├─► timing.py     preparação × explicação
                       groups.py ──────┴─► compare.py    intervencional × path-dependent, Shapley por grupos
         run_all.py orquestra as etapas 0 a 8 ──► outputs/{figures,tables,logs} ──► REPORT.md
         explicar.py explica qualquer solicitação pelo ID
```
| Módulo | Responsabilidade |
|---|---|
| `config.py` | lê `configs/*.yaml` (com `extends:`) e aplica o modo `--quick` |
| `logging_utils.py` | log JSON Lines por etapa e manifesto do ambiente |
| `data.py` | modelo, dados, SHA-256, contrato do `predizer.py`, limites do dicionário |
| `explain.py` | `TreeShapCatBoost` e `TreeShapInterventional`, ambos `explain(X) -> (phi, phi0)` em log-odds |
| `groups.py` | 8 grupos de features, soma por grupo, cancelamento, Shapley exato com grupo como jogador |
| `cases.py` | seleção dos 3 casos por quantil, waterfall, texto para leigos |
| `fidelity.py` | curvas de deleção, AOPC, infidelidade |
| `stability.py` | vizinhos plausíveis, Spearman, Jaccard top-k (features e grupos), classificação das mudanças |
| `timing.py` | benchmark com aquecimento, mediana e IQR |
| `compare.py` | etapas 7 e 8: tamanhos de fundo, concordância, fidelidade nos mesmos subconjuntos |
| `explicar.py` | linha de comando por ID |
| `run_all.py` | orquestrador |

## How to Run
Pré-requisito: [uv](https://docs.astral.sh/uv/). Python 3.12 e versões fixadas iguais às do pacote oficial
(`pyproject.toml` + `uv.lock`); nenhuma dependência nova. Dados e modelo do pacote ficam em `data/raw/`, com o SHA-256
conferido a cada execução.

```bash
uv sync             # ou make setup
make all            # pipeline completo, ~1,5 min numa máquina de 8 núcleos -> outputs/
make test           # 15 testes
```

| Saída | Conteúdo |
|---|---|
| `outputs/figures/` | waterfalls dos 3 casos (por feature e por grupo), curva de deleção, estabilidade |
| `outputs/tables/` | `resumo.json` com todos os números do relatório, e um CSV por análise |
| `outputs/logs/` | `run_<data>.jsonl` (um evento por linha, com número da etapa, parâmetros, duração e métricas; JSON estrito) e `run_manifest.json` (configuração, CPU, carga, versões) |

No terminal, o mesmo log aparece agrupado por etapa (0 a 8), com o tempo decorrido e os números abreviados; o
`.jsonl` guarda os valores completos.

As saídas incluídas são as da execução final usada no relatório. Fora os tempos, uma nova execução reproduz todos os
números (testado em pasta limpa).

## Demo Guide
```bash
make quick                                  # pipeline reduzido (~30 s) -> outputs/quick/
make explain ID=S0006518                    # explica uma solicitação (procura em treino, validação e teste)
uv run python -m xai.explicar --id S0006518 S0017059 --top 8 --figuras outputs/demo   # vários IDs + figuras
```
`make explain` mostra a previsão, a referência, as contribuições por grupo e por feature e o texto para leigos, e avisa
quando o ID não é do teste.

**Trocar o explicador pela configuração:** `configs/intervencional.yaml` tem 4 chaves; herda tudo de
`configs/default.yaml` e troca `explainers.main` para o TreeSHAP intervencional.
```bash
uv run python -m xai.run_all --config configs/intervencional.yaml --quick    # -> outputs/intervencional/quick/
uv run python -m xai.explicar --id S0006518 --config configs/intervencional.yaml
```
Um explicador novo só precisa de `fit(X_fundo)` e `explain(X) -> (phi, phi0)` em log-odds e de uma linha em
`build_explainer`. Quantis dos casos, parâmetros de fidelidade e estabilidade e tamanhos de fundo também ficam no YAML.

## Resultados e limitações
| Pergunta | Medida | Resultado |
|---|---|---|
| A conta fecha? | aditividade φ₀ + Σφ = f(x) | erro máximo 6·10⁻¹⁵ |
| A ordem de importância está certa? | AOPC da deleção (k = 0..10) | 1,11; aleatória 0,13; inversa −0,68 |
| O tamanho dos φ está certo? | R² da infidelidade | 0,82 (mediana do treino); 0,51 (linha do treino) |
| É estável? | ruído plausível de 5%, 30 vizinhos | Jaccard top-5 0,93; 0,2% de mudanças problemáticas |
| Quanto custa? | Pool + SHAP, 1 caso | 5,6 ms (prever: 0,07 ms) |
| O método importa? | intervencional, fundo de 200 | mesma fidelidade; feature principal diferente em 18%, grupo em 10% |

**Limitações:** dados sintéticos; features correlacionadas fazem o SHAP repartir razões entre numerador e
denominador (por isso os grupos); a explicação depende da referência; não há interpretação causal; mudanças discretas
(+1 atraso, outro setor) não foram testadas. Detalhes e crítica no [`REPORT.md`](REPORT.md).

**Documentos:** `make docs` recompila `REPORT.pdf` e `DOCUMENTACAO.pdf` (requer [Typst](https://typst.app)); os PDFs já
vêm prontos. O enunciado, o dicionário de dados e o model card oficiais estão em `docs/`.
