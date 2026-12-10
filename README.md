# Desafio 1 · Explicabilidade de risco de crédito

> CloudWalk × IMPA Tech: estágio em HPC, MLOps e AI Research.

Um modelo já treinado olha os dados de um pequeno negócio e estima a chance de ele atrasar um crédito. Este projeto
responde **por que o modelo deu aquela nota** e testa se essa resposta merece confiança.

| Quero... | Vá para |
|---|---|
| a resposta curta ao enunciado (2 páginas) | [`REPORT.md`](REPORT.md) · [PDF](REPORT.pdf) |
| entender tudo, do zero (11 páginas) | [`DOCUMENTACAO.pdf`](DOCUMENTACAO.pdf) |
| rodar | [Como rodar](#como-rodar) |
| ver um cliente explicado | [Um exemplo](#um-exemplo) |

## O problema em um minuto
- **Dados:** 18.000 solicitações de crédito sintéticas (12.600 treino, 2.700 validação, 2.700 teste), com 19 features
  cada, como receita, dívida, atrasos e setor.
- **Alvo:** atraso acima de 30 dias nos 90 dias seguintes (cerca de 24% dos casos).
- **Modelo:** CatBoost com 189 árvores, entregue pronto. **Nada é retreinado.**
- **Pergunta:** uma explicação local representa bem o modelo, permanece estável e custa pouco?

## Um exemplo
```bash
make explain ID=S0006518
```
```
Solicitação S0006518 (teste) · risco previsto 65,7% (log-odds +0,65)
Referência φ₀ = −1,37 log-odds (20,3%).

Por grupo (soma dos φ das features do grupo):
   +0,90  parte da receita já comprometida com dívidas: 24,8%
   +0,60  valores do negócio em reais, vistos em conjunto
   +0,38  histórico de crédito: 1 atraso em 12 meses e 5 consultas em 6 meses
   +0,31  tendência da receita: queda de 12% em 3 meses
   −0,12  margem de lucro: 23,1%
   ...
```
(Saída resumida. O comando também mostra as contribuições por feature e um texto para quem não conhece o método.)

**Como ler:** parte-se de φ₀, o ponto de partida do modelo (20,3% de risco). Cada linha é um empurrão: positivo
aumenta o risco, negativo diminui. Somando φ₀ e **todos** os empurrões, chega-se exatamente à nota do modelo.
Os empurrões estão em **log-odds**, a escala interna do modelo, e não em pontos percentuais.

![Explicação por grupos do caso de risco alto](outputs/figures/waterfall_grupos_alto.png)

## O método, sem jargão
- **SHAP (valores de Shapley):** divide a diferença entre a nota do cliente e o ponto de partida entre as features,
  medindo quanto cada uma muda a nota quando é revelada, na média sobre as ordens possíveis de revelação.
- **TreeSHAP path-dependent:** o cálculo rápido e exato disso para árvores, nativo do CatBoost. É o método principal.
- **TreeSHAP intervencional:** outra forma de definir "feature não revelada" (usa clientes reais do treino como
  fundo). Serve de comparação.
- **Grupos de features:** receita, saldo, despesas, dívida e valor pedido são lidos pelo modelo em proporção uns aos
  outros. Separados, o crédito se divide entre eles de forma instável (o valor pedido acima aparece *reduzindo* o
  risco quando visto sozinho). Somados, a leitura fica coerente.

## Resultados
| Pergunta | Como foi testada | Resultado |
|---|---|---|
| A conta fecha? | aditividade: φ₀ + Σφ = nota do modelo | erro máximo 6·10⁻¹⁵ |
| A **ordem** de importância está certa? | deleção: apagar features da mais à menos importante e ver a nota cair (AOPC, k = 0..10) | 1,11, contra 0,13 em ordem aleatória e −0,68 na ordem inversa |
| O **tamanho** dos φ está certo? | infidelidade: o efeito previsto por φ bate com o efeito real de trocar features? | R² 0,82 (troca pela mediana do treino) e 0,51 (por uma linha do treino) |
| É estável? | 30 vizinhos plausíveis com ruído de 5% | top-5 quase igual (Jaccard 0,93); 0,2% de mudanças problemáticas |
| Quanto custa? | preparar a entrada + SHAP de 1 cliente | 6,7 ms (só prever: 0,11 ms) |
| O método importa? | path-dependent × intervencional | mesma fidelidade; a feature principal muda em 18% dos casos, o grupo principal em 10% |

**Conclusão:** a explicação é fiel, estável e barata. A leitura **por grupo** é a mais confiável para comunicar.

### Limitações
- Os dados são sintéticos.
- Com features correlacionadas, a divisão do crédito entre elas é arbitrária (daí os grupos).
- A explicação depende da referência escolhida; o R² cai bastante quando ela muda.
- Descreve **o modelo**, não a realidade: não é causal nem diz o que o cliente deve mudar.
- Mudanças discretas (um atraso a mais, outro setor) não entraram no teste de estabilidade.

## Como rodar
Pré-requisito: [uv](https://docs.astral.sh/uv/). Ele instala o Python 3.12 e as versões fixadas em `uv.lock`, iguais
às do pacote oficial. Modelo e dados já estão em `data/raw/`.

```bash
uv sync        # instala o ambiente (ou: make setup)
make all       # pipeline completo -> outputs/   (~1,5 min em 8 núcleos)
make test      # 15 testes
```

| Comando | O que faz |
|---|---|
| `make quick` | versão reduzida para demonstração (~40 s) -> `outputs/quick/` |
| `make explain ID=S0006518` | explica um cliente (procura em treino, validação e teste) |
| `make docs` | recompila os dois PDFs a partir de `outputs/` (requer [Typst](https://typst.app); os PDFs já vêm prontos) |
| `make clean` | apaga figuras, tabelas e logs de `outputs/` |

Vários clientes de uma vez, com gráficos:
```bash
uv run python -m xai.explicar --id S0006518 S0017059 --top 8 --figuras outputs/demo
```

### Trocar o explicador
`configs/intervencional.yaml` herda tudo de `configs/default.yaml` e muda só o método principal:
```bash
uv run python -m xai.run_all --config configs/intervencional.yaml --quick   # -> outputs/intervencional/quick/
uv run python -m xai.explicar --id S0006518 --config configs/intervencional.yaml
```
Um explicador novo precisa de `fit(X_fundo)`, `explain(X) -> (phi, phi0)` em log-odds e uma linha em `build_explainer`.

## O que o pipeline faz
| Etapa | O que acontece |
|---|---|
| 0 | confere o SHA-256 do modelo e dos CSVs e carrega os dados |
| 1 | checa a plausibilidade dos dados e as correlações |
| 2 | explica as 2.700 linhas do teste e verifica a aditividade |
| 3 | escolhe 3 casos (quantis 5%, 50% e 95% do risco) e gera gráficos e textos |
| 4 | fidelidade: deleção e infidelidade |
| 5 | estabilidade (o nível de ruído é escolhido na validação, não no teste) |
| 6 | tempo |
| 7 | comparação com o TreeSHAP intervencional |
| 8 | SHAP por grupos |

## Saídas
| Pasta | Conteúdo |
|---|---|
| `outputs/figures/` | gráficos dos 3 casos (por feature e por grupo), curva de deleção, estabilidade |
| `outputs/tables/` | `resumo.json` com os números do relatório e um CSV por análise |
| `outputs/logs/` | `run_<data>.jsonl` (um evento JSON por linha, com a etapa) e `run_manifest.json` (configuração, CPU, carga, versões) |

As saídas versionadas são as da execução usada no relatório. Uma nova execução reproduz os mesmos números (testado em
pasta limpa); só os tempos variam com a máquina e a carga.

## Estrutura do código
```
configs/    parâmetros (semente, amostras, ruído, método)
data/raw/   modelo e dados oficiais
src/xai/    código
tests/      15 testes
docs/       enunciado, dicionário de dados, model card e fontes dos PDFs
outputs/    resultados
```
| Módulo em `src/xai/` | Responsabilidade |
|---|---|
| `run_all.py` | orquestra as etapas 0 a 8 |
| `explicar.py` | linha de comando por ID |
| `data.py` | carga, SHA-256, contrato do `predizer.py`, limites do dicionário |
| `explain.py` | os dois explicadores, com a mesma interface |
| `groups.py` | os 8 grupos e o Shapley exato por grupo |
| `cases.py` | seleção dos casos, gráficos e texto para leigos |
| `fidelity.py` | deleção, AOPC, infidelidade |
| `stability.py` | repetição e perturbação plausível |
| `timing.py` | benchmark com aquecimento, mediana e IQR |
| `compare.py` | comparação com o intervencional e grupos |
| `config.py`, `logging_utils.py` | configuração YAML e log |

## Glossário
| Termo | Significado |
|---|---|
| log-odds | `ln(p / (1 − p))`; escala em que as árvores somam |
| φ (phi) | contribuição de uma feature para a nota daquele cliente |
| φ₀ | ponto de partida, a nota sem nenhuma feature revelada |
| AOPC | queda média da nota ao apagar features em ordem; maior é melhor |
| Jaccard top-5 | sobreposição entre as 5 features principais de duas explicações (1 = iguais) |
