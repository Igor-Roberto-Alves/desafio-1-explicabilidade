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
Pré-requisito: [uv](https://docs.astral.sh/uv/). Modelo e dados já estão em `data/raw/`. Todos os comandos são
executados na raiz do projeto.

### Passo 1 · Instalar
```bash
uv sync        # ou: make setup
```
**O que faz:** cria o ambiente `.venv` com Python 3.12 e as versões travadas em `uv.lock`.
**Por quê:** são as versões do pacote oficial; com outras, o modelo ou os números poderiam mudar.

### Passo 2 · Testar
```bash
make test
```
**O que faz:** roda 15 testes, em poucos segundos.
**Por quê:** confirma, antes de gerar resultados, que a base está certa (a soma φ₀ + Σφ bate com o modelo, os dados
perturbados respeitam o dicionário, os grupos cobrem as features). **Esperado:** `15 passed`.

### Passo 3 · Rodar o pipeline
```bash
make all       # ~1,5 min em 8 núcleos
```
**O que faz:** executa as 9 etapas abaixo e grava tudo em `outputs/`. O terminal mostra um cabeçalho por etapa.
**Por quê:** gera todos os números e gráficos do relatório com um só comando. (`make quick` faz uma versão reduzida
em ~40 s, boa para demonstração, mas os números não são os do relatório.)

### Passo 4 · Explicar um cliente
```bash
make explain ID=S0006518
```
**O que faz:** mostra o risco previsto, o que pesou para cima e para baixo e um texto sem jargão.
**Por quê:** é o uso real da explicação, um cliente de cada vez.

### Passo 5 · Conferir os resultados
Abra `outputs/tables/resumo.json` (os números), `outputs/figures/` (os gráficos) e `outputs/logs/` (o que rodou, com
que configuração e em que máquina). Compare com o [`REPORT.md`](REPORT.md).

### Passo 6 · Recompilar os PDFs (opcional)
```bash
make docs      # requer Typst
```
**Por quê:** os PDFs já vêm prontos; só é preciso se os resultados ou o texto mudarem.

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

## O que o pipeline faz, e por quê
| Etapa | O que roda | Por quê |
|---|---|---|
| 0 · integridade | confere o SHA-256 do modelo e dos CSVs | garantir que se explica exatamente o modelo e os dados entregues |
| 1 · exploração | plausibilidade dos dados e correlações | features correlacionadas afetam como o SHAP divide o crédito |
| 2 · explicação | SHAP das 2.700 linhas do teste e aditividade | detectar erro de implementação antes de interpretar qualquer valor |
| 3 · três casos | risco baixo, médio e alto (quantis 5%, 50% e 95%), gráficos e textos | critério fixo evita escolher a dedo os exemplos mais bonitos |
| 4 · fidelidade | deleção e infidelidade | a soma fechar não prova que a divisão entre as features é boa |
| 5 · estabilidade | pequenas mudanças plausíveis em cada cliente | clientes quase iguais devem ter explicações parecidas; o ruído é escolhido na validação, para não ajustar no teste |
| 6 · tempo | preparação e explicação, para 1, 100 e 2.700 linhas | saber se dá para usar na prática |
| 7 · intervencional | o mesmo estudo com outra definição de "não revelado" | ver o quanto a conclusão depende do método |
| 8 · grupos | soma por grupo e Shapley com o grupo como jogador | corrigir a leitura enganosa das features em reais |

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
