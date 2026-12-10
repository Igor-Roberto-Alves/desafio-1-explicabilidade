# Relatório · Explicabilidade do classificador CatBoost de risco de crédito

Números de `make all` (`outputs/tables/`, log em `outputs/logs/`).

## 1. Método e escala
**TreeSHAP path-dependent nativo do CatBoost** (`ShapValues`): exato para o ensemble, determinístico, sem dependência nova, milissegundos por caso. **Escala: log-odds**, `f(x) = φ₀ + Σφᵢ`, `p = 1/(1+e^{-f})`; aditividade verificada nas 2.700 linhas do teste (erro máximo 6·10⁻¹⁵). Uma contribuição em log-odds **não** é ponto percentual. **Referência** implícita: coberturas das folhas no treino, φ₀ = −1,37 (p = 20,3%; a média das probabilidades no treino é 24,5% porque σ(E[f]) ≠ E[σ(f)]). **Divisão:** referências do treino, ruído escolhido na validação, teste só para casos e avaliação. **Grupos:** as 5 features em reais (receita, saldo, despesas, dívida, valor solicitado) formam um grupo, porque o dicionário as define em relação à receita; as demais formam 7 grupos por significado (`src/xai/groups.py`, fixados antes do teste).

## 2. Três casos do teste
Critério: a solicitação mais próxima dos quantis 5%, 50% e 95% da probabilidade prevista no teste. Contribuições por grupo (soma dos φ das features, log-odds; detalhe por feature em `caso_*.csv` e `waterfall_*.png`):

| Grupo | baixo · S0017059 · 5,3% | interm. · S0016371 · 18,0% | alto · S0006518 · 65,7% |
|---|---|---|---|
| receita comprometida com dívidas | −0,57 (0,3%) | −0,33 (5,1%) | **+0,90** (24,8%) |
| valores em reais | **−0,68** | −0,01 | +0,60 |
| histórico de crédito | −0,31 | −0,32 | +0,38 (1 atraso) |
| tendência da receita | +0,03 | **+0,45** (queda de 15%) | +0,31 (queda de 12%) |
| margem / tempo de atividade | +0,15 / −0,18 | −0,06 / +0,08 | −0,12 / +0,04 |

**Textos para leigos** (gerados por `cases.narrative`, que lê os grupos):
- *Baixo:* o modelo estima 5,3% de chance de atraso acima de 30 dias em 90 dias (referência: 20,3%). Pesaram para cima: margem de lucro (12,6%). Pesaram para baixo: valores em reais (receita de R$ 17.572, saldo de R$ 16.579, pedido de 1,0 vez a receita); receita comprometida com dívidas (0,3%); histórico de crédito (0 atrasos em 12 meses, 1 consulta em 6).
- *Intermediário:* 18,0% (referência: 20,3%). Para cima: tendência da receita (queda de 15% em 3 meses); tempo de atividade (20 meses). Para baixo: receita comprometida com dívidas (5,1%); histórico de crédito (0 atrasos, 4 consultas em 6 meses); margem de lucro (21,6%).
- *Alto:* 65,7% (referência: 20,3%). Para cima: receita comprometida com dívidas (24,8%); valores em reais (receita de R$ 4.351, saldo de R$ 1.845, pedido de 1,7 vez a receita); histórico de crédito (1 atraso, 5 consultas). Para baixo: margem de lucro (23,1%); perfil das vendas.

Todos terminam com: "Os valores em reais entram juntos porque o modelo os lê em relação à receita. Isso mostra como o modelo pondera os dados; não é certeza nem diz o que mudar." O rótulo observado não é tratado como probabilidade correta.

## 3. Fidelidade (300 solicitações sorteadas do teste, referência = mediana/moda do treino)
- **Deleção (AOPC, k = 0..10):** ordem da explicação **1,11**; aleatória **0,13** (P95 entre 50 ordens: 0,15); inversa **−0,68**. A explicação supera a aleatória em 100% das instâncias. Mede o **ranking**.
- **Infidelidade (100 subconjuntos por instância):** Σ_{i∈S} φᵢ contra f(x) − f(x_{S←ref}). Mediana: **R² 0,82**, Pearson 0,95, MSE 0,11 (embaralhado: 1,21). Linha sorteada do treino: **R² 0,51**. Mede a **magnitude**.
- **Não mede** verdade sobre o mundo, utilidade nem causalidade. **Hipóteses:** trocar features isoladas cria pontos fora da distribuição (receita mediana com a dívida original muda a razão); a referência do path-dependent não é nenhuma das duas usadas, então o erro não zeraria nem com uma explicação perfeita.

## 4. Estabilidade
- **Repetição:** 3 execuções e 1 vs 2 threads: diferença **0,0**. Só confirma determinismo, não estabilidade à entrada.
- **Perturbação plausível:** monetárias com ruído multiplicativo, frações com ruído proporcional ao desvio no treino, meses ±1; setor, canal, prazo, atrasos e consultas fixos; limites e relações do dicionário reaplicados e conferidos (`check_plausible`). **Ruído escolhido na validação** pela regra declarada (maior da grade {1, 2, 5%} com mediana de |Δf| ≤ 0,10): 5%. Os limiares abaixo foram fixados a priori, e a regra do ruído não chegou a restringir.
- **Teste** (150 + 3 casos, 30 vizinhos): Spearman de |φ| mediano **0,975**; Jaccard top-5 **0,93**; feature principal mantida em **93%**, grupo principal em **95%**. Uma mudança (Jaccard < 0,6) é **esperada** se |Δf| ≥ 0,10 e **problemática** caso contrário: 99,2% estáveis, 0,5% esperadas, **0,2% problemáticas**. Mudanças discretas (+1 atraso, outro setor) não foram testadas.

## 5. Tempo
Mediana de 5 repetições após 1 aquecimento; i7-1165G7, Python 3.12.3, CatBoost 1.2.8, `thread_count=2`, carga média 3,5, com outro processo ativo (`run_manifest.json`). O path-dependent não tem amostra de referência explícita.

| Etapa | Mediana |
|---|---|
| Preparação: carregar o modelo / montar o Pool de 1 linha | 0,6 ms / 0,3 ms |
| Explicação por caso (Pool + TreeSHAP), comparada a prever | **6,7 ms** contra 0,11 ms |
| Lote de 2.700: `Auto` / `NoPreCalc` | 0,19 s / 5,8 s (custo fixo de pré-cálculo ~0,12 s) |
| Intervencional por caso, fundo de 50 / 200 / 1.000 | 11 / 22 / 26 ms |
| Shapley por grupos (256 coalizões × fundo 200) | 46 ms |

**Custo × qualidade:** os modos do TreeSHAP dão φ idênticos (testado); no intervencional, fundo maior custa mais e erra menos (seção 6). **Limitação:** os absolutos variam 30–40% entre execuções; as proporções se mantêm.

## 6. Extensões: TreeSHAP intervencional e SHAP por grupos
- **Intervencional** (`get_feature_importance(reference_data=...)`): "não revelado" = valores de linhas do treino; φ₀ = média de f no fundo. Erro relativo contra o fundo = treino inteiro: **16% / 6,8% / 3,9%** com 50 / 200 / 1.000 linhas (Jaccard top-5: 0,86 / 0,94 / 0,97); φ₀ entre −1,50 e −1,33 conforme o sorteio. Com fundo de 200 e nos mesmos subconjuntos da seção 3, a fidelidade **empata**: AOPC 1,11, R² 0,81 (mediana) e 0,52 (linha do treino).
- **Os dois métodos discordam por feature e concordam por grupo:** feature principal igual em 82% das solicitações, grupo principal em 90% (96% com o treino inteiro de fundo). No caso alto, o valor solicitado vale −0,19 no path-dependent e −0,31 no intervencional; o grupo em reais vale +0,60 e +0,59.
- **O artefato da razão, medido:** dentro do grupo em reais, a mediana de Σ|φᵢ| − |Σφᵢ| é **0,46 log-odds** (0,60 no intervencional), contra uma contribuição líquida de **0,24**: as features se empurram em sentidos opostos o dobro do efeito do grupo.
- **Grupo como jogador:** o Shapley exato sobre os 8 grupos (jogo intervencional, força bruta em 2⁸ coalizões) coincide com a soma do path-dependent no grupo principal em 92% dos casos (diferença máxima mediana 0,04). Teste: com só features numéricas variando, a força bruta reproduz o CatBoost em 10⁻¹⁶; com setor e canal, difere até 0,004, porque o CatBoost reparte o crédito das features internas que combinam setor × canal e canal × variação da receita.

## 7. Crítica
- **Dados sintéticos:** as conclusões valem para este modelo e este gerador.
- **Correlações:** receita–despesas ρ = 0,91, receita–valor 0,83. Por feature, o efeito de uma razão é repartido entre numerador e denominador ("pedir R$ 7 mil reduz o risco" é artefato). Grupos resolvem a leitura, com custo de granularidade: não dizem qual valor em reais pesou.
- **Referência:** "aumenta o risco" é em relação a 20,3%; a fidelidade cai de R² 0,82 para 0,51 com outra referência, e o intervencional depende do sorteio do fundo.
- **Fidelidade × utilidade e causalidade:** 19 contribuições reproduzem f, mas um analista lê 3 ou 4 grupos. SHAP descreve o modelo, não o mundo, e não recomenda mudanças.

**Melhoria:** SHAP condicional ou por grupos com uma referência que respeite as razões (amostrar o fundo condicionado ao porte), e testar a estabilidade a mudanças discretas.

## 8. Reprodução
`uv sync`, `make all` (~1,5 min → `outputs/`), `make quick` (~40 s → `outputs/quick/`), `make test` (15 testes), `make explain ID=S0006518`. Semente `20261117` (um `default_rng`; etapas 7 e 8 usam geradores derivados e não alteram as demais). Casos S0017059, S0016371, S0006518. Parâmetros em `configs/default.yaml`: fidelidade K = 10, 50 ordens, 300 instâncias, 100 subconjuntos; estabilidade com ruído de 5%, 30 vizinhos, top-k = 5, 150 instâncias; tempo com 1 aquecimento, 5 repetições, 2 threads; fundos de 50/200/1.000 com 3 sorteios. SHA-256 do modelo e dos CSVs conferido a cada execução.
