# Explicabilidade de um modelo de risco de crédito

Desafio 1 do processo seletivo CloudWalk × IMPA Tech (estágio em HPC, MLOps e AI Research).

O desafio entrega um modelo CatBoost já treinado, que estima a chance de um pequeno negócio atrasar um crédito. Este
projeto explica por que o modelo deu determinada nota a um cliente e testa se essa explicação é confiável. O modelo
não é retreinado.

O [relatório](REPORT.md) responde ao enunciado em duas páginas ([PDF](REPORT.pdf)). A
[documentação](DOCUMENTACAO.pdf) explica o trabalho inteiro, desde o começo.

## Dados e modelo

São 18.000 solicitações de crédito sintéticas, sendo 12.600 de treino, 2.700 de validação e 2.700 de teste. Cada uma
tem 19 variáveis, como receita, dívida, atrasos e setor. O modelo prevê atraso acima de 30 dias nos 90 dias
seguintes, o que acontece em cerca de 24% dos casos.

## Como rodar

É preciso ter o [uv](https://docs.astral.sh/uv/) instalado. O modelo e os dados já estão em `data/raw/`. Os comandos
abaixo são executados na raiz do projeto.

Primeiro, instale o ambiente. O uv baixa o Python 3.12 e as versões travadas em `uv.lock`, que são as mesmas do
pacote oficial, para que o modelo se comporte como na entrega.

```bash
uv sync
```

Depois, rode os testes. Eles conferem a base antes de qualquer resultado: se a explicação soma a nota do modelo, se os
dados alterados continuam válidos e se os grupos de variáveis cobrem todas elas. São 15 testes e levam poucos
segundos.

```bash
make test
```

Em seguida, rode o pipeline. Ele gera todos os números e gráficos do relatório em `outputs/` e leva cerca de um minuto
e meio numa máquina de 8 núcleos.

```bash
make all
```

Para uma demonstração mais rápida, `make quick` roda uma versão reduzida em uns 40 segundos e grava em
`outputs/quick/`. Os números dela não são os do relatório.

Para ver a explicação de um cliente, passe o ID da solicitação. O comando procura nos três conjuntos e avisa quando o
cliente não é do teste.

```bash
make explain ID=S0006518
```

Os PDFs já vêm prontos. Para recompilá-los depois de mudar resultados ou texto, use `make docs`, que requer o
[Typst](https://typst.app).

## Um exemplo

Parte da saída para o cliente S0006518:

```
Solicitação S0006518 (teste) · risco previsto 65,7% (log-odds +0,65)
Referência φ₀ = −1,37 log-odds (20,3%).

Por grupo (soma dos φ das features do grupo):
   +0,90  parte da receita já comprometida com dívidas: 24,8%
   +0,60  valores do negócio em reais, vistos em conjunto
   +0,38  histórico de crédito: 1 atraso em 12 meses e 5 consultas em 6 meses
   +0,31  tendência da receita: queda de 12% em 3 meses
   −0,12  margem de lucro: 23,1%
```

O ponto de partida, φ₀, é um risco de 20,3%. Cada linha empurra a nota para cima (positivo) ou para baixo (negativo),
e φ₀ somado a todos os empurrões dá exatamente a nota do modelo. Os valores estão em log-odds, a escala interna do
modelo, então não podem ser lidos como pontos percentuais.

![Explicação por grupos para o cliente de risco alto](outputs/figures/waterfall_grupos_alto.png)

## Método

A explicação usa valores SHAP, que repartem entre as variáveis a diferença entre a nota do cliente e o ponto de
partida. O método principal é o TreeSHAP path-dependent, nativo do CatBoost, rápido e exato para árvores. Para
comparação, o projeto também calcula o TreeSHAP intervencional, que usa clientes do treino como referência.

Receita, saldo, despesas, dívida e valor pedido são lidos pelo modelo em proporção uns aos outros. Vistas
separadamente, essas variáveis dividem o efeito de forma instável, e o valor pedido do exemplo acima chega a aparecer
reduzindo o risco. Por isso o texto para o cliente soma as variáveis em grupos.

## O que o pipeline faz

0. Confere o SHA-256 do modelo e dos arquivos de dados, para garantir que se explica o que foi entregue.
1. Verifica se os dados são plausíveis e quais variáveis são correlacionadas, porque isso afeta a divisão do SHAP.
2. Explica as 2.700 linhas de teste e confere se a soma bate com o modelo.
3. Escolhe um cliente de risco baixo, um médio e um alto (quantis 5%, 50% e 95%). O critério fixo evita escolher os
   exemplos mais convenientes.
4. Mede a fidelidade. A soma bater não prova que a divisão entre as variáveis está certa.
5. Mede a estabilidade, porque clientes quase iguais deveriam ter explicações parecidas. O nível de ruído é escolhido
   na validação, para não ajustar nada no teste.
6. Mede o tempo para 1, 100 e 2.700 linhas.
7. Repete a análise com o método intervencional, para ver quanto as conclusões dependem do método.
8. Calcula o SHAP por grupos de variáveis.

## Resultados

| Pergunta | Teste | Resultado |
|---|---|---|
| A soma bate com o modelo? | φ₀ + Σφ comparado à nota | erro máximo de 6·10⁻¹⁵ |
| A ordem de importância está certa? | apagar variáveis da mais para a menos importante e medir a queda da nota (AOPC) | 1,11, contra 0,13 em ordem aleatória |
| O tamanho dos efeitos está certo? | comparar o efeito previsto com o efeito real de trocar variáveis (R²) | 0,82 trocando pela mediana, 0,51 por outro cliente |
| É estável? | 30 vizinhos de cada cliente, com ruído de 5% | as 5 principais quase não mudam (Jaccard 0,93) |
| Quanto custa? | explicar um cliente | 6,7 ms, contra 0,11 ms só para prever |
| O método importa? | path-dependent contra intervencional | mesma fidelidade, mas a variável principal muda em 18% dos casos e o grupo em 10% |

A explicação é fiel, estável e barata. Para comunicar a alguém, a leitura por grupo é a mais segura.

Há limites. Os dados são sintéticos. Com variáveis correlacionadas, a divisão do efeito entre elas é arbitrária, e o
resultado depende da referência escolhida. A explicação descreve o modelo, não a realidade, então não diz o que o
cliente deve mudar. Mudanças como um atraso a mais ou outro setor não entraram no teste de estabilidade.

## Outras opções

Para explicar vários clientes e salvar os gráficos:

```bash
uv run python -m xai.explicar --id S0006518 S0017059 --top 8 --figuras outputs/demo
```

Para trocar o método principal pelo intervencional, use `configs/intervencional.yaml`, que herda o restante de
`configs/default.yaml`:

```bash
uv run python -m xai.run_all --config configs/intervencional.yaml --quick
uv run python -m xai.explicar --id S0006518 --config configs/intervencional.yaml
```

Um explicador novo precisa de `fit(X_fundo)`, de `explain(X) -> (phi, phi0)` em log-odds e de uma linha em
`build_explainer`.

## Organização

```
configs/    parâmetros (semente, amostras, ruído, método)
data/raw/   modelo e dados oficiais
src/xai/    código
tests/      testes
docs/       enunciado, dicionário de dados, model card e fontes dos PDFs
outputs/    figuras, tabelas e logs
```

Em `src/xai/`, `run_all.py` executa as etapas e `explicar.py` atende a consulta por ID. `data.py` carrega e valida os
dados, `explain.py` tem os dois explicadores e `groups.py` os grupos. Cada análise tem seu módulo (`cases.py`,
`fidelity.py`, `stability.py`, `timing.py` e `compare.py`), e `config.py` e `logging_utils.py` cuidam da configuração e
do log.

Em `outputs/tables/resumo.json` ficam os números do relatório, e há um CSV por análise. Em `outputs/logs/` ficam o log
da execução e o registro da máquina e das versões. Rodar de novo reproduz os mesmos números, e só os tempos variam.
