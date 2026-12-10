// Documentação completa do Desafio 1. Os números vêm de outputs/ e de data/raw/modelo/.
// Compilar a partir da raiz do projeto:
//   typst compile --root . docs/documentacao/documentacao.typ DOCUMENTACAO.pdf   (ou: make docs)

#let R = json("../../outputs/tables/resumo.json")
#let M = json("../../data/raw/modelo/metricas.json")
#let TXT = json("../../outputs/tables/casos_textos.json")
#let TEMPOS = csv("../../outputs/tables/tempos.csv", row-type: dictionary)
#let GRUPOS = csv("../../outputs/tables/grupos_casos_metodos.csv", row-type: dictionary)
#let CURVAS = csv("../../outputs/tables/fidelidade_curvas_medias.csv", row-type: dictionary)
#let FIG = "../../outputs/figures/"

// ---------------------------------------------------------------- formatação pt-BR
#let fmt(x, d: 2) = {
  let x = float(x)
  let r = calc.round(calc.abs(x), digits: d)
  let s = str(r)
  let parts = s.split(".")
  let dec = if parts.len() > 1 { parts.at(1) } else { "" }
  while dec.len() < d { dec += "0" }
  let out = if d > 0 { parts.at(0) + "," + dec } else { parts.at(0) }
  if x < 0 and r > 0 { "−" + out } else { out }
}
#let sgn(x, d: 2) = if float(x) > 0 { "+" + fmt(x, d: d) } else { fmt(x, d: d) }
#let pct(x, d: 1) = fmt(100 * float(x), d: d) + "%"
#let sci(x) = {
  let e = calc.floor(calc.log(float(x), base: 10))
  fmt(float(x) / calc.pow(10.0, e), d: 1) + "·10" + super(str(e).replace("-", "−"))
}
#let sig(z) = 1 / (1 + calc.exp(-z))
#let tempo(etapa, n) = TEMPOS.find(r => r.etapa.starts-with(etapa) and int(r.n_linhas) == n)
#let ms(etapa, n, d: 1) = fmt(1000 * float(tempo(etapa, n).median_s), d: d) + " ms"
#let caso(nome) = R.casos.find(c => c.caso == nome)
#let gval(nome, grupo, col: "path_soma") = float(GRUPOS.find(r => r.caso == nome and r.grupo == grupo).at(col))
#let fundo(n) = R.intervencional.fundo_por_tamanho.find(f => int(f.fundo) == n)
#let FI = R.fidelidade
#let ES = R.estabilidade
#let IV = R.intervencional
#let GR = R.grupos

// ---------------------------------------------------------------- página
#set document(title: "Explicabilidade de risco de crédito · documentação completa")
#set page(paper: "a4", margin: (x: 2.2cm, y: 2.3cm), numbering: "1")
#set text(font: "Libertinus Serif", size: 10.5pt, lang: "pt")
#set par(justify: true, leading: 0.62em)
#set heading(numbering: "1.1")
#show heading.where(level: 1): it => { v(0.6em); it; v(0.2em) }
#show raw.where(block: false): set text(size: 0.9em)
#show raw.where(block: true): set text(size: 8.5pt)
#show figure.caption: set text(size: 9pt)
#set table(stroke: 0.4pt + luma(170), inset: 5pt)
#show table: set text(size: 9pt)
#show table.cell.where(y: 0): set text(weight: "bold")

#align(center)[
  #text(size: 17pt, weight: "bold")[Explicabilidade de um classificador de risco de crédito]
  #v(0.2em)
  #text(size: 12pt)[Desafio 1 · documentação completa]
  #v(0.2em)
  #text(size: 10pt, fill: luma(80))[CloudWalk × IMPA Tech · estágio em HPC, MLOps e AI Research · dezembro de 2026]
]
#v(0.6em)

#block(fill: luma(245), inset: 10pt, radius: 3pt)[
  *Como ler este documento.* O `REPORT.md`, de duas páginas, responde ao enunciado. Este documento explica tudo o que está
  por trás dele, isto é, o problema, a ideia do SHAP desde o início, o desenho de cada experimento, os resultados, as
  extensões, as decisões e o código. Todos os números são lidos dos arquivos gerados por `make all` em `outputs/`, então
  coincidem com o relatório.
]

#outline(depth: 1, indent: 1em)

= Resumo

A explicação escolhida, o TreeSHAP path-dependent nativo do CatBoost em log-odds, reproduz o modelo exatamente,
ordena bem o que importa, é estável a pequenas mudanças plausíveis e custa milissegundos. O ponto fraco não é o método,
e sim a leitura por feature isolada. Como as features em reais são definidas em relação à receita, o SHAP reparte o
efeito de cada razão entre numerador e denominador, e surgem sinais enganosos. Agrupar essas features resolve a
leitura e torna a explicação robusta à escolha do método.

#table(
  columns: (auto, 1fr, auto),
  table.header[Pergunta][Medida][Resultado],
  [A conta fecha?], [aditividade φ₀ + Σφᵢ = f(x) no teste], [erro máximo #sci(R.additivity_max_err)],
  [A ordem de importância está certa?], [AOPC da curva de deleção, k = 0 a 10], [#fmt(FI.aopc.aopc_phi_desc) contra #fmt(FI.aopc.aopc_aleatoria) ao acaso],
  [O tamanho das contribuições está certo?], [R² da infidelidade, referência mediana], [#fmt(FI.infidelidade.mediana_treino.r2_vs_identidade)],
  [É estável?], [Jaccard do top-5 com ruído plausível de 5%], [#fmt(ES.teste_geral.jaccard_topk_medio)],
  [Quanto custa?], [Pool + SHAP de um caso], [#ms("explicacao por caso: Pool", 1)],
  [O método importa?], [feature principal igual ao intervencional], [#pct(IV.concordancia_com_path.por_feature.top1_igual_frac, d: 0) dos casos],
  [E por grupo?], [grupo principal igual ao intervencional], [#pct(IV.concordancia_com_path.por_grupo.top1_igual_frac, d: 0) dos casos],
)

= O problema

== O que o enunciado pede
Uma equipe precisa entender as previsões de um classificador CatBoost já treinado, que estima a probabilidade de
inadimplência nos 90 dias seguintes a um crédito fictício. Não é preciso treinar um modelo melhor. As seis tarefas são

+ escolher um método de explicação local, justificar e dizer em que escala ele opera,
+ explicar três casos do teste com riscos baixo, intermediário e alto, com um texto para quem não conhece o método,
+ medir a fidelidade da explicação ao modelo, dizendo o que o critério mede e o que não mede,
+ investigar a estabilidade, preservando tipos, domínios e relações do dicionário,
+ medir o tempo de execução, separando preparação e explicação,
+ criticar a abordagem e indicar uma melhoria.

As regras de uso dos dados também importam. A referência vem do treino, as escolhas de parâmetros vêm da validação, e o
teste fica reservado para os três casos e a avaliação final.

== Os dados
São 18.000 solicitações sintéticas, geradas por `gerar_dados.py` com semente fixa e divididas de forma
estratificada em 12.600 de treino, 2.700 de validação e 2.700 de teste. O alvo `inadimplente_90d` vale 1 quando há
atraso superior a 30 dias nos 90 dias após o crédito, o que acontece em #pct(M.test.target_rate) das solicitações do
teste. Cada linha tem 19 features, 17 numéricas e 2 categóricas, listadas no apêndice.

O detalhe que muda toda a análise está na fórmula geradora. Ela usa razões em relação à receita, como dívida sobre
receita, valor solicitado sobre receita e saldo sobre receita. O modelo, porém, recebe as partes separadas. Por isso as
features em reais são muito correlacionadas, com receita e despesas em ρ = 0,91 e receita e valor solicitado em ρ = 0,83.

== O modelo
O classificador soma 189 árvores de profundidade 6. A soma das árvores é um escore f(x) na escala de log-odds, e a
probabilidade é

$ p(x) = sigma(f(x)) = 1 / (1 + e^(-f(x))) . $

No teste, a AUC é #fmt(M.test.roc_auc, d: 3), o log-loss é #fmt(M.test.log_loss, d: 3) contra
#fmt(M.constant_baseline_from_training_rate.log_loss, d: 3) de um modelo constante, e o Brier é
#fmt(M.test.brier_score, d: 3) contra #fmt(M.constant_baseline_from_training_rate.brier_score, d: 3). O modelo
ordena razoavelmente bem, mas está longe de separar os casos com perfeição, porque o próprio gerador tem ruído.

= Como a explicação funciona

== Log-odds e probabilidade
O log-odds de uma probabilidade p é log(p/(1−p)). Ele vai de −∞ a +∞ e é a escala em que as árvores se somam. Uma
explicação aditiva só faz sentido nessa escala, porque a probabilidade não é aditiva. Um mesmo +0,5 em log-odds vale
cerca de 8 pontos percentuais perto de 20% de risco e quase nada perto de 99%. Por isso o relatório só converte para
probabilidade a previsão final e o ponto de partida. Uma contribuição isolada não tem um valor único em pontos
percentuais, já que o resultado depende da ordem em que as contribuições são somadas.

== Valores de Shapley
Chame de v(S) o palpite do modelo quando ele conhece só o conjunto S de informações do cliente. Sem saber nada, o
palpite é a média das saídas, v(∅). Sabendo tudo, é a própria nota f(x). A explicação reparte a diferença
f(x) − v(∅) entre as features. A regra de Shapley revela as informações uma de cada vez, anota quanto o palpite muda a
cada passo e tira a média sobre todas as ordens possíveis,

$ phi_i = sum_(S subset.eq N without {i}) (|S|! thin (n - |S| - 1)!) / (n!) thin [v(S union {i}) - v(S)] . $

O peso é a fração das ordens em que exatamente o conjunto S aparece antes de i. Em cada ordem, os ganhos somam
f(x) − v(∅), logo a média também soma, e vale a propriedade de aditividade,

$ f(x) = phi_0 + sum_(i=1)^(19) phi_i , quad phi_0 = v(emptyset) . $

*Exemplo.* Numa árvore de brinquedo com duas perguntas, comprometimento C e atraso A, os palpites são v(∅) = 10,
v({C}) = 16, v({A}) = 12 e v({C, A}) = 22. Revelando C primeiro, C ganha 6 e A ganha 6. Revelando A primeiro, A ganha 2 e
C ganha 10. As ordens discordam porque as informações interagem, e nenhuma é mais certa que a outra. A média dá
φ_C = 8 e φ_A = 4, que somam os 12 de diferença.

== TreeSHAP path-dependent
Falta dizer o que é "não saber" uma informação. No TreeSHAP path-dependent, quando uma árvore pergunta sobre algo não
revelado, o cálculo segue os dois lados da pergunta e pondera cada um pela fração dos clientes de treino que foi por
ali. A média é das saídas, nunca das entradas. Preencher a feature com um valor típico seria outra conta, e pior,
porque a árvore responderia sempre o mesmo lado.

Por força bruta seriam 2¹⁹ = 524.288 conjuntos por cliente. O TreeSHAP evita isso por três propriedades das árvores.
Cada árvore usa no máximo 6 features, a nota do modelo é a soma das árvores e cada folha guarda quantos clientes de
treino caíram nela. O resultado é exato e sai de uma única chamada, `get_feature_importance(type="ShapValues")`.

== Referência e aditividade verificada
O ponto de partida é φ₀ = #fmt(R.phi0_logodds) em log-odds, ou #pct(R.p_ref). Ele não coincide com a probabilidade
média do treino, #pct(R.p_media_treino), porque é a média das notas em log-odds, e σ(E[f]) ≠ E[σ(f)]. Também não é
exatamente a média das notas do treino, que dá −1,363, porque a média é pesada pelas folhas de cada árvore.

A aditividade foi conferida nas 2.700 linhas do teste, com erro máximo de #sci(R.additivity_max_err), e σ(f)
reproduz o `predict_proba` do modelo. Esse teste só detecta erro de implementação, como φ₀ esquecido ou escalas
misturadas. A soma fecha por construção, então passar nele não prova que a divisão entre as features é boa. Quem
avalia a divisão são os testes de fidelidade.

= Os três casos

*Critério.* Para cada quantil 5%, 50% e 95% da probabilidade prevista no teste, escolhe-se a solicitação mais próxima. O
critério é reproduzível e não depende do rótulo observado, que não é tratado como a probabilidade correta de ninguém.

#let C3 = ("baixo", "intermediario", "alto")
#let GN = (
  ("comprometimento", "receita comprometida com dívidas"),
  ("valores_rs", "valores em reais"),
  ("historico_credito", "histórico de crédito"),
  ("tendencia_receita", "tendência da receita"),
  ("margem", "margem de lucro"),
  ("perfil_vendas", "perfil das vendas"),
  ("maturidade", "tempo de atividade"),
  ("contrato_origem", "prazo, setor e canal"),
)
#figure(
  table(
    columns: (1fr, auto, auto, auto),
    align: (left, right, right, right),
    table.header([Grupo de features], ..C3.map(c => [#c · #caso(c).solicitacao_id · #pct(caso(c).proba)])),
    ..GN.map(((g, nome)) => ([#nome], ..C3.map(c => [#sgn(gval(c, g))]))).flatten(),
  ),
  caption: [Contribuições por grupo, em log-odds, somando os φ das features de cada grupo. Ponto de partida comum
  φ₀ = #fmt(R.phi0_logodds).],
)

#figure(image(FIG + "waterfall_alto.png", width: 100%), caption: [Caso alto, por feature.])
#figure(image(FIG + "waterfall_grupos_alto.png", width: 100%), caption: [Caso alto, por grupo. Os waterfalls dos casos
baixo e intermediário estão em `outputs/figures/`.])

O waterfall lê-se de cima para baixo, partindo da linha tracejada em φ₀ e somando cada barra até a previsão. No caso
alto, por feature, o valor solicitado aparece reduzindo o risco, embora o pedido seja 1,7 vez a receita. É o artefato da
razão. Por grupo, as features em reais somam um efeito líquido que aumenta o risco, sem a partição arbitrária.

*Textos para leigos.* São gerados por `cases.narrative` a partir dos grupos.

#for c in C3 [
  - _#c._ #TXT.at(c)
]

= Fidelidade

Fidelidade é quanto a explicação representa o comportamento do modelo segundo um critério. Os dois critérios usam
300 solicitações sorteadas do teste e "retiram" features trocando o valor do cliente pela mediana do treino, ou pela
moda nas categóricas, e rodando o modelo de novo. O modelo dá o veredito, não o SHAP.

== Curva de deleção e AOPC
Retiram-se as features uma por uma, na ordem dada pela explicação, começando pela que mais aumentava o risco. Se a
explicação acerta o que importa, a nota cai depressa. O AOPC é a queda média da nota ao longo de k = 0 a 10 retiradas.

#grid(columns: (1.15fr, 1fr), gutter: 10pt, align: horizon,
  figure(image(FIG + "fidelidade_delecao.png"), caption: [Nota média em log-odds conforme as features são retiradas.]),
  table(
    columns: 4, align: (center, right, right, right),
    table.header[k][SHAP][acaso][inversa],
    ..CURVAS.filter(r => int(r.k) in (0, 1, 2, 3, 5, 10)).map(r =>
      ([#r.k], [#fmt(r.phi_desc)], [#fmt(r.aleatoria)], [#fmt(r.phi_asc_inversa)])).flatten(),
    [AOPC], [#fmt(FI.aopc.aopc_phi_desc)], [#fmt(FI.aopc.aopc_aleatoria)], [#fmt(FI.aopc.aopc_phi_asc_inversa)],
  ),
)

A ordem aleatória, média de 50 sorteios, é a linha de base. Sem ela o número #fmt(FI.aopc.aopc_phi_desc) não diria
nada. O percentil 95 entre as ordens aleatórias é #fmt(FI.aopc.aopc_aleatoria_p95_entre_ordens), e a ordem da
explicação vence a aleatória em #pct(FI.aopc.frac_instancias_phi_desc_maior_que_aleatoria, d: 0) das instâncias. A
ordem inversa, que começa pelo que mais reduzia o risco, faz a nota subir, o que confirma também o sinal das
contribuições. A deleção avalia o ranking. Multiplicar todos os φ por 10 não mudaria nada nela.

== Infidelidade
Para cada instância sorteiam-se 100 subconjuntos S de features, cada feature entrando com probabilidade 1/2. A
explicação prevê que retirar S muda a nota em $sum_(i in S) phi_i$, e o modelo diz quanto ela muda de fato,
f(x) − f(x com S trocado pela referência). A infidelidade compara as duas coisas e avalia a magnitude.

#let IM = FI.infidelidade.mediana_treino
#let IL = FI.infidelidade.linha_sorteada_treino
#table(
  columns: (1fr, auto, auto),
  align: (left, right, right),
  table.header[Medida][Referência mediana][Linha sorteada do treino],
  [Pearson entre previsto e real], [#fmt(IM.pearson_global)], [#fmt(IL.pearson_global)],
  [R² em relação à identidade], [#fmt(IM.r2_vs_identidade)], [#fmt(IL.r2_vs_identidade)],
  [Erro quadrático médio], [#fmt(IM.mse)], [#fmt(IL.mse)],
  [Erro com as explicações embaralhadas], [#fmt(IM.mse_linha_base_embaralhada)], [#fmt(IL.mse_linha_base_embaralhada)],
)

== O que mede, o que não mede e as hipóteses
Os dois critérios medem se a explicação ordena e quantifica o efeito de retirar features segundo um procedimento de
substituição. Não medem verdade sobre o mundo, utilidade para uma pessoa nem causalidade. Duas hipóteses pesam.
Trocar features isoladas cria pontos fora da distribuição, como a receita mediana com a dívida original, que muda a
razão dívida sobre receita. E a referência implícita do path-dependent não é nenhuma das duas usadas, então nem uma
explicação perfeita zeraria o erro. A queda do R² de #fmt(IM.r2_vs_identidade) para #fmt(IL.r2_vs_identidade) ao
trocar a referência mostra quanto a resposta depende dessa escolha.

= Estabilidade

*Repetição.* Três execuções e a troca de 1 para 2 threads dão diferença máxima #fmt(ES.repeticao_max_diff, d: 1). Isso
só confirma que o TreeSHAP é determinístico. Um método determinístico repete o resultado mesmo que seja muito sensível
à entrada, então a repetição não diz nada sobre estabilidade.

*Perturbação plausível.* Para cada solicitação criam-se 30 vizinhos. As features monetárias recebem ruído
multiplicativo, as frações recebem ruído aditivo proporcional ao desvio no treino, e atividade e relacionamento
variam um mês. Setor, canal, prazo, atrasos e consultas ficam fixos, porque mudá-los não é uma mudança pequena. Depois
reaplicam-se os limites e as relações do dicionário, como despesas entre 10% e 85% da receita, dívida até nove receitas
e relacionamento menor que a atividade, e todo vizinho é conferido por `check_plausible`.

*Escolha do ruído na validação.* A regra, declarada antes de olhar o teste, escolhe o maior ruído da grade 1%, 2% e 5%
cuja mediana de |Δf| na validação fica abaixo de 0,10 log-odds. As medianas foram
#R.estabilidade.ruido_validacao.map(r => fmt(r.delta_f_mediana, d: 3)).join(", ", last: " e "), então o ruído de
5% foi congelado na configuração. A regra não chegou a restringir, o que o relatório declara.

#figure(image(FIG + "estabilidade_perturbacao.png", width: 92%),
  caption: [Teste, 150 solicitações sorteadas mais os 3 casos, com 30 vizinhos cada.])

#let TG = ES.teste_geral
No teste, o Spearman entre os |φ| originais e os do vizinho tem mediana #fmt(TG.spearman_mediana, d: 3), o Jaccard
do top-5 tem média #fmt(TG.jaccard_topk_medio), a feature principal se mantém em #pct(TG.top1_igual_frac, d: 0) dos
vizinhos e o grupo principal em #pct(TG.top1_grupo_igual_frac, d: 0).

*Quando uma mudança é esperada.* Uma mudança na explicação, Jaccard abaixo de 0,6, é esperada se a própria nota mudou
pelo menos 0,10 log-odds e problemática se a nota ficou praticamente igual. Os limiares foram fixados a priori. O
resultado é #pct(ES.teste_mudancas.estavel) de vizinhos estáveis, #pct(ES.teste_mudancas.esperada) de mudanças
esperadas e #pct(ES.teste_mudancas.problematica) de problemáticas. As faixas de risco baixo e médio trocam a feature
principal com mais frequência, porque nelas as contribuições são pequenas e próximas.

= Tempo

Mediana de 5 repetições após 1 aquecimento, com `thread_count=2`, num #R.ambiente.cpu_model.replace("(R)", "").replace("(TM)", "")
com Python 3.12 e CatBoost #R.ambiente.packages.catboost. A carga média da máquina no início da execução era
#fmt(R.ambiente.load_avg_1_5_15m.at(0), d: 1). O path-dependent não tem amostra de referência explícita, porque usa as
coberturas das folhas guardadas no modelo.

#table(
  columns: (1fr, auto, auto, auto),
  align: (left, right, right, right),
  table.header[Etapa][1 linha][100 linhas][2.700 linhas],
  [preparação, montar o Pool], [#ms("preparacao: montar Pool", 1, d: 2)], [#ms("preparacao: montar Pool", 100, d: 2)], [#ms("preparacao: montar Pool", 2700, d: 2)],
  [TreeSHAP, modo `Auto`], [#ms("explicacao: TreeSHAP shap_mode=Auto", 1)], [#ms("explicacao: TreeSHAP shap_mode=Auto", 100, d: 0)], [#ms("explicacao: TreeSHAP shap_mode=Auto", 2700, d: 0)],
  [TreeSHAP, modo `UsePreCalc`], [#ms("explicacao: TreeSHAP shap_mode=UsePreCalc", 1, d: 0)], [#ms("explicacao: TreeSHAP shap_mode=UsePreCalc", 100, d: 0)], [#ms("explicacao: TreeSHAP shap_mode=UsePreCalc", 2700, d: 0)],
  [TreeSHAP, modo `NoPreCalc`], [#ms("explicacao: TreeSHAP shap_mode=NoPreCalc", 1)], [#ms("explicacao: TreeSHAP shap_mode=NoPreCalc", 100, d: 0)], [#ms("explicacao: TreeSHAP shap_mode=NoPreCalc", 2700, d: 0)],
  [prever, para comparação], [#ms("contexto: predict", 1, d: 2)], [#ms("contexto: predict", 100, d: 2)], [#ms("contexto: predict", 2700, d: 2)],
)

Carregar o modelo leva #ms("preparacao: carregar modelo", 0, d: 1), e explicar um caso isolado, montando o Pool e
calculando o SHAP, leva #ms("explicacao por caso: Pool", 1). O modo `UsePreCalc` paga um custo fixo de pré-cálculo e
depois custa pouco por linha, enquanto o `NoPreCalc` cresce linearmente. Os modos dão φ idênticos, verificado por teste,
então o compromisso entre custo e qualidade aqui é só de organização do trabalho. No intervencional, a seção 8 mostra
que fundo maior custa mais e erra menos. Os absolutos variam de 30% a 40% entre execuções na mesma máquina, enquanto as
proporções se mantêm.

= Extensão · SHAP por grupos

== O problema que ele resolve
#let CA = IV.cancelamento_grupo_valores_rs.path_dependent
Por feature, o SHAP reparte o efeito de uma razão entre o numerador e o denominador de modo arbitrário. Para medir isso,
compara-se, dentro das 5 features em reais, a soma dos |φᵢ| com o |Σφᵢ| do grupo. A diferença é a massa que se cancela.
Nas 300 solicitações, a mediana da massa cancelada é #fmt(CA.massa_cancelada_mediana) log-odds, contra uma contribuição
líquida de #fmt(CA.contribuicao_liquida_mediana). As features se empurram em sentidos opostos quase o dobro do efeito
que sobra.

== Os oito grupos
Os grupos foram fixados antes de olhar o teste, pelo significado no dicionário e pelas correlações do treino. As 5
features em reais ficam juntas porque o dicionário define despesas, dívida e valor solicitado em relação à receita.
Separá-las em liquidez e endividamento deixaria a receita num grupo e o valor solicitado em outro, e o artefato voltaria.

#table(
  columns: (auto, 1fr),
  table.header[Grupo][Features],
  ..GN.map(((g, nome)) => ([#nome], [#GR.definicao.at(g).map(f => raw(f)).join(", ")])).flatten(),
)

== Duas formas de calcular
*Soma dos φ do grupo.* Custo zero, mesma referência do método principal e a soma continua fechando. É a forma usada nos
textos para leigos e nos waterfalls por grupo.

*Grupo como jogador.* É a mesma regra de Shapley da seção 3.2, mas com os 8 grupos como jogadores, o que dá
2⁸ = #GR.shapley_grupo_vs_soma_path.coalizoes coalizões. Um grupo não revelado recebe os valores de cada uma das
#GR.shapley_grupo_vs_soma_path.fundo linhas de um fundo sorteado do treino, e o palpite é a média das saídas. O
cálculo é exato por força bruta e custa #fmt(GR.shapley_grupo_vs_soma_path.ms_por_caso, d: 0) ms por caso.

As duas formas concordam. O grupo principal coincide em #pct(GR.shapley_grupo_vs_soma_path.top1_igual_frac, d: 0) das
solicitações, e a maior diferença entre elas tem mediana de #fmt(GR.shapley_grupo_vs_soma_path.dif_abs_max_mediana)
log-odds. O custo dos grupos é a granularidade, porque um grupo não diz qual valor em reais pesou mais.

= Extensão · TreeSHAP intervencional

== O que muda
A única diferença está no significado de "não revelado". No intervencional, a feature recebe o valor de cada linha de
um fundo sorteado do treino, e o palpite é a média das saídas. Assim, φ₀ passa a ser a média de f no fundo. Com o treino
inteiro de fundo, φ₀ = #fmt(IV.phi0_treino_inteiro, d: 3). O CatBoost faz esse cálculo nativamente, com
`get_feature_importance(type="ShapValues", reference_data=fundo)`, sem nenhuma dependência nova.

== Tamanho do fundo
Cada tamanho foi sorteado 3 vezes e comparado com o fundo igual ao treino inteiro, nas mesmas 300 solicitações da
fidelidade.

#table(
  columns: (auto, auto, auto, auto, auto),
  align: (right, right, right, right, right),
  table.header[Fundo][φ₀ médio][Erro relativo dos φ][Jaccard top-5][Tempo por caso],
  ..(50, 200, 1000).map(n => { let f = fundo(n); (
    [#n], [#fmt(f.phi0)], [#pct(f.erro_rel_l1_mediana_vs_treino)], [#fmt(f.jaccard_top5_vs_treino)], [#fmt(f.ms_por_caso, d: 1) ms],
  ) }).flatten(),
  [12.600], [#fmt(IV.phi0_treino_inteiro)], [referência], [1,00], [#fmt(fundo(12600).ms_por_linha_lote, d: 0) ms por linha em lote],
)

== Fidelidade nas mesmas condições
A comparação usa as mesmas solicitações, os mesmos subconjuntos e as mesmas linhas de referência da seção 5, com
fundo de 200 linhas.

#let FP = IV.fidelidade.path_dependent
#let FV = IV.fidelidade.intervencional
#table(
  columns: (1fr, auto, auto),
  align: (left, right, right),
  table.header[Medida][Path-dependent][Intervencional],
  [AOPC na ordem da explicação], [#fmt(FP.aopc_phi_desc)], [#fmt(FV.aopc_phi_desc)],
  [AOPC na ordem inversa], [#fmt(FP.aopc_inversa)], [#fmt(FV.aopc_inversa)],
  [R² com referência mediana], [#fmt(FP.r2_mediana)], [#fmt(FV.r2_mediana)],
  [R² com linha sorteada do treino], [#fmt(FP.r2_linha_treino)], [#fmt(FV.r2_linha_treino)],
)

O resultado é um empate. Esperava-se alguma vantagem do intervencional com a referência de linha do treino, que é o
jogo dele, mas a diferença fica em centésimos.

== Concordância entre os métodos
#let CF = IV.concordancia_com_path
Por feature, a feature principal coincide em #pct(CF.por_feature.top1_igual_frac, d: 0) das solicitações e o Jaccard
do top-5 é #fmt(CF.por_feature.jaccard_topk_medio). Por grupo, o grupo principal coincide em
#pct(CF.por_grupo.top1_igual_frac, d: 0), ou #pct(CF.por_grupo_treino_inteiro.top1_igual_frac, d: 0) com o treino
inteiro de fundo. No intervencional, a massa cancelada no grupo em reais sobe para
#fmt(IV.cancelamento_grupo_valores_rs.intervencional.massa_cancelada_mediana), porque substituir features
independentemente quebra ainda mais as correlações entre receita e valor solicitado. A conclusão é que a escolha do
método muda a leitura por feature, mas não a leitura por grupo.

== Uma descoberta na verificação
Para validar o código, o Shapley exato por força bruta foi comparado ao CatBoost. Quando só features numéricas variam,
os dois coincidem em 10⁻¹⁶. Quando setor e canal variam, diferem em até 0,004 log-odds. A causa provável são features
internas do modelo que combinam variáveis, setor com canal e canal com a variação da receita acima de 16,7%. O CatBoost
reparte o crédito dessas combinações entre as variáveis de origem, o que é uma aproximação do Shapley exato. O efeito é
pequeno e está coberto por um teste.

= Decisões de projeto

#table(
  columns: (auto, 1fr, 1fr),
  table.header[Decisão][Alternativa][Motivo],
  [TreeSHAP path-dependent], [KernelSHAP ou LIME], [Exato e determinístico para árvores, em milissegundos. Os outros amostram, são aproximados e mais lentos.],
  [Escala de log-odds], [probabilidade], [É a escala em que o modelo soma as árvores. Em probabilidade a explicação deixa de ser aditiva.],
  [Casos por quantil 5, 50 e 95%], [escolha manual], [Reproduzível e independente do rótulo observado.],
  [Referência mediana na fidelidade], [linha sorteada do treino], [Determinística e plausível. A linha sorteada foi usada como segunda referência.],
  [Ruído escolhido na validação], [escolher no teste], [Exigência do enunciado. O teste fica livre de ajustes.],
  [Atrasos e setor fixos na perturbação], [perturbar tudo], [Mudanças discretas não são pequenas. Testá-las é uma melhoria futura.],
  [Texto para leigos por grupo], [por feature], [Evita o sinal enganoso das features em reais.],
  [Intervencional nativo do CatBoost], [biblioteca `shap`], [Nenhuma dependência nova e o mesmo tratamento das categóricas.],
)

= Crítica e limitações

- *Dados sintéticos.* O alvo vem de uma fórmula logística com ruído, então as conclusões valem para este modelo e este
  gerador, não para crédito real.
- *Correlações.* Por feature, o efeito de uma razão é repartido de forma arbitrária. Os grupos resolvem a leitura, com
  perda de granularidade.
- *Referência.* "Aumenta o risco" significa aumentar em relação a #pct(R.p_ref). A fidelidade depende da referência, e o
  intervencional depende do sorteio do fundo.
- *Fidelidade e utilidade.* Dezenove contribuições reproduzem f exatamente, mas uma pessoa lê três ou quatro grupos.
  Interações ficam diluídas nas contribuições individuais.
- *Estabilidade.* Testada para ruído contínuo de 5%. Mudanças discretas, como um atraso a mais ou outro setor, ficaram
  de fora, e nelas a explicação pode e deve mudar.
- *Causalidade.* O SHAP descreve o modelo, não o mundo. Não é recomendação do tipo "reduza X para baixar o risco".

*Melhoria.* Investigaria um SHAP condicional ou por grupos com uma referência que respeite as razões, por exemplo um
fundo amostrado condicionalmente ao porte do negócio, e a estabilidade a mudanças discretas.

= Reprodução e engenharia

== Comandos
```bash
uv sync                    # Python 3.12 e versões fixadas iguais às do pacote oficial
make all                   # pipeline completo, cerca de 1,5 min, saídas em outputs/
make test                  # testes automáticos
make quick                 # versão reduzida, saídas em outputs/quick/
make explain ID=S0006518   # explica uma solicitação pelo ID
make docs                  # recompila REPORT.pdf e DOCUMENTACAO.pdf, requer Typst

# troca o explicador principal pelo intervencional, saídas em outputs/intervencional/
uv run python -m xai.run_all --config configs/intervencional.yaml
```

Todos os parâmetros estão em `configs/default.yaml`, inclusive a semente única 20261117.
As etapas 7 e 8 usam geradores derivados da semente e não alteram os números das demais. O SHA-256 do modelo e dos CSVs
é conferido a cada execução.

== Estrutura do código
#table(
  columns: (auto, 1fr),
  table.header[Módulo][Responsabilidade],
  [`data.py`], [Carga, SHA-256, contrato de entrada igual ao `predizer.py`, limites do dicionário e `check_plausible`.],
  [`explain.py`], [`TreeShapCatBoost` e `TreeShapInterventional`, com a interface comum `explain(X) -> (phi, phi0)`.],
  [`groups.py`], [Os 8 grupos, a soma por grupo, o cancelamento e o Shapley exato por força bruta.],
  [`cases.py`], [Seleção dos casos, waterfall e texto para leigos.],
  [`fidelity.py`], [Curvas de deleção, AOPC e infidelidade.],
  [`stability.py`], [Vizinhos plausíveis e medidas de estabilidade por feature e por grupo.],
  [`timing.py`], [Benchmark com aquecimento, mediana e IQR.],
  [`compare.py`], [Etapas 7 e 8, a comparação com o intervencional e os grupos.],
  [`explicar.py`], [Linha de comando para explicar uma solicitação pelo ID.],
  [`run_all.py`], [Orquestrador das etapas 0 a 8.],
)

== Testes
Os testes verificam a aditividade e a igualdade entre σ(f) e o `predict_proba`, o determinismo e a igualdade entre os
modos de cálculo, a vitória da explicação sobre a ordem aleatória na deleção, a plausibilidade dos dados e dos
vizinhos, a partição dos grupos, a soma por grupo, a referência do intervencional, a força bruta contra o CatBoost, a
seleção dos três casos, a troca de explicador pela configuração e a validade do JSON gerado.

== Saídas e log
A pasta `outputs/figures/` tem os waterfalls, a curva de deleção e a figura de estabilidade. A pasta `outputs/tables/`
tem um CSV por análise e o `resumo.json`, com todos os números do relatório. A pasta `outputs/logs/` tem o
`run_manifest.json`, com a configuração, a CPU, a carga e as versões, e o `run_<data>.jsonl`, com um evento por linha.
Cada evento traz o horário, o número da etapa, o nome do evento e os parâmetros, a duração ou as métricas
correspondentes. O JSON é estrito, então valores indefinidos aparecem como `null`, nunca como `NaN`. No terminal, o
mesmo log aparece agrupado sob um cabeçalho por etapa, de 0 a 8, com o tempo decorrido e os números abreviados.

#table(
  columns: (auto, 1fr),
  table.header[Etapa][Eventos no log],
  [0 · integridade], [`hashes`, `data`],
  [1 · exploração], [`plausibility_original`, `top_correlations`],
  [2 · explicação], [`explainer`, `explain_test`, `additivity`, `global_importance_top5`],
  [3 · casos], [`cases`],
  [4 · fidelidade], [`reference`, `fidelity_deletion`, `fidelity_aopc`, `fidelity_infidelity`],
  [5 · estabilidade], [`stability_repeat`, `stability_noise_selection`, `stability_test`],
  [6 · tempo], [`timing`, um evento por medida],
  [7 · intervencional], [`interventional_background`, `interventional_vs_path`, `interventional_fidelity`, `group_cancellation`],
  [8 · grupos], [`group_shapley`],
)

#pagebreak(weak: true)
#heading(numbering: none)[Apêndice · as 19 features]

#let FEATS = (
  ("receita_mensal", "Receita mensal de referência, de R\$ 2.000 a R\$ 300.000", "valores em reais"),
  ("variacao_receita_3m", "Variação relativa da receita em 3 meses", "tendência da receita"),
  ("volatilidade_receita_6m", "Coeficiente de variação da receita em 6 meses", "tendência da receita"),
  ("tempo_atividade_meses", "Tempo de funcionamento, de 6 a 240 meses", "tempo de atividade"),
  ("margem_liquida", "Margem líquida estimada, pode ser negativa", "margem de lucro"),
  ("saldo_medio", "Saldo médio disponível", "valores em reais"),
  ("despesas_fixas_mensais", "Despesas fixas, de 10% a 85% da receita", "valores em reais"),
  ("divida_atual", "Dívidas anteriores, até nove receitas", "valores em reais"),
  ("comprometimento_receita", "Parte da receita comprometida com prestações", "receita comprometida"),
  ("percentual_vendas_cartao", "Participação do cartão na receita", "perfil das vendas"),
  ("taxa_chargeback_90d", "Taxa de contestações em 90 dias", "perfil das vendas"),
  ("atrasos_12m", "Ocorrências de atraso em 12 meses", "histórico de crédito"),
  ("consultas_credito_6m", "Consultas de crédito em 6 meses", "histórico de crédito"),
  ("valor_solicitado", "Crédito pedido, até quatro receitas", "valores em reais"),
  ("prazo_meses", "Prazo de 6, 12, 18 ou 24 meses", "prazo, setor e canal"),
  ("ticket_medio", "Valor médio de uma venda", "perfil das vendas"),
  ("relacionamento_meses", "Relacionamento com a instituição, até o tempo de atividade", "tempo de atividade"),
  ("setor", "varejo, serviços, alimentação, comércio online ou outros", "prazo, setor e canal"),
  ("canal_origem", "aplicativo, indicação ou parceiro", "prazo, setor e canal"),
)
#table(
  columns: (auto, 1fr, auto),
  table.header[Feature][Definição resumida][Grupo],
  ..FEATS.map(((f, d, g)) => (raw(f), [#d], [#g])).flatten(),
)
A definição completa está em `docs/DICIONARIO_DADOS.md`.
