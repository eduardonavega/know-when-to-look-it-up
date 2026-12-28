# Know When to Look It Up: código

## Instalar e correr (Windows)

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
.venv/Scripts/python -m pip install -r requirements.txt
.venv/Scripts/python run_cp1.py --n 1000 --k 5 --exclude-dev
```

`--exclude-dev` deixa de fora as perguntas do conjunto de desenvolvimento (`results/dev/dev_questions.csv`). A amostra é estratificada: 250 perguntas por quartil de popularidade, com os quartis calculados sobre todo o PopQA. Os resultados originais com 200 perguntas ficam arquivados em `results/cp1_n200/` e `results/cp2_n200/`.

Para recalcular as métricas e os gráficos a partir de `results/cp1/predictions.csv`, sem voltar a correr o LLM:

```bash
.venv/Scripts/python run_cp1.py --rescore
```

O PopQA fica em `data/popqa.tsv` (https://huggingface.co/datasets/akariasai/PopQA).
Os resultados ficam em `results/cp1/`: `summary.json`, `predictions.csv`,
`reliability.png` e `accuracy_by_popularity.png`.

## Ficheiros

| Ficheiro | O que faz |
|---|---|
| `kg.py` | Vai buscar os triplos (sujeito, relação, ?) à Wikidata por SPARQL e guarda-os em cache. Se o endpoint público estiver a limitar pedidos, usa a API `wbgetentities`, que devolve os mesmos triplos. |
| `llm.py` | LLM aberto (Qwen2.5-1.5B-Instruct, em CPU). Dá a resposta greedy com as log-probabilidades dos tokens e *k* respostas amostradas. |
| `metrics.py` | Avalia se a resposta está correta (protocolo PopQA: alguma resposta ou alias do gold aparece na resposta). Calcula self-consistency, entropia das respostas, ECE, Brier e AUROC. |
| `run_cp1.py` | Junta tudo para o checkpoint 1. |
| `linking.py` | Linking realista (CP2): o LLM extrai (entidade, relação) da pergunta, a pesquisa da Wikidata (`wbsearchentities`) dá até 20 candidatos, ficam os que têm a relação pedida e escolhe-se o primeiro. |
| `policy.py` | Política de decisão (CP2): utilidade esperada de responder, consultar o KG ou abster-se; baselines fixos, limiar de popularidade, oracle e bootstrap. |
| `run_cp2.py` | Junta tudo para o checkpoint 2. Reaproveita as respostas closed-book do CP1. |
| `run_linking_dev.py` | Compara as variantes de linking num conjunto de desenvolvimento separado do teste, para escolher sem olhar para os resultados de teste. |

## O que o CP1 mostra

- **Dados:** amostra estratificada de N perguntas do PopQA, com o mesmo número em cada quartil de popularidade da entidade.
- **B1, responder sempre sem consulta:** o LLM responde só com a memória que tem.
- **B2, consultar sempre o KG:** os factos da Wikidata para o (sujeito, relação) são dados ao LLM como contexto.
  ⚠️ Usa *oracle linking*: o PopQA já traz o QID do sujeito e a relação, por isso o B2 é um **limite superior/diagnóstico**, não um sistema realista. O sistema realista, em que o LLM extrai a entidade e a relação da pergunta, é para o CP2.
- **Sinais de incerteza no closed-book:** probabilidade da sequência (média geométrica por token), self-consistency com *k* amostras, entropia das respostas (clusters por igualdade exata; a semantic entropy com NLI fica para o CP2).
- **Calibração (antevisão):** Platt scaling sobre a log-probabilidade e regressão logística com popularidade + relação (antevisão do baseline B4), ambas com validação cruzada de 5 folds.

## Limitações atuais (e o que fica para o CP2)

- O modelo é pequeno (1.5B, CPU) e a amostra também. Para os resultados finais devemos usar um modelo de 7–8B numa GPU (ex.: Google Colab) e mais perguntas.
- Falta a ligação realista entidade/relação → SPARQL, a semantic entropy, a confiança verbalizada, a política de decisão em duas fases e os baselines B3–B5.
- O serviço SPARQL público da Wikidata estava a limitar pedidos (1/min) em novembro de 2026. Por isso o código cai para a API da Wikidata, e a cache em `data/kg_cache.json` evita repetir pedidos.


## Checkpoint 2

```bash
.venv/Scripts/python run_linking_dev.py
.venv/Scripts/python run_cp2.py
.venv/Scripts/python run_cp2.py --rescore
```

O `run_linking_dev.py` escolhe a variante de linking num conjunto de desenvolvimento (200 perguntas do PopQA que não estão no teste) e grava `results/dev/linking_dev.json`. O `run_cp2.py` lê `results/cp1/predictions.csv` e reaproveita as respostas closed-book, as log-probabilidades e as confianças do CP1; o LLM só faz duas gerações novas por pergunta: extrair (entidade, relação) e responder com os factos encontrados. Opções úteis: `--dtype bfloat16` (metade da memória), `--candidates` (candidatos da pesquisa, 20 por omissão), `--query-cost`, `--penalty`, `--reward`.
Os resultados ficam em `results/cp2/`: `summary_cp2.json`, `predictions_cp2.csv`, `utility_vs_query_cost.png`, `policy_actions.png` e `accuracy_by_popularity_cp2.png`. As pesquisas ficam em cache em `data/search_cache.json` e os factos em `data/kg_cache.json`; se a Wikidata limitar pedidos, o progresso fica guardado e basta voltar a correr.

## Do CP1 para o CP2: o que mudou e porquê

| Mudança | Porquê |
|---|---|
| **Oracle linking → linking realista.** O QID e a relação do PopQA deixam de ser entrada do sistema e passam a servir só para avaliar. | No CP1 o B2 recebia a entidade certa já identificada, por isso acertava 96,5%. Assim o KG nunca falhava, consultar era sempre a melhor opção e a decisão ficava trivial. Num sistema real só existe o texto da pergunta. |
| **O LLM extrai `entidade \| relação` com 3 exemplos (few-shot) e a lista das 16 relações.** | Um modelo pequeno segue mal instruções só por texto: tende a responder à pergunta ou a mudar o formato. Os exemplos mostram o formato pretendido sem treinar o modelo, e a lista fechada garante que a relação tem sempre uma propriedade da Wikidata correspondente. |
| **Pesquisa por nome na Wikidata, com 20 candidatos em vez de 5.** | Há muita ambiguidade de nomes: "Execution", "Hell" ou "Story" têm dezenas de entidades. Com 5 candidatos a entidade certa muitas vezes nem aparecia. Com 20, passa a estar entre os candidatos em 73% das perguntas de teste (1000 perguntas). |
| **Só ficam os candidatos que têm a relação pedida.** | É o que fazemos quando falamos com alguém e sabemos que várias coisas têm o mesmo nome: damos contexto. Aqui o contexto vem da própria pergunta e do KG: se a pergunta é sobre o realizador, só entidades com a propriedade "director" (filmes, séries) fazem sentido, e o conceito de "execução" é descartado. |
| **Conjunto de desenvolvimento separado (`run_linking_dev.py`).** | Escolher variantes a olhar para as perguntas de teste é sobreajuste: os números sobem mas deixam de valer para perguntas novas. As escolhas de linking foram feitas em 200 perguntas diferentes e só depois aplicadas ao teste. |
| **Política de decisão em duas fases, por utilidade esperada.** | É o objetivo do projeto (G3 da proposta): usar a incerteza para decidir entre responder, consultar e abster, e não só reportá-la. Antes da consulta decide-se se vale a pena consultar; depois, se a resposta com o KG é boa o suficiente. |
| **Concordância LLM-KG como sinal depois da consulta.** | Se a resposta que o LLM deu sozinho aparece nos factos da Wikidata, duas fontes independentes confirmam-se e a resposta é muito provavelmente certa. |
| **Baselines B3, B4 e B5, e o oracle.** | Cada um isola uma peça: a regra de popularidade (Mallen et al.), a confiança do LLM (B4 não a usa) e a calibração (B5 usa a confiança crua). O oracle mostra o máximo possível. |
| **Regressão isotónica além do Platt.** | Prometida na proposta. É mais flexível (uma função em escada crescente em vez de uma curva em S) e serve para ver se o método de calibração muda as decisões. |
| **Intervalos de confiança por bootstrap, incluindo emparelhados.** | Com 200 perguntas é preciso saber se as diferenças entre políticas são reais. O emparelhado compara as políticas pergunta a pergunta. |
| **Mais perguntas: 200 → 1000.** | Com 200 perguntas só havia 30 respostas certas no B1: os intervalos de confiança eram largos e uma relação podia ficar sobre-representada num quartil por acaso (o Q1 tinha 10 perguntas de `country`). Com 1000, os intervalos ficam cerca de duas vezes mais estreitos e cada relação aparece em número suficiente para os modelos aprenderem o seu efeito. |
| **Modelo pequeno (Qwen2.5-1.5B), de propósito.** | O projeto corre em CPU, sem GPU, e cada pergunta exige 7 gerações no CP1. Um modelo de 1,5B torna isso possível em horas e não em dias. É um modelo fraco (acerta 13,5% sozinho), o que torna o problema interessante: quase sempre vale a pena consultar o KG. Um modelo de 7 a 8B (no Colab, quantizado a 4 bits) é a extensão natural: sabendo mais sozinho, a confiança calibrada passaria mais vezes de 0,5 e a primeira fase da política teria mais peso. |
| **Reaproveitar as respostas do CP1.** | Poupa tempo (2 gerações por pergunta em vez de 7) e garante que o B1 é exatamente o mesmo nos dois checkpoints. |

### Limitações do CP2

- A popularidade usada na política vem do PopQA; num sistema real teria de ser obtida depois do linking.
- Com o modelo de 1,5B a accuracy closed-book é 13,5% e a confiança calibrada só passa 0,5 em 1,4% das perguntas, por isso a política quase nunca responde sem consultar. Com um modelo maior a primeira fase deve ter mais impacto.
- Parte das perguntas do PopQA é ambígua por natureza: "Who was the director of Execution?" não diz qual dos filmes com esse nome, e o PopQA escolheu um. Nenhum sistema acerta sempre nesses casos.
- Mesmo com 1000 perguntas, a diferença entre a nossa política e o B4 não é significativa.

## Amostra de 1000 perguntas

Com 200 perguntas os intervalos de confiança eram largos (só 30 respostas certas no B1) e a popularidade estava confundida com o tipo de relação. A amostra passou para 1000 perguntas, sem sobreposição com o conjunto de desenvolvimento. A escolha dos 20 candidatos, feita no desenvolvimento, não mudou. Os números abaixo foram obtidos com o Qwen2.5-1.5B em `bfloat16`.

| | 200 perguntas | 1000 perguntas |
|---|---|---|
| B1 closed-book | 15,0% | 13,5% |
| B2 com oracle linking | 96,5% | 94,9% |
| B2 com linking realista | 63,5% | 61,3% |
| Entidade certa no linking | 62,5% | 57,6% |
| Confiança do B1: Platt (AUROC / ECE) | 0,823 / 0,058 | 0,846 / 0,041 |
| Confiança do B1: isotónica (AUROC / ECE) | 0,812 / 0,037 | 0,837 / 0,023 |
| Confiança do B1: LR(popularidade, relação) (AUROC / ECE) | 0,765 / 0,068 | **0,871 / 0,031** |
| `p_post` (AUROC) | 0,656 | 0,715 |
| Utilidade: nossa política (IC 95%) | +0,30 (+0,21 a +0,39) | +0,25 (+0,21 a +0,29) |
| Utilidade: B4 | +0,29 | +0,24 |
| Utilidade: B2 sempre KG | +0,17 | +0,13 |
| Utilidade: B5 confiança crua | +0,03 | −0,06 |
| Utilidade: oracle | +0,60 | +0,58 |

### Como ler estes números

- **Utilidade:** pontos médios por pergunta: +1 por resposta certa, −1 por resposta errada, 0 por abster, −0,1 por cada consulta ao KG. Positiva quer dizer que o sistema ganha mais com acertos do que perde com erros e consultas; negativa quer dizer que seria melhor não responder a nada. Exemplo, a nossa política em 1000 perguntas: 418 certas, 110 erradas e 616 consultas, (418 − 110 − 61,6) / 1000 = +0,25.
- **IC 95%:** intervalo de confiança por bootstrap. Reamostram-se as 1000 perguntas 2000 vezes e guarda-se o intervalo onde cai a utilidade média em 95% das vezes. Um intervalo estreito quer dizer que o valor é estável; se dois intervalos emparelhados não incluem 0, a diferença entre políticas é real.
- **Oracle:** sabe de antemão que respostas estão certas. Responde só quando pelo menos uma fonte acerta (o LLM sozinho ou o KG), o que acontece em 62,8% das perguntas; nas outras abstém-se, porque responder daria −1.

O que muda com mais perguntas:

- **Os intervalos ficam cerca de duas vezes mais estreitos.** A nossa política é significativamente melhor do que o B2, o B3 e o B5 (diferença emparelhada contra o B5: +0,27 a +0,35). O empate com o B4 mantém-se.
- **A confiança crua passa a ser claramente prejudicial:** o B5 tem utilidade negativa, com o intervalo todo abaixo de 0.
- **A LR(popularidade, relação) passa a ser a melhor confiança para o B1** (AUROC 0,871 contra 0,846 do Platt). Com 200 perguntas, o tipo de relação estava mal representado; com 1000, o modelo aprende bem que relações como `country` ou `capital` são fáceis e `director` ou `producer` quase impossíveis para este LLM. Combinar a log-prob do LLM com a relação e a popularidade num só modelo é o próximo passo natural.
- **O B3 (limiar de popularidade) fica igual ao B2:** o limiar aprendido manda consultar sempre. Mesmo nas entidades mais populares o LLM sozinho só acerta 26%, contra 69% com o KG, por isso consultar é sempre melhor; e o B3 não tem a opção de abster.
- **A nossa política, o B4 e a versão isotónica empatam** porque partilham o `q_pre` e o `p_post` e só diferem na confiança do LLM sozinho. Essa confiança quase nunca passa 0,5, o valor a partir do qual compensa responder sem consultar, por isso as três tomam a mesma decisão em 93% das perguntas.


## Relatório final: sinais novos e análise completa

O que a proposta prometia e faltava foi feito para o relatório final (`report/report.pdf`):

```bash
.venv/Scripts/python run_signals.py --dtype bfloat16
.venv/Scripts/python run_analysis.py
```

- `run_signals.py` acrescenta dois sinais de incerteza às 1000 perguntas: a **confiança verbalizada** (o modelo diz de 0 a 100 se a sua resposta está certa) e a **semantic entropy** (as 5 respostas amostradas são agrupadas por significado com o DeBERTa-large-MNLI, com implicação nos dois sentidos). Grava `results/signals/signals.csv` e guarda o progresso em cache, por isso pode ser interrompido e retomado.
- `run_analysis.py` não corre o LLM. Junta tudo e produz `results/analysis/`: `summary_analysis.json`, `by_relation.csv`, `examples.csv` e as figuras do relatório. Inclui o temperature scaling, o Naive Bayes (B4'), uma LR com todos os sinais, ablações (antes e depois da consulta), curvas risk-coverage e AURC, sensibilidade ao custo e à penalização, transferência entre quartis de popularidade, folds agrupados por sujeito e análise de erros.
- Nos modelos de antes da consulta, a relação usada é a **extraída pelo LLM** e não a do PopQA, porque um sistema real não a conhece. Por isso, e por usar os mesmos folds de todos os outros modelos, o B4 passa de +0,240 para +0,241.

| Resultado | Valor |
|---|---|
| Confiança verbalizada: AUROC / ECE | 0,676 / 0,613 (diz 100% em 48,9% das respostas, que só acertam 22,1%) |
| Semantic entropy: AUROC | 0,839 (log-prob: 0,850) |
| LR com todos os sinais: AUROC / ECE / Brier | 0,917 / 0,015 / 0,067 (o melhor) |
| Utilidade: LR com todos os sinais | +0,253 (IC95 0,213 a 0,293) |
| LR com todos os sinais vs B4 (emparelhado) | +0,003 a +0,022 (pequena mas significativa) |
| Sem a abstenção depois da consulta | +0,196 (em vez de +0,246) |
| B2 com abstenção depois da consulta | +0,237 (em vez de +0,126) |
| Erros do B2 realista causados pelo linking | 85% |

A conclusão principal: a maior parte do ganho vem de **abster depois de uma consulta duvidosa**, e o ponto fraco é o linking, não a cobertura do KG. Com um modelo de 1,5B, a relação e a popularidade explicam quase tudo o que o modelo sabe, por isso o baseline barato fica quase empatado.

### O que a Literature Review previa e foi acrescentado

| Ponto da Literature Review | Onde está | Resultado |
|---|---|---|
| Comparar políticas com o mesmo orçamento de consultas | `matched_query_budget` no `summary_analysis.json`, tabela 5 do relatório | A LR com todos os sinais é a melhor em todos os orçamentos. Consultar primeiro as entidades menos populares não é melhor do que ao acaso. |
| Dados separados para ajustar e para avaliar | `disjoint_split_half` | Duas metades disjuntas, ajusta numa e avalia na outra, 10 repetições. A ordem mantém-se: LR com todos os sinais 0,246, Platt 0,238, B4 0,236, B2 0,126. |
| Resultados por relação | `by_relation.csv`, tabela 2 do relatório | `director`, `screenwriter`, `genre` e `producer` quase não dão utilidade (títulos ambíguos e o modelo não sabe nada). |
| Auditoria manual de erros e desatualização temporal | `audit_candidates.csv` e `audit_labels.csv`, tabela 7 do relatório | Dos 51 erros do KG com oracle linking: 15 são respostas certas rejeitadas pela comparação estrita, 14 erros de leitura do LLM, 13 factos em falta, 7 rótulos diferentes e só 2 mudanças no tempo. |
| Separar cobertura da recuperação e correção final | Tabela 1 do relatório | Factos encontrados em 86,2%, resposta certa entre os factos em 60,0%, resposta final certa em 61,3%. |
| Efeito da desigualdade de Jensen (a política subestima o valor de consultar) | `jensen_lower_bound`, secção 5.3 do relatório | Consultar as 384 perguntas abandonadas sem consulta daria 168 certas e 139 erradas, -0,009 por pergunta. A regra exata (aproximada por decis de q) consultaria tudo e daria 0,237 em vez de 0,246; a diferença não é significativa. |
