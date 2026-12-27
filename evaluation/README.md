# Avaliação e métricas

Para a maioria dos casos, use `run <dataset>`: ele prepara os dados e
avaliadores, executa a inferência e gera o relatório. Execute da raiz do
repositório; requisitos e downloads estão no [README](../README.md) e no guia de
[datasets](../datasets/README.md).

Os relatórios mostram avisos recebidos do Core. `reported_warnings` indica que
um caso precisa de revisão, mas não significa automaticamente uma falha;
`unknown` ou `not_available` significam evidência
insuficiente, por exemplo em previsões importadas ou metadados antigos. A
ausência de avisos não garante execução sem degradação: o Core pode não propagar
falhas de enriquecimento matemático. Em páginas com fórmula, a falta de
`pddl_formula_diagnostics` mantém o processamento como `unknown`, mesmo com uma
lista de avisos vazia. As métricas avaliam o Markdown produzido. Na comparação,
`processing_review` sinaliza a revisão independentemente da regressão de qualidade.
Use `compare --fail-on-processing-review` para fazer um gate retornar falha
quando a evidência de processamento for insuficiente.

## Preparar os avaliadores e conferir o ambiente

```bash
uv run acessilia-benchmark setup
uv run acessilia-benchmark doctor --acessilia-repo ../acessilia
```

`setup` baixa os avaliadores oficiais nas revisões do
[catálogo](../datasets/registry.json) e prepara `evaluation/.venv/` com Python
3.11.17. A instalação inicial requer internet. O lock gerado é local e
preservado para manter o ambiente entre execuções.

`doctor` confere manifests, avaliadores, módulos/configuração do Core, saúde da
API Toolbox e dos providers selecionados no Core em todos os endpoints de
failover. Não executa uma inferência. Sem repositório Core, consulta
`TOOLBOX_BASE_URL` ou `http://127.0.0.1:8002`, sem verificar providers.
`--toolbox-url` substitui os endpoints apenas para o diagnóstico; `predict`
continua usando a configuração do Core. A chave da API é usada em memória para
as consultas autenticadas e não é gravada. Para selecionar outro Python, passe
`--python` a `doctor` e `predict`.

O perfil `basic` roda offline depois do download e do setup. O perfil `full`
também precisa das ferramentas de renderização descritas abaixo.

## Autoverificar os avaliadores

```bash
uv run acessilia-benchmark smoke drdocbench-dev --run check-dr
uv run acessilia-benchmark smoke omnidocbench --run check-omni
```

`smoke` seleciona casos determinísticos, usa referências como previsões e roda
`basic`. Os resultados são identificados como **autoverificação; não são scores
do Acessilia**. Use outro nome a cada execução.

## Executar uma rodada

```bash
uv run --extra datasets acessilia-benchmark run drdocbench-dev \
  --acessilia-repo ../acessilia --limit 10
```

Por padrão, roda todos os casos. `--limit N` reduz a amostra; `--seed 42`
define uma seleção determinística. O perfil automático escolhe `full` para
Dr.DocBench dev, OmniDocBench e olmOCR-Bench, e `runtime` para Dr.DocBench test. Também é
possível executar cada etapa separadamente:

```bash
uv run acessilia-benchmark prepare drdocbench-dev --run baseline --limit 10
uv run acessilia-benchmark predict --run baseline --acessilia-repo ../acessilia
uv run acessilia-benchmark evaluate --run baseline
```

Cada rodada registra dataset, seleção, revisões e hashes. Dr.DocBench usa duas
páginas consecutivas por caso por padrão; `--window-size 1` seleciona uma página
por caso. Não cruza lacunas ou documentos, mas janelas podem se sobrepor. Omni
usa uma página por caso. O limite conta casos, não páginas únicas.

## Seleção fixa DrDocBench-48

O [manifesto DrDocBench-48](../selections/drdocbench-48.json) fixa a ordem de 48
janelas consecutivas de duas páginas. São 96 páginas únicas de 47 documentos,
com os 38 assuntos do Dr.DocBench dev. A ordem segue o manifesto durante a
preparação e a inferência.

O único valor aceito para `selection_policy` é `drdocbench-48`. A validação
confere o hash do inventário canônico, a ordem dos IDs e a curadoria de cada
janela. Isso inclui a fase, a faixa e a pontuação de dificuldade e todos os
dados de continuidade, inclusive a evidência textual. O gerador e a preparação
também validam o conteúdo completo do manifesto, incluindo critérios, atributos
e totais da amostra. Use o arquivo original em UTF-8 sem BOM. A comparação
entre rodadas exige o mesmo arquivo, byte a byte.

Rodadas com identificadores anteriores não passam pela revalidação. Para usar
a seleção atual, prepare uma nova rodada com o manifesto distribuído.

Nas posições 21, 38 e 40, as janelas de `PETS`, `HOUSE&HOME` e
`JUVENILENONFICTION` têm texto pontuável nas duas páginas.

```bash
uv run --extra datasets acessilia-benchmark run drdocbench-dev \
  --run dr48 --acessilia-repo ../acessilia \
  --selection-file selections/drdocbench-48.json
```

Para preparar a mesma rodada e executar as etapas separadamente:

```bash
uv run acessilia-benchmark prepare drdocbench-dev --run dr48 \
  --selection-file selections/drdocbench-48.json
uv run acessilia-benchmark predict --run dr48 --acessilia-repo ../acessilia
uv run acessilia-benchmark evaluate --run dr48 --profile full
```

Use a seed padrão 42 e a janela padrão de duas páginas. Omita `--limit`.
O plano vincula o manifesto, a revisão do snapshot e os hashes das imagens,
anotações JSON e referências Markdown selecionadas. Para reproduzir o manifesto
no snapshot baixado, rode `python -B -X utf8 scripts/select_drdocbench_48.py --verify`.

Os relatórios Markdown, HTML e JSON mostram o total de janelas pontuadas e a
cobertura por métrica. A seção do DrDocBench-48 separa os casos sem métricas
aplicáveis dos casos aplicáveis sem score, com grupos por fase, dificuldade e
continuidade. A continuidade vem da curadoria do manifesto. As métricas do
avaliador continuam sendo as do Dr.DocBench. A amostra é diagnóstica.

## Amostra de desafio OmniDocBench-80

O repositório inclui uma amostra fixa e versionada de 80 páginas, dividida em
cinco grupos: `texto_comum`, `ocr_dificil`, `tabelas`, `formulas` e
`layout_complexo`. Cada grupo tem 16 páginas: 4 fáceis, 6 médias e 6 difíceis,
classificadas por heurísticas próprias da categoria. Cada página aparece em
apenas um grupo. A prioridade na resolução de sobreposição é OCR, fórmulas,
texto comum, tabelas e layout.

Com seed 42, o gerador escolhe páginas dentro das faixas de dificuldade enquanto
procura aproximar as distribuições marginais de origem, idioma e layout do
snapshot original. Também considera diversidade de características dentro de
cada categoria. Para resolver páginas elegíveis em mais de um grupo, a prioridade
é OCR, fórmulas, texto comum, tabelas e layout. A distância de variação total
(TV) entre a amostra e a população está registrada no manifesto para origem,
idioma, layout e a combinação origem×idioma; na seleção fixada, os valores são
0,030, 0,021, 0,025 e 0,055, respectivamente. TV mede essas distribuições
separadamente e não assegura que a distribuição conjunta de origem, idioma e
layout ou os resultados por categoria representem o dataset.

IDs, caminhos de imagem e índices de registro original são únicos. O manifesto
guarda o índice zero-based e o caminho exato da imagem em `OmniDocBench.json`;
consulte [`selections/omnidocbench-80-mapping.csv`](../selections/omnidocbench-80-mapping.csv)
para revisar o vínculo de cada página. A preparação valida esses vínculos contra
as anotações e recusa revisão, hash ou registros divergentes.

```bash
uv run --extra datasets acessilia-benchmark run omnidocbench \
  --run omni80 --acessilia-repo ../acessilia \
  --selection-file selections/omnidocbench-80.json
```

Para separar as etapas, passe o mesmo `--selection-file` a `prepare` e depois
use `predict` e `evaluate`. Não combine a seleção com `--limit`, `smoke` ou uma
seed diferente de 42. Cada caso OmniDocBench continua sendo uma página. O plano
da rodada copia e verifica o manifesto. Os relatórios incluem médias e cobertura
por grupo; `compare` também calcula os deltas por grupo, desde que a seleção e a
cobertura de métricas coincidam.

Esta é uma amostra balanceada por desafios, não pela frequência natural desses
desafios no dataset. O `Overall local` é calculado sem pesos sobre as 80 páginas
e não estima o desempenho no OmniDocBench completo nem corresponde a resultado
oficial. Os relatórios mostram médias e cobertura por categoria e dificuldade;
as distâncias TV são diagnósticos de composição, não pesos ou correções do score.
Para estimar o desempenho médio do conjunto, execute o dataset completo ou monte
uma amostra probabilística com um desenho de seleção apropriado.

O JSON original não oferece um identificador explícito de documento. Quando o
nome do arquivo sugere um documento, o manifesto o registra como inferência; isso
não prova que os casos sejam documentalmente independentes. A amostra não é um
holdout nem uma evidência de generalização para documentos inéditos. Para medir
generalização documental, é necessário um identificador de documento confiável e
uma separação feita por documento.

Para o Core, cada janela Dr é convertida em PDF rasterizado a 72 dpi por
PyMuPDF. JPEGs são preservados sem recompressão; o PDF não tem camada textual nem
referências. Essa entrada fica registrada no plano.

`predict` chama `backend.service.process` e o conversor Markdown do Core. As
requisições contêm identificador e imagens, sem referências.

O Core executa com diretórios isolados em `runs/<rodada>/runtime/` para dados,
logs e temporários. Na engine `pipeline`, cada chamada do adaptador usa um
cache local vazio e temporário, inclusive ao repetir um caso. Assim, o Core
não lê nem altera o cache de processamento do checkout em `var/temp/cache`.
Essa medida não altera caches remotos dos provedores. Para comparar versões
avaliadas antes dessa correção, execute novas inferências em novas rodadas.
Reavaliar o Markdown antigo mantém eventuais respostas reutilizadas.
Por isso, `compare` nos perfis de qualidade e a importação direta da pasta
`predictions` de uma rodada do Benchmark recusam inferências da pipeline sem
evidência de cache isolado em `system.json`. Não copie o Markdown para contornar
essa verificação. Para arquivos externos, a origem precisa ser verificada
por quem os fornece. A engine `structure` não usa o cache de processamento do Core.

O adaptador desativa dry-run e recusa estados inválidos. O
commit do Core, dependências, configuração não secreta e identidade reportada
pela API/providers Toolbox são registrados. `predict` recusa iniciar se algum
provider configurado não estiver saudável. A pré-verificação não garante sucesso
de uma chamada real ao modelo.
`--timeout` define o limite em segundos por caso a partir da criação do
subprocesso. O Benchmark monitora o prazo enquanto grava o checkpoint.
Se o processo terminar antes da gravação, o tempo restante da escrita não
entra na duração da chamada. Ao atingir o limite, o Benchmark encerra o grupo
de processos local. Uma requisição já enviada pode continuar no servidor. Rodadas
incompletas não são pontuadas. Modelos, serviços externos e caches precisam ser
controlados à parte para reproduzir a inferência.

## olmOCR-Bench completo

```bash
uv run --extra datasets acessilia-benchmark run olmocr-bench --acessilia-repo ../acessilia
```

Sem `--limit`, a rodada inclui os 1.403 PDFs originais de uma página. Com
`--limit`, a amostra usa a categoria dos PDFs e a seed para distribuir os casos.
Para baixar, preparar e verificar o avaliador separadamente:

```bash
uv run --extra datasets acessilia-datasets download olmocr-bench
uv run acessilia-datasets verify olmocr-bench
uv run acessilia-benchmark setup olmocr-bench
uv run acessilia-benchmark smoke olmocr-bench --run check-olmocr
```

Com `run --profile runtime`, o pipeline dispensa o setup do avaliador e do
Chromium. Se o ambiente ainda não tiver lock, prepare uma nova rodada após
o setup para calcular métricas de qualidade.

O `setup` instala as dependências fixadas do avaliador e o Chromium do Playwright
em `vendor/`. A máquina também precisa das bibliotecas de sistema do Chromium.
`basic` e `full` executam o mesmo protocolo oficial da Ai2, com KaTeX para fórmulas.
O catálogo fixa o SHA-256 do inventário olmOCR por revisão, calculado sobre as
linhas ordenadas de caminho, tamanho e SHA-256 de cada arquivo. A verificação
também se aplica a planos antigos ao carregar a rodada.
O avaliador é extraído dos blobs da revisão fixada sem filtros locais do Git.
Antes de executar o Ai2, o Benchmark copia os PDFs selecionados para uma pasta
temporária e confere o SHA-256 de cada cópia com o plano da rodada. Assim,
alterações posteriores no snapshot não afetam os PDFs lidos pelo avaliador.
O Benchmark também confere os hashes das cópias de Markdown
com o manifesto de previsões. A filtragem das anotações usa os mesmos bytes
JSONL conferidos contra o plano da rodada.
Cada avaliação usa um cache KaTeX temporário exclusivo, descartado ao terminar.
`smoke` usa Markdown sintético para verificar a infraestrutura.

O `evaluate` registra o score oficial da Ai2, que é a média das taxas de aprovação
dos grupos, incluindo os testes básicos que o avaliador acrescenta aos PDFs que
precisam deles. A rodada exporta relatórios Markdown e HTML, o resumo JSON, a
saída do avaliador e, quando há falhas, os testes que falharam em JSONL. Para
alimentar `import-predictions` com Markdown de outra ferramenta, siga os caminhos
`prediction` de `plan.json`. `compare` usa a mesma amostra e compara o score e as
taxas por grupo e por PDF. Cada PDF inclui todos os seus testes, inclusive a
baseline. Uma queda acima da tolerância em qualquer PDF aciona
`--fail-on-regression`, mesmo quando outro PDF melhora. Relatórios antigos sem
métricas por PDF exigem nova avaliação. [Avaliador oficial da Ai2](https://github.com/allenai/olmocr/tree/v0.4.0/olmocr/bench).

[Dados oficiais](https://huggingface.co/datasets/allenai/olmOCR-bench) ·
[Avaliador oficial](https://github.com/allenai/olmocr/tree/v0.4.0/olmocr/bench).

### Reavaliar rodadas antigas do olmOCR-Bench

Se a inferência usou o cache compartilhado do Core ou não há evidência de
isolamento da pipeline, prepare outra rodada e repita `predict` e `evaluate`.
A migração por importação abaixo só vale para previsões de origem confiável.

Se `compare` indicar que faltam métricas por PDF, preserve a rodada original
inteira, inclusive planos, previsões, relatórios e evidências de inferência.
`evaluate` recusa sobrescrever um perfil já avaliado. Para cada rodada, escolha
um nome novo e use a mesma revisão do dataset, amostra, seed e perfil.

No exemplo, substitua `base-antiga` e `base-reavaliada` pelos nomes das rodadas.
Copie `limit` e `seed` do `plan.json` original (zero inclui todos os PDFs).
Use `basic` se esse era o perfil original.

```bash
uv run acessilia-benchmark prepare olmocr-bench --run base-reavaliada --limit 8 --seed 42
```

Confira `dataset_revision`, os IDs e a ordem de `cases` nos dois planos.
Mesmo com a mesma seed, versões antigas podem ter escolhido PDFs diferentes.
Se a amostra divergir, pare aqui. Para uma amostra nova, gere previsões novas.

```bash
uv run acessilia-benchmark import-predictions --run base-reavaliada \
    --source runs/base-antiga/predictions --label "Reavaliação de base-antiga"
```

`predict` e `import-predictions` usam o mesmo bloqueio por rodada até concluir
o manifesto. Se houver uma gravação em andamento, a segunda operação falha
sem substituir os arquivos. Para comparar previsões, use rodadas distintas.

O importador procura evidências de rodada junto à pasta informada e ao destino
de links simbólicos, mesmo após renomeação. Se encontrar uma rodada, exige o manifesto
original selado e o `plan.json` vinculado a ele. Os planos devem concordar
quanto ao dataset, à revisão, à seleção, ao mapeamento dos casos e aos hashes
das entradas e referências. O ambiente do avaliador pode mudar na reavaliação.
O importador confere os caminhos e hashes dos arquivos Markdown antes da cópia
e compara os arquivos publicados com a origem antes de selar o manifesto.
Se houver divergência ou metadados inesperados, preserve a pasta para diagnóstico
e repita a importação em uma nova rodada.
Para previsões do Acessilia, o Benchmark confere os hashes do Markdown e dos
metadados de cada caso com `inference.json` ao criar o manifesto, validar
a rodada e importar as previsões. Nessas etapas, cada linha de `timings.jsonl`
deve corresponder ao respectivo caso em `inference.json`, na mesma ordem.
Os relatórios de qualidade calculam os tempos a partir dos casos da inferência
selada. Preserve os dois arquivos junto com `system.json`.
A cada migração, o novo manifesto preserva a origem, os hashes dos manifestos
anteriores e, para o Core, o commit, a engine e a política de cache. A primeira
migração registra a assinatura do dataset calculada a partir do plano original
selado. Cada nova migração e comparação de qualidade confere essa assinatura.
Se uma rodada intermediária não tiver a assinatura, reimporte diretamente da
inferência original ou da primeira importação de Markdown externo. Importações
antigas sem proveniência verificável não podem ser reimportadas nem comparadas
por qualidade. Volte à origem confiável ou repita a inferência. Previsões de
autoverificação não podem ser migradas. Execute `smoke` novamente.
Preserve também os arquivos de evidência. Markdown externo avulso continua
aceito, mas não comprova a política de cache da inferência.

```bash
uv run acessilia-benchmark evaluate --run base-reavaliada --profile full
```

A nova rodada
registra previsões importadas. Consulte a original para tempos, diagnósticos
e autoria da inferência. Para autoverificações, execute `smoke olmocr-bench`
com outro `--run` em vez de importar as previsões sintéticas.

Repita para a candidata com a mesma versão do Benchmark e do avaliador.
Compare apenas as novas rodadas com o mesmo perfil.

```bash
uv run acessilia-benchmark compare base-reavaliada candidata-reavaliada --profile full
```

## Importar previsões

Depois de `prepare`, use `import-predictions` em vez de `predict`:

```bash
uv run acessilia-benchmark import-predictions --run baseline \
  --source /caminho/markdown --label meu-sistema
uv run acessilia-benchmark evaluate --run baseline
```

Os nomes dos arquivos precisam corresponder aos casos em `plan.json`: Dr usa
`<assunto>/<uuid>_page_<início>-<fim>.md`; Omni usa o nome-base da imagem com
extensão `.md`. Todos os casos são obrigatórios e arquivos extras são recusados;
um arquivo vazio representa uma previsão vazia. A importação registra origem e
hashes, sem atribuir tempos ou identidade ao Acessilia. Copiar arquivos
diretamente para `predictions/` não os registra para avaliação.

## Perfis e métricas

| Perfil | Métricas | Requisitos |
| --- | --- | --- |
| `basic` oficial | Texto, fórmulas, tabelas e ordem; TEDS de tabelas | Python dos avaliadores |
| `full` | `basic`, CDM de fórmulas e Overall local quando disponível | Ferramentas de renderização |
| `runtime` | Cobertura, duração, p50/p95, sucesso, falhas por categoria e vazão | Evidências de inferência; sem referências |

`evaluate --profile auto` usa o perfil correspondente ao dataset. Também é
possível avaliar as mesmas previsões com `basic` e `full`; cada perfil tem seu
próprio diretório e resultados existentes não são sobrescritos. `runtime` usa
medições seladas da inferência, não calcula qualidade ou Overall e não produz
métricas de tempo para previsões importadas sem evidências.
`failures_by_kind` classifica todas as tentativas por assinaturas conhecidas nos
logs e separa timeout do benchmark, timeout do provider, provider indisponível e
falha não classificada. O relatório não inclui texto bruto dos logs. Evidências
anteriores à classificação são contadas conservadoramente como falhas não
classificadas, exceto o timeout final de processo que já era identificado.

O catálogo de tarefas, unidades, escalas, denominadores e lacunas está em
[Cobertura das métricas](../docs/metrics-coverage.md). `component_coverage` em
`summary.json` distingue casos aplicáveis, pontuados, sem score e com previsão
vazia. `case_metrics` preserva as observações na unidade do plano. Agrupamento
por documento só é produzido para um `document_id` explícito; grupo de seleção
é uma dimensão separada.

O importador recebe um `.md` UTF-8 por caso. Se houver bytes inválidos, informa
o caminho e interrompe a importação antes de publicar as previsões. Corrija o
arquivo e repita a importação na mesma rodada. Use o caminho relativo registrado em
`plan.json` no campo `cases[].prediction`. Uma etapa externa de OCR, tabelas ou
fórmulas pode gerar esses arquivos e ser comparada pelo componente correspondente
em `summary.json`. Compare apenas métricas com referência para a etapa testada.
Os avaliadores públicos continuam executando o parsing end-to-end da previsão.
Use o conjunto de métricas por componente para interpretar saídas parciais.

### Perfil `full`

```bash
uv run acessilia-benchmark evaluate --run baseline --profile full
```

Requer TeX Live com CJK, Ghostscript, ImageMagick 7 (`magick`) e Node.js para o
tokenizador DrDocBench; tabelas LaTeX podem requerer `latexmlc`. Em Linux x86_64
com `dpkg-deb`, instale os artefatos fixados e depois prepare os avaliadores:

```bash
uv run acessilia-benchmark setup
uv run acessilia-benchmark setup-render-tools
```

Para instalar apenas o necessário para o OmniDocBench, use os comandos abaixo
em vez da instalação completa. O checkout do DrDocBench é dispensado.

```bash
uv run acessilia-benchmark setup omnidocbench
uv run acessilia-benchmark setup-render-tools omnidocbench
```

Para o DrDocBench, use `drdocbench-dev` nos dois comandos. Sem argumento,
`setup-render-tools` mantém a instalação completa, incluindo `match-at`.

O instalador guarda ferramentas e fontes em `data/tools/` e não altera os
pacotes do sistema. Em outras distribuições, instale os requisitos conforme os
avaliadores e deixe `magick` no `PATH`. Não instale ferramentas enquanto uma
avaliação estiver rodando. Falhas de renderização invalidam a avaliação; não
devem ser interpretadas como perda de qualidade do sistema.

### Overall local

O Overall usa escala 0–100. Componentes, protocolo e motivos de indisponibilidade
ficam em `summary.json`, em `overall_details`.

- **OmniDocBench:** `100 × ((1 − Text ED) + TEDS + CDM) / 3`. Text ED usa
  `text_block.all.Edit_dist.ALL_page_avg`; TEDS e CDM usam `page.*.ALL`, conforme
  o [avaliador fixado](https://github.com/opendatalab/OmniDocBench/blob/f133a71e9e91c3621c7ce8994200a7b394a06eb3/src/runtime/eval_report.py).
  Os três componentes precisam ser finitos; médias por página não são trocadas
  por médias de blocos ou documento.
- **Dr.DocBench dev:** média dos componentes disponíveis por janela, seguida da
  média das janelas pontuáveis. Texto e ordem usam `(1 − ED) × 100`; TEDS e CDM
  usam a média dos blocos da janela multiplicada por 100. Edit distance vem dos
  JSONs oficiais `*_per_page_edit.json`.

A composição Dr segue a [dataset card](https://huggingface.co/datasets/2077AIDataFoundation/DrDocBench#supported-tasks)
aplicada à entrada multipágina do avaliador. O desafio oficial usa páginas
individuais; o Overall local por janela não equivale ao score do desafio. Ordem
de leitura entra no Overall Dr, mas não no Omni. Métricas ausentes não viram
zero; componentes fora de [0,1] ou valores booleanos são recusados. Um Overall
disponível não comprova posição em ranking.

## Relatórios e limites

Os relatórios ficam em `runs/<rodada>/<perfil>/`; runtime fica em
`runs/<rodada>/runtime-report/`. `summary.json` contém dados estruturados e
`report.html` mostra agregados, cobertura e melhores e piores casos por métrica.
`report.md` inclui amostras de erros com referência e previsão. Os artefatos incluem plano,
requisições, previsões, manifesto de hashes, configuração, logs e resultados do
avaliador conforme as etapas executadas. Selos `.sha256` detectam alterações,
mas não comprovam autoria. Cada resumo de qualidade vincula o hash do plano, o
manifesto de previsões, a revisão e os hashes das referências, a unidade, o
avaliador, o perfil, o código do Benchmark e o lock do ambiente. `compare` recusa relatórios sem esse
vínculo ou copiados de outro plano, mesmo quando os arquivos Markdown são
idênticos. Em caso de falha do avaliador, `execution.json` registra `failed` e
não há `summary.json` de qualidade para comparar. Planos antigos com schema 1
exigem nova preparação. Para recuperar previsões de relatórios anteriores ao
vínculo, importe os Markdown preservados em novas rodadas com a mesma amostra.

Para comparação visual offline, use `compare --html-output caminho.html`; o HTML
é autocontido e inclui deltas agregados, por grupo, por caso e por documento com
ID explícito, além dos denominadores e da proveniência. A tabela semântica
repete os valores do gráfico e os estados usam texto, sem depender apenas de
cor. `runtime` permanece separado da qualidade. Se a pipeline não comprovar
isolamento do cache do Core, a comparação mantém os tempos para diagnóstico,
marca `processing_review` e identifica a rodada afetada em `cache_warnings`
e no HTML. Repita a inferência antes de tirar conclusões sobre desempenho.

Nos perfis `runtime`, `basic` e `full`, o resumo `runtime.remote_cache` da engine
`structure` registra a política solicitada e conta tentativas com reutilização
confirmada (`hits`), sem reutilização (`misses`) ou sem evidência (`unknown`).
Só a tentativa final bem-sucedida de cada caso possui metadados de cache.
As tentativas anteriores entram em `unknown`, inclusive quando a comparação
recalcula a contagem de relatórios antigos com base nos tempos selados.

O Benchmark registra a tentativa em andamento depois que o sistema confirma
a criação do subprocesso. Se houver uma interrupção antes do lançamento ou
se o executável não for encontrado, a retomada mantém as contagens anteriores.
Durante a execução, Ctrl+C preserva o tempo decorrido. Após o retorno do
subprocesso, uma interrupção ao conferir os arquivos preserva a duração
informada pelo subprocesso. Após um encerramento abrupto, a retomada conta
como falha a tentativa registrada em andamento e mantém apenas o tempo já
salvo. Se o Benchmark receber `SIGKILL` entre a criação do subprocesso e o
início da gravação, a retomada não terá evidência desse lançamento.
Em `structure`, tentativas registradas sem evidência de cache entram em `unknown`.

Por exemplo, se um caso expirar após 10 segundos e a retomada terminar em
2 segundos com `cache_hit=false`, o total será de 12 segundos, com um `miss`
e uma tentativa desconhecida. Quando há tempos de inferência, políticas
divergentes, respostas reutilizadas ou evidências incompletas geram avisos no JSON
e no HTML e acionam `--fail-on-processing-review`. Os deltas permanecem
disponíveis para diagnóstico. Esses avisos não alteram o score nem o resultado
de `--fail-on-regression`.

Se um relatório antigo de `structure` incluir tempos sem dados de cache,
a comparação sinaliza política desconhecida. Para conferir os metadados
selados, regenere o relatório com `evaluate --profile runtime` em cada rodada.
Preserve as avaliações de qualidade existentes.

O CI cobre `prepare`, `import-predictions`, `evaluate` e `compare` com dados,
referências e previsões versionados e um avaliador determinístico de teste. Essa
prova offline não baixa datasets, chama serviços, executa inferência real ou
comprova qualidade do Acessilia.

Revise cobertura, casos sem pares pontuados e blocos de maior erro. Atribua
severidade conferindo imagem, referência e previsão. Os tempos incluem inicializar
processos, converter janelas, cache e serviços. p50/p95 são por caso e a vazão
conta páginas repetidas entre janelas. Não há medição de GPU-hora, pico de
memória, latência interna do modelo ou concorrência.

O split test DrDocBench não tem referências locais e gera apenas relatório
runtime. `predict` já o produz, inclusive com falhas; para regenerar, execute
`evaluate --profile runtime`. A submissão oficial requer cobertura completa e
avaliação externa. Testes unitários, autoverificação e CI não comprovam
provedores, produção ou qualidade real do Acessilia. Veja
[contribuição](../CONTRIBUTING.md) e os avaliadores oficiais de
[Dr.DocBench](https://github.com/2077AI/DrDocBench) e
[OmniDocBench](https://github.com/opendatalab/OmniDocBench).
