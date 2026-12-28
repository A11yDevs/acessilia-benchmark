# Acessilia Benchmark

CLI para executar e avaliar a conversão de documentos pelo Acessilia em
Dr.DocBench, OmniDocBench e olmOCR-Bench. O fluxo baixa e verifica dados, executa inferência e
gera relatórios. Também há comparação de rodadas, retomada, submissão
Dr.DocBench, execução Slurm e autoverificação dos avaliadores.

## Início rápido

Requisitos: Linux, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/)
e Python 3.11–3.13. Deixe o Core e os serviços Toolbox/provedores configurados.
A execução supervisionada exige `/proc` no mesmo namespace de PID, sem `hidepid` restritivo,
e suporte do kernel a `pidfd_open` e `pidfd_send_signal`. O comando falha antes de iniciar
a inferência quando esses recursos estão indisponíveis.

Com os repositórios em pastas irmãs, execute da raiz deste repositório:

```bash
uv run --extra datasets acessilia-benchmark run drdocbench-dev --acessilia-repo ../acessilia
```

Esse comando roda todos os casos dev, usando janelas padrão de duas páginas.
Para uma amostra menor, acrescente `--limit 10`. O `run` baixa os dados ausentes,
prepara os avaliadores, faz a inferência e gera o relatório. O perfil `auto` usa
`full` para Dr.DocBench dev, OmniDocBench e olmOCR-Bench, e `runtime` para Dr.DocBench test. Teste não tem
referências locais para métricas de qualidade.

### Rodadas por dataset

O fluxo abaixo usa uma página por caso e percorre todos os casos de cada conjunto.
Para uma amostra rápida, acrescente `--limit 10` ao comando desejado.

```bash
export ACESSILIA_REPO=../acessilia
uv run --extra datasets acessilia-benchmark run drdocbench-dev --window-size 1
uv run --extra datasets acessilia-benchmark run omnidocbench
uv run --extra datasets acessilia-benchmark run olmocr-bench
uv run --extra datasets acessilia-benchmark run drdocbench-test --window-size 1
```

Opcionalmente, confira o ambiente antes de iniciar:

```bash
uv run acessilia-benchmark doctor --acessilia-repo ../acessilia
```

`doctor` verifica o ambiente do Core, os endpoints Toolbox configurados (inclui
failover) e a saúde dos providers selecionados; não executa inferência nem
confirma qualidade. `predict` repete essa pré-verificação antes de gravar a
rodada e registra a identidade da API e dos providers em `system.json`. A chave
da API é usada apenas na consulta autenticada e não aparece nos artefatos. A
qualidade de uma rodada também depende dos serviços, modelos e provedores do Core.

Cada rodada recebe um nome único. Dr.DocBench dev, OmniDocBench e olmOCR-Bench geram relatórios
de qualidade em `runs/<rodada>/<perfil>/report.html` e `report.md`. O relatório de
execução fica em `runs/<rodada>/runtime-report/report.md`. Para detalhes de
seleção, perfis e limites, consulte [avaliação](evaluation/README.md). Para usar
previsões de outra ferramenta, siga o fluxo de [importação e comparação](docs/workflows.md#comparar-previsões-importadas).

## Opções e fluxos avançados

| Opção | Uso |
| --- | --- |
| `--limit 10` | Executar uma amostra de dez casos; sem essa opção, roda todos |
| `--selection-file CAMINHO` | Usar a seleção fixa OmniDocBench-80 ou DrDocBench-48 |
| `--window-size 1` | Usar uma página por caso Dr.DocBench; o padrão é duas |
| `--engine structure --provider docling` | Medir um provider da Toolbox sem executar o pipeline completo |
| `--run NOME` | Definir o nome da rodada |
| `--python CAMINHO` | Escolher o interpretador do Core |
| `--data-dir CAMINHO` | Guardar os datasets em outro local |
| `--skip-setup` | Reutilizar ambientes e renderizadores preparados |
| `--offline --skip-setup` | Não baixar dados nem preparar ambientes; os serviços ainda podem usar rede |

Para comparar providers e detectar regressões, rode a mesma amostra e protocolo:

```bash
uv run --extra datasets acessilia-benchmark run drdocbench-dev \
  --run docling-dev --acessilia-repo ../acessilia --engine structure \
  --provider docling --window-size 1 --limit 30
uv run acessilia-benchmark compare baseline candidate --profile full \
  --fail-on-regression --fail-on-processing-review
```

`compare` confere amostra, cobertura e protocolo antes de calcular deltas.
`--fail-on-processing-review` também retorna código 1 quando algum resultado
tem avisos ou evidência insuficiente, para um gate não aceitar silenciosamente
uma rodada que exige revisão.
Consulte [fluxos](docs/workflows.md) para retomada, importação de previsões,
submissão, os splits OmniDocBench-80 e DrDocBench-48 e Slurm. Os comandos individuais `prepare`,
`predict` e `evaluate` permitem controlar cada etapa.

## Docker

Com Docker Engine e Compose:

```bash
docker compose run --build --rm benchmark drdocbench-dev
```

O Core fica em `../acessilia` por padrão. Defina `ACESSILIA_REPO` para outro
checkout. O checkout precisa conter `.git` e um `uv.lock` atual. Dados e
resultados ficam em `data/` e `runs/` no host; defina `BENCHMARK_DATA_DIR` ou
`BENCHMARK_RUNS_DIR` para movê-los. Os avaliadores e seu ambiente permanecem em
volumes Docker, mesmo após remover o container. A configuração
de modelos e credenciais vem do próprio Core; Toolbox e provedores devem estar
acessíveis dentro do container. A URL padrão da Toolbox é
`http://host.docker.internal:8002`; use `TOOLBOX_BASE_URL` para alterá-la.
Veja [arquitetura](docs/architecture.md) para os limites de reprodução.

Para verificar os avaliadores sem chamar o Acessilia:

```bash
uv run acessilia-benchmark smoke drdocbench-dev --run check-dr
```

`smoke` usa previsões de autoverificação, sem inferência do Acessilia.

## Datasets e condições de uso

| Dataset | Conteúdo | Resultado local |
| --- | --- | --- |
| `drdocbench-dev` | 986 páginas, 66 documentos | Qualidade e execução; resultado por janela não é o score oficial |
| `drdocbench-test` | 509 páginas, 34 documentos; referências retidas | Apenas execução; sem score local de qualidade |
| `omnidocbench` | 1.651 imagens de página e anotações | Qualidade e execução |
| `olmocr-bench` | 1.403 PDFs de uma página e 7.019 testes anotados | Score oficial da Ai2 e taxas de aprovação por grupo |

Revisões, fontes e inventários estão em [`datasets/registry.json`](datasets/registry.json).
Os dados são baixados para uso local e não estão incluídos no repositório.
Consulte [datasets](datasets/README.md) para download, integridade, estrutura e
condições de uso. Não redistribua corpora sem confirmar os direitos aplicáveis.

## Documentação

- [Datasets](datasets/README.md): baixar, verificar e entender os snapshots.
- [Avaliação](evaluation/README.md): perfis, métricas, relatórios e avisos.
- [Fluxos](docs/workflows.md): comparação, retomada, submissão e Slurm.
- [Arquitetura](docs/architecture.md): componentes e ambientes isolados.
- [Contribuição](CONTRIBUTING.md): ambiente, testes e convenções.
