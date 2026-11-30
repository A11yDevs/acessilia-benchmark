# Cobertura das métricas e lacunas

Este catálogo descreve o que o Benchmark calcula hoje, a unidade e o denominador
de cada resultado. Ele separa qualidade de parsing, custo de execução e futuras
medidas de acessibilidade. Um valor ausente permanece ausente; não vira zero.

## Métricas implementadas

| Tarefa | Dataset e unidade | Métrica | Escala e direção | Agregação / denominador | Perfil |
| --- | --- | --- | --- | --- | --- |
| Texto | OmniDocBench, página; Dr.DocBench dev, janela de 1 ou 2 páginas | Edit distance normalizada | Fração 0–1; menor é melhor | Saída oficial por página/janela; a cobertura por componente compara casos aplicáveis anotados com casos que receberam score | `basic`, `full` |
| Tabela | OmniDocBench, página; Dr.DocBench dev, janela | TEDS e Edit distance | TEDS de −1 a 1, maior é melhor; Edit distance de 0 a 1, menor é melhor | TEDS por bloco/tabela segundo o avaliador; relatório também expõe cobertura por caso | `basic`, `full` |
| Fórmula | OmniDocBench, página; Dr.DocBench dev, janela | Edit distance normalizada e CDM | Fração 0–1; distância menor e CDM maior são melhores | Edit distance conforme saída oficial; CDM compara fórmulas renderizadas. O denominador é o conjunto de fórmulas aplicáveis e efetivamente pontuadas | Edit distance em `basic` e `full`; CDM apenas em `full` |
| Ordem de leitura | OmniDocBench, página; Dr.DocBench dev, janela | Edit distance normalizada | Fração 0–1; menor é melhor | Saída oficial por página/janela; não faz parte do Overall Omni. Entra no Overall local Dr quando há score disponível | `basic`, `full` |
| Overall local OmniDocBench | OmniDocBench, página | `(1 − texto ED + tabela TEDS + fórmula CDM) / 3 × 100` | 0–100 nominal; maior é melhor | Média de três componentes oficiais; exige todos finitos. Ordem de leitura fica fora deste protocolo | `full` |
| Overall local Dr.DocBench dev | Dr.DocBench dev, janela configurada | Média dos componentes disponíveis por janela, seguida da média das janelas pontuáveis | 0–100 nominal; maior é melhor | Texto e ordem usam `(1 − ED) × 100`; TEDS e CDM são médias por bloco. Janela de duas páginas não equivale à unidade oficial de página individual | `full` |
| Execução | Dr.DocBench test e inferências registradas | duração, p50/p95, falhas, timeouts, sucesso e vazão | Unidades descritas no relatório; menor duração/falhas e maior sucesso/vazão costumam ser preferíveis | Tentativas e páginas/janelas de inferência; sem referências e sem score de qualidade | `runtime` |

Os valores agregados seguem as saídas dos avaliadores fixados no catálogo; o
Benchmark não recalcula o protocolo oficial de parsing. A cobertura adicional
por componente estima os casos aplicáveis pelas categorias das anotações que os
avaliadores fixados usam e conta casos pontuados,
previsões vazias e casos aplicáveis sem score. Essa cobertura é diagnóstica e
não altera os denominadores ou o Overall oficial. A associação a documentos só
é publicada quando o plano contém `document_id` explícito; nomes ou grupos
inferidos de arquivo não provam independência documental. As médias documentais
incluem somente casos com referência conhecida e componente aplicável; o campo
`metric_coverage` informa denominador, contagem pontuada e cobertura por métrica.

Os avaliadores calculam TEDS como 1 menos a distância de edição entre árvores
dividida pelo maior número de nós. Quando a distância excede esse denominador,
o TEDS pode ser negativo. O Benchmark preserva esse valor, inclusive nas
médias, no Overall e na comparação. Grupos da seleção usam a mesma
aplicabilidade e os mesmos scores por caso exibidos na cobertura geral.

`unexpected_scored_cases` identifica scores em componentes que uma referência
disponível marca como não aplicáveis. Scores com referência desconhecida são
listados separadamente em `scored_unknown_reference_cases`. `compare` recusa
comparações de qualidade se qualquer lado tiver scores inesperados ou scores
com referência desconhecida, pois eles podem afetar as métricas agregadas do
avaliador sem um denominador verificável.

TEDS e Edit distance de tabela podem variar juntos, mas TEDS considera a árvore
HTML e o conteúdo das células, enquanto Edit distance mede a distância nas
representações normalizadas. A distância de fórmula é sensível à representação
textual; CDM compara o resultado renderizado. Mantenha esses pares para
diagnóstico e use apenas os componentes previstos no protocolo de cada Overall.
Os destaques do comparador usam uma média simples dos ganhos disponíveis por
caso. Métricas correlacionadas podem influenciar essa lista mais de uma vez.
Para investigar uma falha específica, consulte a mesma métrica na tabela por caso.

## Limites de cobertura

O runner mede texto, tabelas, fórmulas e ordem de leitura dentro dos formatos e
protocolos dos avaliadores públicos. Ainda não mede diretamente:

- detecção geométrica de regiões (por exemplo, precisão/recall por classe e
  limiar de IoU);
- qualidade do texto alternativo de figuras;
- correção da árvore semântica, hierarquia de títulos, listas e papéis de tags;
- relação entre cabeçalhos e células de tabelas na estrutura acessível do PDF;
- presença e funcionamento de hiperlinks;
- contraste, legibilidade tipográfica, idioma e incorporação de fontes;
- fidelidade visual do PDF exportado, navegação por teclado ou leitura efetiva
  por tecnologia assistiva.

Edit distance para a ordem dos blocos não é uma avaliação completa de ordem de
leitura acessível. TEDS mede estrutura e texto de tabela no protocolo de parsing,
mas não valida a semântica de cabeçalhos em uma árvore de tags PDF. Um Markdown
correto também não demonstra que o PDF final seja acessível.

## Propostas para cobertura futura

| Lacuna | Dados e unidade necessários | Proposta de avaliação | Entrada no score |
| --- | --- | --- | --- |
| Geometria e classes de layout | caixas/ polígonos anotados, taxonomia comum e split por documento | precisão, recall e F1 por classe em limiares de IoU publicados; manter análise por tipo de documento | Relatar como família própria até estabelecer protocolo e compatibilidade entre datasets |
| Texto alternativo | figuras, contexto visual, alt text de referência e decisão de especialistas | avaliação em rubrica para pertinência, informação essencial, alucinação e redundância; separar ausência aplicável de ausência de score | Não misturar com OCR ou Overall de parsing |
| Tags e hierarquia semântica | PDF gerado, árvore de tags de referência, papéis, relações pai-filho e transcript de leitor de tela | checagens determinísticas de estrutura mais revisão humana/LLM calibrada, com classes `pass`, `fail`, `not_present`, `cannot_tell` | Criar score de acessibilidade separado, com versão e denominadores publicados |
| Tabelas acessíveis | estrutura visual e tags de tabela com cabeçalhos/escopos anotados | preservar TEDS como parsing e medir separadamente relações cabeçalho-célula, ordem e associação em árvore semântica | Nunca inferir semântica de tags apenas pelo HTML/Markdown |
| Links e propriedades visuais | destino/âncora dos links, pixels e metadados de cor/fontes | validar destino funcional, contraste, tamanho, embedding e codificação com critérios documentados; revisão humana para contexto | Relatar por critério e documento; não converter automaticamente em Overall atual |
| Generalização documental | IDs estáveis de documento para cada dataset e splits sem documentos compartilhados | comparação agregada por documento e validação em documentos retidos | Só declarar validação independente quando os IDs e splits forem verificados |

Cada família futura precisa fixar schema, origem e licença dos dados, critérios
de aplicabilidade, adjudicação, versão do avaliador, direção, escala,
agregação, denominadores e comportamento para `not_present`/`cannot_tell`.
O protótipo local de acessibilidade não é parte do catálogo ou do score até que
esses contratos e referências estejam versionados e revisados.

## Evidência bibliográfica

- [OmniDocBench, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/html/Ouyang_OmniDocBench_Benchmarking_Diverse_PDF_Document_Parsing_with_Comprehensive_Annotations_CVPR_2025_paper.html)
  descreve anotações diversas para parsing; o [repositório oficial](https://github.com/opendatalab/OmniDocBench)
  documenta avaliação de texto, tabelas, fórmulas e ordem de leitura.
- [PubTabNet / TEDS](https://arxiv.org/abs/1911.10683) introduz estrutura HTML de
  referência e Tree-Edit-Distance-based Similarity para reconhecimento de tabelas.
- [Dr.DocBench](https://huggingface.co/datasets/2077AIDataFoundation/DrDocBench#supported-tasks)
  descreve tarefas de parsing, composição do Overall por página e tipos de
  conteúdo difíceis presentes no dataset.
- [Benchmarking PDF Accessibility Evaluation](https://doi.org/10.1145/3663547.3746380)
  usa sete critérios com anotações validadas por especialistas e distingue
  `Passed`, `Failed`, `Not Present` e `Cannot Tell`; sustenta a necessidade de
  denominadores e estado de aplicabilidade explícitos.
- [iTagPDF, CHI 2026](https://doi.org/10.1145/3772318.3790289) trata a geração de
  metadados de acessibilidade e estrutura semântica de PDFs como uma tarefa
  distinta do parsing de Markdown.

Estas fontes orientam propostas, não validam o protótipo nem resultados do
Acessilia. Consulte [Avaliação e métricas](../evaluation/README.md) para os
comandos e as limitações da execução local.
