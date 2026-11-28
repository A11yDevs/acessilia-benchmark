# Fixture estático do fluxo offline

Os quatro casos cobrem previsões exata, parcial, incorreta e vazia. O avaliador
determinístico do teste lê apenas estas anotações e os arquivos Markdown
versionados. Não baixa datasets, chama serviços ou executa inferência.

Os arquivos PNG de um pixel são entradas de integridade do plano; o avaliador
de teste não tenta reconhecer seu conteúdo visual.
