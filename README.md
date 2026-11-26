# EC IA - Trabalho 02 - 2026/2

Repositorio para o Trabalho 02 da disciplina de Inteligencia Artificial do CEFET-MG (Campus Divinopolis). O trabalho contempla duas investigacoes: Aprendizado de Maquina Supervisionado (Parte 1) e Otimizacao com Meta-heuristicas de Computacao Natural (Parte 2).

- **Aluno:** Henrique de Freitas
- **Modalidade:** Individual
- **Professor:** Tiago Alves de Oliveira
- **Disciplina:** G05IART0.02 - Inteligencia Artificial
- **Entrega prevista:** 03/12/2026 (tag de submissao: `v1.0-submissao`)

As especificacoes completas estao disponiveis no arquivo [EC_IA_Trabalho_02_2026_FINAL.pdf](EC_IA_Trabalho_02_2026_FINAL.pdf).

## Organizacao do Projeto

```text
.
├── EC_IA_Trabalho_02_2026_FINAL.pdf
├── README.md
├── requirements.txt
├── IA_USAGE.md
├── data/
│   ├── README.md
│   ├── knapsack_instance.json
│   ├── raw/
│   └── processed/
├── notebooks/
│   └── eda.ipynb
├── src/
│   ├── __init__.py
│   ├── supervised/
│   │   ├── __init__.py
│   │   ├── download_data.py
│   │   ├── preprocess.py
│   │   ├── train_models.py
│   │   ├── evaluate.py
│   │   └── export_results.py
│   └── optimization/
│       ├── __init__.py
│       ├── problem.py
│       ├── baseline.py
│       ├── genetic.py
│       ├── swarm.py
│       ├── immune.py
│       ├── experiment.py
│       └── plot_results.py
├── results/
│   ├── tables/
│   │   ├── parte1_consolidado.csv
│   │   ├── tabela_latex_parte1.tex
│   │   ├── parte2_execucoes.csv
│   │   ├── parte2_resumo.csv
│   │   ├── parte2_historicos.json
│   │   └── tabela_latex_parte2.tex
│   └── figures/
│       ├── comparativo_cenarios_f1.png
│       ├── matriz_confusao_rf.png
│       ├── convergencia_metaheuristicas.png
│       ├── convergencia_metaheuristicas_6k.png
│       └── boxplot_metaheuristicas.png
├── tests/
│   ├── __init__.py
│   ├── test_preprocess.py
│   ├── test_supervised.py
│   └── test_optimization.py
└── reports/
    └── sbc-template.sty
```

## Ambiente e Dependencias

O projeto requer **Python 3.10 ou superior**. Recomenda-se o uso de ambiente virtual (`venv`):

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```

## Parte 1: Aprendizado Supervisionado

O estudo investiga a capacidade de predicao do abandono academico em tres momentos da trajetoria do estudante (Cenario 1: matricula; Cenario 2: pos 1o semestre; Cenario 3: pos 2o semestre) utilizando a base *Predict Students' Dropout and Academic Success* (UCI ID 697).

### Execucao dos Modelos e Testes

1. Download da base de dados:
```bash
python -m src.supervised.download_data
```

2. Execucao dos testes unitarios (validacao de pipeline e anti-leakage):
```bash
pytest tests/ -v
```

3. Treinamento individual dos modelos:
```bash
python -m src.supervised.train_models --modelo arvore --cenario 3
python -m src.supervised.train_models --modelo knn --cenario 3
python -m src.supervised.train_models --modelo svm --cenario 3
python -m src.supervised.train_models --modelo rf --cenario 3
python -m src.supervised.train_models --modelo adaboost --cenario 3
```

4. Execucao da bateria completa com exportacao de tabelas e graficos:
```bash
python -m src.supervised.export_results
```

## Parte 2: Otimizacao com Meta-heuristicas

Comparacao de meta-heuristicas aplicadas ao Problema da Mochila Multidimensional 0/1 com restricoes de peso e volume (Problema 2 da disciplina):
- Algoritmo Genetico (AG) com torneio, cruzamento em 2 pontos e elitismo;
- PSO Binario com mapeamento sigmoide e limite de velocidade;
- Sistema Imunologico Artificial (CLONALG) com hipermutacao e receptor editing;
- Heuristica gulosa de referencia (baseline deterministico).

Os metodos compartilham o mesmo operador de reparo para viabilidade e sao avaliados em 15 execucoes independentes de 10.000 avaliacoes da funcao objetivo.

### Execucao dos Experimentos e Testes

1. Execucao dos testes unitarios das meta-heuristicas:
```bash
pytest tests/test_optimization.py -v
```

2. Execucao da heuristica gulosa isolada:
```bash
python -m src.optimization.baseline
```

3. Execucao da bateria experimental completa:
```bash
python -m src.optimization.experiment
```
Os dados brutos das execucoes, o resumo estatistico e o codigo da tabela em LaTeX sao exportados para `results/tables/`.

4. Geracao dos graficos de convergencia e distribuicao:
```bash
python -m src.optimization.plot_results
```
Gera as curvas de convergencia (`convergencia_metaheuristicas.png`), o recorte com zoom em 6.000 avaliacoes (`convergencia_metaheuristicas_6k.png`) e o boxplot comparativo (`boxplot_metaheuristicas.png`) em `results/figures/`.
