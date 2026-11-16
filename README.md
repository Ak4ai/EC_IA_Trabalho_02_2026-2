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
│       └── swarm.py
├── results/
│   ├── tables/
│   │   ├── parte1_consolidado.csv
│   │   └── tabela_latex_parte1.tex
│   └── figures/
│       ├── comparativo_cenarios_f1.png
│       └── matriz_confusao_rf.png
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