"""
Pipeline de pre-processamento sem data leakage para os tres cenarios de predicao.

Uso:
    from src.supervised.preprocess import carregar_dados, construir_pipeline, CENARIOS

    X_train, X_test, y_train, y_test = carregar_dados(cenario=1)
    pipe = construir_pipeline()
"""

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# caminho absoluto em relacao a raiz do projeto
_RAIZ = Path(__file__).parent.parent.parent
_DATASET = _RAIZ / "data" / "raw" / "dataset.csv"
_COL_MAP = _RAIZ / "data" / "processed" / "column_map.json"

# carrega o mapeamento de colunas por cenario uma unica vez
with open(_COL_MAP, encoding="utf-8") as f:
    _MAPA = json.load(f)

CENARIOS = {
    1: _MAPA["cenario_1"],
    2: _MAPA["cenario_2"],
    3: _MAPA["cenario_3"],
}


def carregar_dados(cenario: int = 3, test_size: float = 0.2, random_state: int = 42):
    """
    Le o dataset, binariza o alvo (Dropout=1 vs resto=0) e faz o split
    estratificado antes de qualquer transformacao para evitar leakage.

    Retorna X_train, X_test, y_train, y_test (DataFrames/Series).
    """
    if cenario not in CENARIOS:
        raise ValueError(f"cenario deve ser 1, 2 ou 3 (recebeu {cenario})")

    df = pd.read_csv(_DATASET)

    colunas = CENARIOS[cenario]
    X = df[colunas].copy()
    y = (df["Target"] == "Dropout").astype(int)

    # split estratificado - feito antes de qualquer fit de transformador
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )

    return X_train, X_test, y_train, y_test


def construir_pipeline(modelo=None):
    """
    Monta um Pipeline com StandardScaler + modelo passado.
    Se modelo=None, retorna so o pipeline de pre-processamento.

    O scaler e ajustado APENAS nos dados de treino dentro do pipeline,
    evitando qualquer vazamento para o conjunto de teste ou para os
    folds de validacao cruzada.
    """
    passos = [("scaler", StandardScaler())]

    if modelo is not None:
        passos.append(("clf", modelo))

    return Pipeline(steps=passos)
