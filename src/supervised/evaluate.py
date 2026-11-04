"""
Funcoes de avaliacao: metricas de classificacao e matriz de confusao.
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate


def metricas_completas(y_true, y_pred):
    """Retorna dicionario com as 4 metricas exigidas pelo edital."""
    return {
        "acuracia":        accuracy_score(y_true, y_pred),
        "precisao_macro":  precision_score(y_true, y_pred, average="macro", zero_division=0),
        "revocacao_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro":        f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def avaliar_cv(pipe, X, y, n_splits=5, random_state=42):
    """
    Validacao cruzada estratificada 5-fold.
    Retorna medias e desvios das 4 metricas.
    """
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    scoring = {
        "acuracia":        "accuracy",
        "precisao_macro":  "precision_macro",
        "revocacao_macro": "recall_macro",
        "f1_macro":        "f1_macro",
    }

    resultados = cross_validate(pipe, X, y, cv=cv, scoring=scoring)

    resumo = {}
    for metrica in scoring:
        vals = resultados[f"test_{metrica}"]
        resumo[metrica] = {"media": vals.mean(), "desvio": vals.std()}

    return resumo


def imprimir_metricas(nome, metricas_cv, metricas_teste=None):
    print(f"\n--- {nome} ---")
    print(f"{'Metrica':<20} {'CV media':>10} {'CV desvio':>10}", end="")
    if metricas_teste:
        print(f" {'Teste':>10}", end="")
    print()

    for m, vals in metricas_cv.items():
        linha = f"{m:<20} {vals['media']:>10.4f} {vals['desvio']:>10.4f}"
        if metricas_teste:
            linha += f" {metricas_teste.get(m, float('nan')):>10.4f}"
        print(linha)


def matriz_confusao(y_true, y_pred, labels=None):
    """Retorna a matriz de confusao e os rotulos."""
    if labels is None:
        labels = [0, 1]
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    return cm, labels
