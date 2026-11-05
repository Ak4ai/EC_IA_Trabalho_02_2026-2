"""
Funcoes de avaliacao: metricas de classificacao e matriz de confusao.
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_validate


def metricas_completas(y_true, y_pred, y_proba=None):
    """
    Retorna dicionario com acuracia, f1, precisao e revocacao.
    f1_macro e revocacao_macro ajudam por causa do desbalanceamento (32% dropout).
    """
    # avaliar so acuracia dava sensacao falsa de 85%+, mas recall da classe 1 caia pra 60%
    # f1_macro equilibra o peso das classes sem favorecer a maioria
    res = {
        "acuracia":        accuracy_score(y_true, y_pred),
        "precisao_macro":  precision_score(y_true, y_pred, average="macro", zero_division=0),
        "revocacao_macro": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_macro":        f1_score(y_true, y_pred, average="macro", zero_division=0),
    }
    if y_proba is not None:
        try:
            res["roc_auc"] = roc_auc_score(y_true, y_proba)
        except Exception:
            pass
    return res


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


def plotar_matriz_confusao(y_true, y_pred, titulo: str, nome_arquivo: str = None):
    """
    Gera grafico da matriz de confusao formatada para o relatorio.
    Salva em results/figures/ se nome_arquivo for fornecido.
    """
    cm, _ = matriz_confusao(y_true, y_pred)
    rotulos = ["Nao Abandona (0)", "Abandona (1)"]

    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=rotulos, yticklabels=rotulos, ax=ax)
    ax.set_title(titulo, fontsize=10)
    ax.set_ylabel("Valor Real")
    ax.set_xlabel("Predicao do Modelo")
    plt.tight_layout()

    if nome_arquivo:
        caminho_fig = Path(__file__).parent.parent.parent / "results" / "figures" / nome_arquivo
        caminho_fig.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(caminho_fig, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()
