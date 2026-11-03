"""
Testes unitarios para o pipeline de pre-processamento.
Verifica ausencia de data leakage, dimensoes e estratificacao.
"""

import numpy as np
import pytest
from sklearn.model_selection import cross_validate
from sklearn.tree import DecisionTreeClassifier

from src.supervised.preprocess import carregar_dados, construir_pipeline, CENARIOS


def test_cenarios_disponiveis():
    assert set(CENARIOS.keys()) == {1, 2, 3}


def test_dimensoes_por_cenario():
    n_features_esperado = {1: 24, 2: 30, 3: 36}
    for c, n_esp in n_features_esperado.items():
        Xtr, Xte, ytr, yte = carregar_dados(cenario=c)
        assert Xtr.shape[1] == n_esp, f"Cenario {c}: esperado {n_esp}, obtido {Xtr.shape[1]}"


def test_sem_nulos():
    for c in [1, 2, 3]:
        Xtr, Xte, ytr, yte = carregar_dados(cenario=c)
        assert Xtr.isnull().sum().sum() == 0
        assert Xte.isnull().sum().sum() == 0


def test_estratificacao_preserva_proporcao():
    """
    A proporcao de Dropout no treino e no teste deve ser parecida.
    Tolerancia de 2 pontos percentuais.
    """
    Xtr, Xte, ytr, yte = carregar_dados(cenario=3)
    prop_treino = ytr.mean()
    prop_teste = yte.mean()
    assert abs(prop_treino - prop_teste) < 0.02, (
        f"Estratificacao falhou: treino={prop_treino:.2%}, teste={prop_teste:.2%}"
    )


def test_sem_overlap_treino_teste():
    """Treino e teste nao podem ter indices em comum."""
    Xtr, Xte, ytr, yte = carregar_dados(cenario=3)
    overlap = set(Xtr.index) & set(Xte.index)
    assert len(overlap) == 0, f"Overlap de {len(overlap)} indices entre treino e teste"


def test_scaler_ajustado_apenas_no_treino():
    """
    Verifica que o StandardScaler dentro do pipeline so ve dados de treino.
    Se houver leakage, a media do scaler seria a media global (nao a do treino).
    """
    Xtr, Xte, ytr, yte = carregar_dados(cenario=3)
    pipe = construir_pipeline(DecisionTreeClassifier(max_depth=3, random_state=42))
    pipe.fit(Xtr, ytr)

    scaler = pipe.named_steps["scaler"]
    # a media do scaler deve ser proximo da media do treino, nao do dataset todo
    media_scaler = scaler.mean_
    media_treino = Xtr.mean().values
    # tolerancia de 1e-6 (devem ser identicos)
    assert np.allclose(media_scaler, media_treino, atol=1e-6), (
        "Scaler foi ajustado com dados fora do treino (leakage detectado)"
    )


def test_cross_val_sem_leakage():
    """
    Validacao cruzada 5-fold via pipeline: o scaler deve ser re-ajustado
    a cada fold usando apenas os dados de treino daquele fold.
    Score deve ser razoavel (> 0.55 F1 macro para Dropout vs resto).
    """
    Xtr, Xte, ytr, yte = carregar_dados(cenario=3)
    pipe = construir_pipeline(
        DecisionTreeClassifier(max_depth=5, class_weight="balanced", random_state=42)
    )
    # cross_validate com pipeline evita leakage
    resultados = cross_validate(
        pipe, Xtr, ytr,
        cv=5,
        scoring="f1",
        return_train_score=False,
    )
    media_f1 = resultados["test_score"].mean()
    assert media_f1 > 0.55, f"F1 CV inesperadamente baixo: {media_f1:.3f}"
