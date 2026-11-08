"""
Testes unitarios para consistencia dos 5 modelos supervisionados.
Verifica execucao, dimensoes de saida, matriz de confusao e metricas.
"""

import pytest
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.supervised.evaluate import matriz_confusao, metricas_completas
from src.supervised.preprocess import carregar_dados, construir_pipeline


@pytest.fixture(scope="module")
def dados_cenario3():
    return carregar_dados(cenario=3)


def test_cinco_modelos_treinamento_e_predicao(dados_cenario3):
    X_train, X_test, y_train, y_test = dados_cenario3

    modelos = [
        ("arvore",   DecisionTreeClassifier(max_depth=3, random_state=42)),
        ("knn",      KNeighborsClassifier(n_neighbors=5)),
        ("svm",      SVC(kernel="linear", C=0.1, random_state=42)),
        ("rf",       RandomForestClassifier(n_estimators=10, max_depth=5, random_state=42)),
        ("adaboost", AdaBoostClassifier(n_estimators=10, random_state=42)),
    ]

    for nome, clf in modelos:
        pipe = construir_pipeline(clf)
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        # verifica tamanho e classes validas
        assert len(y_pred) == len(y_test), f"{nome}: tamanho inconsistente"
        assert set(y_pred).issubset({0, 1}), f"{nome}: classes invalidas"

        # verifica metricas obrigatorias
        met = metricas_completas(y_test, y_pred)
        for chave in ["acuracia", "precisao_macro", "revocacao_macro", "f1_macro"]:
            assert chave in met, f"{nome}: falta metrica {chave}"
            assert 0.0 <= met[chave] <= 1.0, f"{nome}: {chave} fora de [0, 1]"

        # todas as tecnicas devem superar F1 macro minimo de 0.60 no cenario 3
        assert met["f1_macro"] > 0.60, f"{nome}: F1 macro excessivamente baixo ({met['f1_macro']:.3f})"


def test_consistencia_matriz_confusao(dados_cenario3):
    X_train, X_test, y_train, y_test = dados_cenario3
    pipe = construir_pipeline(DecisionTreeClassifier(max_depth=3, random_state=42))
    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)

    cm, labels = matriz_confusao(y_test, y_pred)
    assert cm.shape == (2, 2)
    assert cm.sum() == len(y_test)
    assert (cm >= 0).all()
