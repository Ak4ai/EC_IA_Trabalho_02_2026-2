"""
Treinamento e avaliacao dos modelos supervisionados.
Arvore de Decisao, KNN, SVM, Random Forest e AdaBoost.

Uso:
    python -m src.supervised.train_models --modelo arvore --cenario 3
    python -m src.supervised.train_models --modelo knn   --cenario 3
"""

import argparse

import numpy as np
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

from src.supervised.evaluate import avaliar_cv, imprimir_metricas, metricas_completas
from src.supervised.preprocess import carregar_dados, construir_pipeline


def rodar_arvore(cenario: int = 3, verbose: bool = True):
    """
    Treina e avalia DecisionTreeClassifier variando max_depth e criterio.
    Retorna o melhor modelo e seus resultados.
    """
    X_train, X_test, y_train, y_test = carregar_dados(cenario=cenario)

    # configuracoes a testar
    configs = [
        {"max_depth": 3,    "criterion": "gini"},
        {"max_depth": 5,    "criterion": "gini"},
        {"max_depth": 10,   "criterion": "gini"},
        {"max_depth": None, "criterion": "gini"},
        {"max_depth": 5,    "criterion": "entropy"},
        {"max_depth": 10,   "criterion": "entropy"},
    ]

    melhor_f1 = -1
    melhor_config = None
    melhor_pipe = None
    resultados = []

    for cfg in configs:
        modelo = DecisionTreeClassifier(
            class_weight="balanced",
            random_state=42,
            **cfg,
        )
        pipe = construir_pipeline(modelo)
        cv_res = avaliar_cv(pipe, X_train, y_train)

        f1_media = cv_res["f1_macro"]["media"]
        resultados.append((cfg, cv_res, f1_media))

        if f1_media > melhor_f1:
            melhor_f1 = f1_media
            melhor_config = cfg
            melhor_pipe = pipe

    if verbose:
        print(f"\n=== Arvore de Decisao - Cenario {cenario} ===")
        print(f"{'depth':<8} {'criterion':<12} {'F1 CV media':>12} {'F1 CV std':>10}")
        for cfg, cv_res, f1m in resultados:
            depth_str = str(cfg["max_depth"]) if cfg["max_depth"] else "None"
            print(
                f"{depth_str:<8} {cfg['criterion']:<12}"
                f" {f1m:>12.4f} {cv_res['f1_macro']['desvio']:>10.4f}"
            )
        print(f"\nMelhor config: {melhor_config}")

    # treina o melhor no treino completo e avalia no teste
    melhor_pipe.fit(X_train, y_train)
    y_pred = melhor_pipe.predict(X_test)
    met_teste = metricas_completas(y_test, y_pred)

    # pega metricas cv do melhor
    melhor_cv = next(cv for cfg, cv, _ in resultados if cfg == melhor_config)

    if verbose:
        imprimir_metricas(
            f"Arvore (melhor: depth={melhor_config['max_depth']}, "
            f"criterion={melhor_config['criterion']}) - Cenario {cenario}",
            melhor_cv,
            met_teste,
        )
        # mostra a arvore podada para visualizacao
        clf = melhor_pipe.named_steps["clf"]
        feature_names = carregar_dados(cenario=cenario)[0].columns.tolist()
        arvore_txt = export_text(clf, feature_names=feature_names, max_depth=3)
        print(f"\nArvore podada (ate profundidade 3):\n{arvore_txt}")

    return melhor_pipe, melhor_config, melhor_cv, met_teste


def rodar_knn(cenario: int = 3, verbose: bool = True):
    """
    KNN variando k e comparando com e sem escalonamento.
    Mostra o colapso de acuracia quando o StandardScaler e removido.
    """
    X_train, X_test, y_train, y_test = carregar_dados(cenario=cenario)

    ks = [3, 7, 15, 25]
    melhor_f1 = -1
    melhor_pipe = None
    melhor_k = None
    resultados = []

    if verbose:
        print(f"\n=== KNN - Cenario {cenario} ===")
        print(f"{'k':<6} {'com scaler':>14} {'sem scaler':>14}  (F1 CV media)")

    for k in ks:
        modelo = KNeighborsClassifier(n_neighbors=k, metric="minkowski", p=2)

        # com escalonamento
        pipe_com = construir_pipeline(modelo)
        cv_com = avaliar_cv(pipe_com, X_train, y_train)
        f1_com = cv_com["f1_macro"]["media"]

        # sem escalonamento para comparacao
        pipe_sem = Pipeline([("clf", KNeighborsClassifier(n_neighbors=k, metric="minkowski", p=2))])
        cv_sem = avaliar_cv(pipe_sem, X_train, y_train)
        f1_sem = cv_sem["f1_macro"]["media"]

        resultados.append((k, cv_com, f1_com, f1_sem))

        if verbose:
            print(f"k={k:<4}  {f1_com:>14.4f} {f1_sem:>14.4f}")

        if f1_com > melhor_f1:
            melhor_f1 = f1_com
            melhor_k = k
            melhor_pipe = pipe_com

    melhor_cv = next(cv for k, cv, _, _ in resultados if k == melhor_k)

    # avalia no teste
    melhor_pipe.fit(X_train, y_train)
    y_pred = melhor_pipe.predict(X_test)
    met_teste = metricas_completas(y_test, y_pred)

    if verbose:
        print(f"\nMelhor k: {melhor_k}")
        imprimir_metricas(f"KNN (k={melhor_k}) - Cenario {cenario}", melhor_cv, met_teste)

    return melhor_pipe, melhor_k, melhor_cv, met_teste


def rodar_svm(cenario: int = 3, verbose: bool = True):
    """
    Treina e avalia SVM (SVC) comparando kernels Linear e RBF com variacao de C.
    Tambem compara o impacto do escalonamento (StandardScaler) no kernel RBF.
    """
    X_train, X_test, y_train, y_test = carregar_dados(cenario=cenario)

    configs = [
        {"kernel": "linear", "C": 0.1},
        {"kernel": "linear", "C": 1.0},
        {"kernel": "linear", "C": 10.0},
        {"kernel": "rbf",    "C": 0.1, "gamma": "scale"},
        {"kernel": "rbf",    "C": 1.0, "gamma": "scale"},
        {"kernel": "rbf",    "C": 10.0, "gamma": "scale"},
    ]

    melhor_f1 = -1
    melhor_config = None
    melhor_pipe = None
    resultados = []

    if verbose:
        print(f"\n=== SVM (SVC) - Cenario {cenario} ===")
        print(f"{'kernel':<10} {'C':<6} {'gamma':<8} {'F1 CV media':>12} {'F1 CV std':>10}")

    for cfg in configs:
        modelo = SVC(class_weight="balanced", random_state=42, **cfg)
        pipe = construir_pipeline(modelo)
        cv_res = avaliar_cv(pipe, X_train, y_train)

        f1_media = cv_res["f1_macro"]["media"]
        resultados.append((cfg, cv_res, f1_media))

        if verbose:
            gamma_str = str(cfg.get("gamma", "-"))
            print(f"{cfg['kernel']:<10} {cfg['C']:<6.1f} {gamma_str:<8} {f1_media:>12.4f} {cv_res['f1_macro']['desvio']:>10.4f}")

        if f1_media > melhor_f1:
            melhor_f1 = f1_media
            melhor_config = cfg
            melhor_pipe = pipe

    # Teste comparativo sem escalonamento no melhor kernel/C
    if verbose:
        cfg_sem = {"kernel": melhor_config["kernel"], "C": melhor_config["C"]}
        if "gamma" in melhor_config:
            cfg_sem["gamma"] = melhor_config["gamma"]
        pipe_sem = Pipeline([("clf", SVC(class_weight="balanced", random_state=42, **cfg_sem))])
        cv_sem = avaliar_cv(pipe_sem, X_train, y_train)
        print(f"\n[Comparativo] {melhor_config['kernel']} C={melhor_config['C']} SEM escalonamento: F1 CV = {cv_sem['f1_macro']['media']:.4f}")

    melhor_cv = next(cv for cfg, cv, _ in resultados if cfg == melhor_config)

    # Avaliacao no conjunto de teste final
    melhor_pipe.fit(X_train, y_train)
    y_pred = melhor_pipe.predict(X_test)
    met_teste = metricas_completas(y_test, y_pred)

    if verbose:
        print(f"\nMelhor config SVM: {melhor_config}")
        imprimir_metricas(f"SVM ({melhor_config['kernel']}, C={melhor_config['C']}) - Cenario {cenario}", melhor_cv, met_teste)

    return melhor_pipe, melhor_config, melhor_cv, met_teste


def rodar_rf(cenario: int = 3, verbose: bool = True):
    """
    Treina e avalia RandomForestClassifier variando n_estimators e max_depth.
    """
    X_train, X_test, y_train, y_test = carregar_dados(cenario=cenario)

    configs = [
        {"n_estimators": 50,  "max_depth": 5},
        {"n_estimators": 100, "max_depth": 5},
        {"n_estimators": 100, "max_depth": 10},
        {"n_estimators": 200, "max_depth": 10},
        {"n_estimators": 100, "max_depth": None},
        {"n_estimators": 200, "max_depth": None},
    ]

    melhor_f1 = -1
    melhor_config = None
    melhor_pipe = None
    resultados = []

    if verbose:
        print(f"\n=== Random Forest - Cenario {cenario} ===")
        print(f"{'n_estimators':<14} {'max_depth':<12} {'F1 CV media':>12} {'F1 CV std':>10}")

    for cfg in configs:
        modelo = RandomForestClassifier(
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
            **cfg,
        )
        pipe = construir_pipeline(modelo)
        cv_res = avaliar_cv(pipe, X_train, y_train)

        f1_media = cv_res["f1_macro"]["media"]
        resultados.append((cfg, cv_res, f1_media))

        if verbose:
            depth_str = str(cfg["max_depth"]) if cfg["max_depth"] else "None"
            print(f"{cfg['n_estimators']:<14} {depth_str:<12} {f1_media:>12.4f} {cv_res['f1_macro']['desvio']:>10.4f}")

        if f1_media > melhor_f1:
            melhor_f1 = f1_media
            melhor_config = cfg
            melhor_pipe = pipe

    melhor_cv = next(cv for cfg, cv, _ in resultados if cfg == melhor_config)

    # Avaliacao no conjunto de teste
    melhor_pipe.fit(X_train, y_train)
    y_pred = melhor_pipe.predict(X_test)
    met_teste = metricas_completas(y_test, y_pred)

    if verbose:
        print(f"\nMelhor config RF: {melhor_config}")
        imprimir_metricas(
            f"Random Forest (n_est={melhor_config['n_estimators']}, depth={melhor_config['max_depth']}) - Cenario {cenario}",
            melhor_cv, met_teste
        )

    return melhor_pipe, melhor_config, melhor_cv, met_teste


def rodar_adaboost(cenario: int = 3, verbose: bool = True):
    """
    Treina e avalia AdaBoostClassifier variando n_estimators e learning_rate.
    """
    X_train, X_test, y_train, y_test = carregar_dados(cenario=cenario)

    configs = [
        {"n_estimators": 50,  "learning_rate": 0.1},
        {"n_estimators": 100, "learning_rate": 0.1},
        {"n_estimators": 50,  "learning_rate": 0.5},
        {"n_estimators": 100, "learning_rate": 0.5},
        {"n_estimators": 100, "learning_rate": 1.0},
        {"n_estimators": 200, "learning_rate": 1.0},
    ]

    melhor_f1 = -1
    melhor_config = None
    melhor_pipe = None
    resultados = []

    if verbose:
        print(f"\n=== AdaBoost - Cenario {cenario} ===")
        print(f"{'n_estimators':<14} {'learning_rate':<16} {'F1 CV media':>12} {'F1 CV std':>10}")

    for cfg in configs:
        stump = DecisionTreeClassifier(max_depth=1, random_state=42)
        modelo = AdaBoostClassifier(
            estimator=stump,
            random_state=42,
            **cfg,
        )
        pipe = construir_pipeline(modelo)
        cv_res = avaliar_cv(pipe, X_train, y_train)

        f1_media = cv_res["f1_macro"]["media"]
        resultados.append((cfg, cv_res, f1_media))

        if verbose:
            print(f"{cfg['n_estimators']:<14} {cfg['learning_rate']:<16.2f} {f1_media:>12.4f} {cv_res['f1_macro']['desvio']:>10.4f}")

        if f1_media > melhor_f1:
            melhor_f1 = f1_media
            melhor_config = cfg
            melhor_pipe = pipe

    melhor_cv = next(cv for cfg, cv, _ in resultados if cfg == melhor_config)

    # Avaliacao no conjunto de teste
    melhor_pipe.fit(X_train, y_train)
    y_pred = melhor_pipe.predict(X_test)
    met_teste = metricas_completas(y_test, y_pred)

    if verbose:
        print(f"\nMelhor config AdaBoost: {melhor_config}")
        imprimir_metricas(
            f"AdaBoost (n_est={melhor_config['n_estimators']}, lr={melhor_config['learning_rate']}) - Cenario {cenario}",
            melhor_cv, met_teste
        )

    return melhor_pipe, melhor_config, melhor_cv, met_teste


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", default="arvore", choices=["arvore", "knn", "svm", "rf", "adaboost"])
    parser.add_argument("--cenario", type=int, default=3, choices=[1, 2, 3])
    args = parser.parse_args()

    if args.modelo == "arvore":
        rodar_arvore(cenario=args.cenario)
    elif args.modelo == "knn":
        rodar_knn(cenario=args.cenario)
    elif args.modelo == "svm":
        rodar_svm(cenario=args.cenario)
    elif args.modelo == "rf":
        rodar_rf(cenario=args.cenario)
    elif args.modelo == "adaboost":
        rodar_adaboost(cenario=args.cenario)
