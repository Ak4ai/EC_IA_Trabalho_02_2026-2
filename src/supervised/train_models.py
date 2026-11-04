"""
Treinamento e avaliacao dos modelos supervisionados.
Arvore de Decisao - analise de profundidade e criterio.

Uso:
    python -m src.supervised.train_models --modelo arvore --cenario 3
"""

import argparse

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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--modelo", default="arvore", choices=["arvore"])
    parser.add_argument("--cenario", type=int, default=3, choices=[1, 2, 3])
    args = parser.parse_args()

    if args.modelo == "arvore":
        rodar_arvore(cenario=args.cenario)
