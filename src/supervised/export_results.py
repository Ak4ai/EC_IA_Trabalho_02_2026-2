"""
Script para execucao experimental completa e exportacao de resultados da Parte 1.
Avalia os 5 modelos nos 3 cenarios de predicao (matricula, 1o sem, 2o sem),
salva tabelas CSV, codigo LaTeX para o relatorio e figuras comparativas.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.supervised.evaluate import avaliar_cv, metricas_completas, plotar_matriz_confusao
from src.supervised.preprocess import carregar_dados, construir_pipeline

RAIZ = Path(__file__).parent.parent.parent
TABELAS_DIR = RAIZ / "results" / "tables"
FIGURAS_DIR = RAIZ / "results" / "figures"

TABELAS_DIR.mkdir(parents=True, exist_ok=True)
FIGURAS_DIR.mkdir(parents=True, exist_ok=True)


def obter_modelos():
    """Retorna os 5 modelos com os hiperparametros escolhidos nos testes."""
    return {
        "Árvore de Decisão": DecisionTreeClassifier(
            max_depth=5, criterion="gini", class_weight="balanced", random_state=42
        ),
        "KNN": KNeighborsClassifier(
            n_neighbors=7, metric="minkowski", p=2
        ),
        "SVM (Linear)": SVC(
            kernel="linear", C=0.1, class_weight="balanced", probability=True, random_state=42
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=None, class_weight="balanced", n_jobs=-1, random_state=42
        ),
        "AdaBoost": AdaBoostClassifier(
            estimator=DecisionTreeClassifier(max_depth=1, random_state=42),
            n_estimators=200, learning_rate=1.0, random_state=42
        ),
    }


def executar_experimento_completo():
    modelos = obter_modelos()
    linhas_consolidado = []
    matrizes_teste = {}

    print("=== INICIANDO EXPERIMENTO COMPLETO : PARTE 1 (3 CENARIOS x 5 MODELOS) ===")

    for cenario in [1, 2, 3]:
        print(f"\n>>> Executando Cenario {cenario}...")
        X_train, X_test, y_train, y_test = carregar_dados(cenario=cenario)

        for nome, clf in modelos.items():
            pipe = construir_pipeline(clf)
            cv_res = avaliar_cv(pipe, X_train, y_train)

            # Fit no treino e avaliacao no teste final
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            y_proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") else None
            met_teste = metricas_completas(y_test, y_pred, y_proba)

            if cenario == 3:
                matrizes_teste[nome] = (y_test, y_pred)

            linhas_consolidado.append({
                "Cenario": f"Cenario {cenario}",
                "Modelo": nome,
                "CV_Acuracia_media": cv_res["acuracia"]["media"],
                "CV_Acuracia_std":   cv_res["acuracia"]["desvio"],
                "CV_F1_Macro_media": cv_res["f1_macro"]["media"],
                "CV_F1_Macro_std":   cv_res["f1_macro"]["desvio"],
                "CV_Recall_Macro_media": cv_res["revocacao_macro"]["media"],
                "CV_Precision_Macro_media": cv_res["precisao_macro"]["media"],
                "Teste_Acuracia":    met_teste["acuracia"],
                "Teste_Precisao":    met_teste["precisao_macro"],
                "Teste_Revocacao":   met_teste["revocacao_macro"],
                "Teste_F1_Macro":    met_teste["f1_macro"],
                "Teste_ROC_AUC":     met_teste.get("roc_auc", np.nan),
            })
            print(f"  [OK] {nome:<20} | CV F1: {cv_res['f1_macro']['media']:.4f} | Teste F1: {met_teste['f1_macro']:.4f}")

    df_consolidado = pd.DataFrame(linhas_consolidado)
    df_consolidado.to_csv(TABELAS_DIR / "parte1_consolidado.csv", index=False)
    print(f"\n[OK] Resultados salvos em {TABELAS_DIR / 'parte1_consolidado.csv'}")

    # Gera tabelas por cenario
    for cenario in [1, 2, 3]:
        df_c = df_consolidado[df_consolidado["Cenario"] == f"Cenario {cenario}"].copy()
        df_c.to_csv(TABELAS_DIR / f"parte1_modelos_cenario{cenario}.csv", index=False)

    # Gera plot da evolucao dos cenarios
    gerar_grafico_cenarios(df_consolidado)

    # Gera matrizes de confusao dos modelos no cenario 3
    plotar_matriz_confusao(matrizes_teste["Random Forest"][0], matrizes_teste["Random Forest"][1],
                           "Matriz de Confusao : Random Forest (Cenario 3)", "matriz_confusao_rf.png")
    plotar_matriz_confusao(matrizes_teste["AdaBoost"][0], matrizes_teste["AdaBoost"][1],
                           "Matriz de Confusao : AdaBoost (Cenario 3)", "matriz_confusao_adaboost.png")
    plotar_matriz_confusao(matrizes_teste["SVM (Linear)"][0], matrizes_teste["SVM (Linear)"][1],
                           "Matriz de Confusao : SVM Linear (Cenario 3)", "matriz_confusao_svm.png")
    print(f"[OK] Matrizes de confusao salvas em {FIGURAS_DIR}")

    # Exporta tabela LaTeX formatada (Cenario 3)
    gerar_tabela_latex(df_consolidado)


def gerar_grafico_cenarios(df):
    plt.figure(figsize=(9, 5))
    sns.set_theme(style="whitegrid")
    ordem_cenarios = ["Cenario 1", "Cenario 2", "Cenario 3"]
    nomes_amigaveis = {
        "Cenario 1": "1. Matricula",
        "Cenario 2": "2. + 1o Semestre",
        "Cenario 3": "3. + 2o Semestre",
    }
    df_plot = df.copy()
    df_plot["Momento"] = df_plot["Cenario"].map(nomes_amigaveis)

    ax = sns.lineplot(
        data=df_plot,
        x="Momento",
        y="Teste_F1_Macro",
        hue="Modelo",
        marker="o",
        linewidth=2.2,
        markersize=8,
    )
    plt.title("Evolucao do Desempenho (F1-Macro) nos Tres Momentos de Predicao", fontsize=11)
    plt.ylabel("F1-Macro no Conjunto de Teste")
    plt.xlabel("Momento da Coleta de Dados")
    plt.ylim(0.55, 0.92)
    plt.legend(title="Modelo", loc="lower right")
    plt.tight_layout()
    plt.savefig(FIGURAS_DIR / "comparativo_cenarios_f1.png", dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[OK] Grafico comparativo de cenarios salvo em {FIGURAS_DIR / 'comparativo_cenarios_f1.png'}")


def gerar_tabela_latex(df):
    df_c3 = df[df["Cenario"] == "Cenario 3"]
    linhas_tex = []
    linhas_tex.append("\\begin{table}[ht]")
    linhas_tex.append("\\centering")
    linhas_tex.append("\\small")
    linhas_tex.append("\\caption{Desempenho comparativo dos cinco modelos supervisionados no Cenário 3 (dados acumulados até o 2º semestre).}")
    linhas_tex.append("\\label{tab:comparativo_supervisionado}")
    linhas_tex.append("\\begin{tabular}{lcccc}")
    linhas_tex.append("\\toprule")
    linhas_tex.append("\\textbf{Modelo} & \\textbf{Acurácia} & \\textbf{Precisão Macro} & \\textbf{Revocação Macro} & \\textbf{F1 Macro} \\\\")
    linhas_tex.append("\\midrule")

    for _, row in df_c3.iterrows():
        linha = (
            f"{row['Modelo']} & "
            f"{row['Teste_Acuracia']*100:.1f}\\% & "
            f"{row['Teste_Precisao']*100:.1f}\\% & "
            f"{row['Teste_Revocacao']*100:.1f}\\% & "
            f"{row['Teste_F1_Macro']*100:.1f}\\% \\\\"
        )
        linhas_tex.append(linha)

    linhas_tex.append("\\bottomrule")
    linhas_tex.append("\\end{tabular}")
    linhas_tex.append("\\end{table}")

    arquivo_tex = TABELAS_DIR / "tabela_latex_parte1.tex"
    with open(arquivo_tex, "w", encoding="utf-8") as f:
        f.write("\n".join(linhas_tex))
    print(f"[OK] Tabela LaTeX exportada para {arquivo_tex}")


if __name__ == "__main__":
    executar_experimento_completo()
