"""
Gera graficos comparativos de convergencia e distribuicao da Parte 2.
Exporta figuras em alta resolucao para o relatorio SBC.
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = Path(__file__).parent.parent.parent
TABELAS_DIR = RAIZ / "results" / "tables"
FIGURAS_DIR = RAIZ / "results" / "figures"
FIGURAS_DIR.mkdir(parents=True, exist_ok=True)


def plotar_convergencia(historicos, baseline_valor=None, max_evals=10000, out_name="convergencia_metaheuristicas.png"):
    """Gera curva media de convergencia com envelope de desvio-padrao."""
    # grid comum de avaliacoes para interpolacao
    evals_grid = np.linspace(0, max_evals, 200)

    plt.figure(figsize=(8, 5))
    if baseline_valor is not None:
        plt.axhline(
            y=baseline_valor, color="gray", linestyle="--", linewidth=1.2,
            label=f"Baseline Guloso ({baseline_valor:.0f})"
        )

    cores = {
        "AG": "#1f77b4",
        "PSO": "#2ca02c",
        "CLONALG": "#d62728",
    }

    for nome, runs in historicos.items():
        curvas = []
        for r in runs:
            x = r["hist_evals"]
            y = r["historico"]
            # interpola para alinhar nos mesmos pontos de avaliacao
            y_interp = np.interp(evals_grid, x, y)
            curvas.append(y_interp)

        curvas = np.array(curvas)
        media = np.mean(curvas, axis=0)
        std = np.std(curvas, axis=0)

        c = cores.get(nome, None)
        plt.plot(evals_grid, media, label=f"{nome} (media)", color=c, linewidth=2.0)
        plt.fill_between(evals_grid, media - std, media + std, color=c, alpha=0.15)

    plt.title("Convergencia das Meta-heuristicas vs Avaliacoes da Funcao Objetivo", fontsize=12)
    plt.xlabel("Numero de Avaliacoes da Funcao Objetivo", fontsize=11)
    plt.ylabel("Melhor Valor da Mochila", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", framealpha=0.9)
    plt.tight_layout()

    out_p = FIGURAS_DIR / out_name
    plt.savefig(out_p, dpi=300)
    plt.close()
    print(f"Salvo: {out_p}")


def plotar_boxplot_valores(df_exec, baseline_valor=None):
    """Gera boxplot do melhor valor atingido em 15 sementes."""
    # filtra apenas as meta-heuristicas
    df_meta = df_exec[df_exec["algoritmo"] != "Guloso"].copy()

    plt.figure(figsize=(7, 5))
    ax = df_meta.boxplot(
        column="melhor_valor", by="algoritmo", grid=True,
        patch_artist=True, return_type="axes"
    )["melhor_valor"]

    plt.title("Distribuicao do Melhor Valor por Algoritmo", fontsize=12)
    plt.suptitle("")
    plt.xlabel("Algoritmo", fontsize=11)
    plt.ylabel("Valor Obtido", fontsize=11)
    if baseline_valor is not None:
        plt.axhline(y=baseline_valor, color="gray", linestyle="--", linewidth=1.2, label=f"Guloso ({baseline_valor:.0f})")
        plt.legend(loc="lower right")
    plt.tight_layout()

    out_p = FIGURAS_DIR / "boxplot_metaheuristicas.png"
    plt.savefig(out_p, dpi=300)
    plt.close()
    print(f"Salvo: {out_p}")


def gerar_todas_figuras():
    p_exec = TABELAS_DIR / "parte2_execucoes.csv"
    p_hist = TABELAS_DIR / "parte2_historicos.json"

    df_exec = pd.read_csv(p_exec)
    with open(p_hist, encoding="utf-8") as f:
        historicos = json.load(f)

    sub_guloso = df_exec[df_exec["algoritmo"] == "Guloso"]
    val_guloso = float(sub_guloso["melhor_valor"].iloc[0]) if len(sub_guloso) > 0 else None

    # curva completa (10.000 avaliacoes) e recorte focado na subida (6.000)
    plotar_convergencia(historicos, baseline_valor=val_guloso, max_evals=10000, out_name="convergencia_metaheuristicas.png")
    plotar_convergencia(historicos, baseline_valor=val_guloso, max_evals=6000, out_name="convergencia_metaheuristicas_6k.png")
    plotar_boxplot_valores(df_exec, baseline_valor=val_guloso)


if __name__ == "__main__":
    gerar_todas_figuras()
