"""
Runner experimental comparativo entre AG, PSO e CLONALG para a mochila multidimensional.

Executa baterias independentes com sementes fixadas, teto comum de avaliacoes
e coleta metricas de desempenho, tempo de execucao e convergencia.
"""

import json
from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.optimization.baseline import solucao_gulosa
from src.optimization.genetic import rodar_ag
from src.optimization.immune import rodar_clonalg
from src.optimization.problem import MochilaAvaliador, carregar_instancia
from src.optimization.swarm import rodar_pso

RAIZ = Path(__file__).parent.parent.parent
TABELAS_DIR = RAIZ / "results" / "tables"
TABELAS_DIR.mkdir(parents=True, exist_ok=True)

# sementes fixadas para reprodutibilidade
SEMENTES = [
    42, 123, 456, 789, 101,
    202, 303, 404, 505, 606,
    707, 808, 909, 1001, 1111,
]

MAX_EVALS = 10000


def rodar_experimento(instancia=None, sementes=None, max_evals=MAX_EVALS):
    """Executa a comparacao completa entre Guloso, AG, PSO e CLONALG."""
    if instancia is None:
        instancia = carregar_instancia()
    if sementes is None:
        sementes = SEMENTES

    execucoes = []
    historicos = {}

    # baseline deterministico de referencia
    av_guloso = MochilaAvaliador(instancia)
    sol_gulosa, valor_guloso = solucao_gulosa(av_guloso)
    execucoes.append({
        "algoritmo": "Guloso",
        "semente": 0,
        "melhor_valor": valor_guloso,
        "n_itens": int(sol_gulosa.sum()),
        "tempo_s": 0.0,
        "n_avaliacoes": av_guloso.n_avaliacoes,
        "viavel": av_guloso.is_valid(sol_gulosa),
    })

    algoritmos = {
        "AG": rodar_ag,
        "PSO": rodar_pso,
        "CLONALG": rodar_clonalg,
    }

    for nome, func in algoritmos.items():
        historicos[nome] = []
        for sem in sementes:
            av = MochilaAvaliador(instancia)
            rng = np.random.default_rng(sem)

            t0 = time.perf_counter()
            res = func(av, max_evals=max_evals, rng=rng)
            tempo_s = time.perf_counter() - t0

            execucoes.append({
                "algoritmo": nome,
                "semente": sem,
                "melhor_valor": res["melhor_valor"],
                "n_itens": int(sum(res["melhor_sol"])),
                "tempo_s": round(tempo_s, 4),
                "n_avaliacoes": res["n_avaliacoes"],
                "viavel": res["viavel"],
            })

            historicos[nome].append({
                "semente": sem,
                "historico": res["historico"],
                "hist_evals": res["hist_evals"],
            })

    df_exec = pd.DataFrame(execucoes)

    # calcula resumo estatistico das meta-heuristicas
    linhas_resumo = []
    for nome in ["Guloso", "AG", "PSO", "CLONALG"]:
        sub = df_exec[df_exec["algoritmo"] == nome]
        vals = sub["melhor_valor"].values
        tempos = sub["tempo_s"].values

        q75, q25 = np.percentile(vals, [75, 25])
        iqr = q75 - q25

        linhas_resumo.append({
            "Algoritmo": nome,
            "Melhor": float(np.max(vals)),
            "Media": round(float(np.mean(vals)), 2),
            "Desvio": round(float(np.std(vals)), 2),
            "Mediana": float(np.median(vals)),
            "IQR": round(float(iqr), 2),
            "Pior": float(np.min(vals)),
            "Taxa_Viabilidade": f"{(sub['viavel'].mean() * 100):.1f}%",
            "Tempo_Medio_s": round(float(np.mean(tempos)), 4),
            "Evals_Media": int(round(sub["n_avaliacoes"].mean())),
        })

    df_resumo = pd.DataFrame(linhas_resumo)

    return df_exec, df_resumo, historicos


def gerar_tabela_latex(df_resumo):
    """Gera codigo LaTeX formatado para o relatorio SBC."""
    linhas = [
        r"\begin{table}[ht]",
        r"\centering",
        r"\small",
        r"\caption{Comparativo experimental das meta-heuristicas na mochila multidimensional (15 repeticoes, teto de 10.000 avaliacoes).}",
        r"\label{tab:comparativo_otimizacao}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"\textbf{Algoritmo} & \textbf{Melhor} & \textbf{Média $\pm$ Desvio} & \textbf{Mediana (IQR)} & \textbf{Viabilidade} & \textbf{Tempo Médio (s)} \\",
        r"\midrule",
    ]
    for _, r in df_resumo.iterrows():
        nome = r["Algoritmo"]
        melhor = f"{r['Melhor']:.0f}"
        if nome == "Guloso":
            media_std = f"{r['Media']:.0f} (determ.)"
            med_iqr = f"{r['Mediana']:.0f} (-)"
            tempo = "< 0.001"
        else:
            media_std = f"{r['Media']:.1f} $\\pm$ {r['Desvio']:.1f}"
            med_iqr = f"{r['Mediana']:.1f} ({r['IQR']:.1f})"
            tempo = f"{r['Tempo_Medio_s']:.3f}"

        viab = r["Taxa_Viabilidade"].replace("%", r"\%")
        linhas.append(f"{nome} & {melhor} & {media_std} & {med_iqr} & {viab} & {tempo} \\\\")

    linhas.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])
    return "\n".join(linhas) + "\n"


def salvar_resultados(df_exec, df_resumo, historicos):
    """Exporta CSVs, JSON e codigo LaTeX com os resultados."""
    p_exec = TABELAS_DIR / "parte2_execucoes.csv"
    p_resumo = TABELAS_DIR / "parte2_resumo.csv"
    p_hist = TABELAS_DIR / "parte2_historicos.json"
    p_latex = TABELAS_DIR / "tabela_latex_parte2.tex"

    df_exec.to_csv(p_exec, index=False)
    df_resumo.to_csv(p_resumo, index=False)

    with open(p_hist, "w", encoding="utf-8") as f:
        json.dump(historicos, f, indent=2)

    with open(p_latex, "w", encoding="utf-8") as f:
        f.write(gerar_tabela_latex(df_resumo))

    print("Resultados salvos em results/tables/")


if __name__ == "__main__":
    df_exec, df_resumo, historicos = rodar_experimento()
    salvar_resultados(df_exec, df_resumo, historicos)
    print(df_resumo.to_string(index=False))
