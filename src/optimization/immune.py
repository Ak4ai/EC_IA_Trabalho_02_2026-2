"""
Algoritmo de selecao clonal (CLONALG) para o problema da mochila multidimensional.
Usa hipermutacao somatica baseada em afinidade e insercao de novos anticorpos para diversidade.
"""

import numpy as np
from src.optimization.problem import MochilaAvaliador


def _hipermutacao(anticorpo, taxa, rng):
    flips = rng.random(size=len(anticorpo)) < taxa
    return np.where(flips, 1 - anticorpo, anticorpo)


def rodar_clonalg(
    avaliador: MochilaAvaliador,
    n_pop=20,
    beta=0.5,
    d=5,
    alpha=0.9,
    rho=5.0,
    max_evals=10000,
    rng: np.random.Generator = None,
):
    if rng is None:
        rng = np.random.default_rng()

    n = avaliador.n

    pop = np.array([
        avaliador.repair(rng.integers(0, 2, size=n), rng)
        for _ in range(n_pop)
    ])
    fit = np.array([avaliador.evaluate(ind)[0] for ind in pop])

    melhor_sol = pop[np.argmax(fit)].copy()
    melhor_fit = float(np.max(fit))

    historico  = [melhor_fit]
    hist_evals = [avaliador.n_avaliacoes]

    while avaliador.n_avaliacoes < max_evals:
        ordem = np.argsort(-fit)
        pop   = pop[ordem]
        fit   = fit[ordem]

        fit_max = fit[0]
        fit_min = fit[-1]
        fit_norm = (fit - fit_min) / (fit_max - fit_min + 1e-9)

        clones_pop = []
        clones_fit = []

        for i in range(n_pop):
            n_clones = max(1, round(beta * n_pop / (i + 1)))
            taxa_mut = alpha * np.exp(-rho * fit_norm[i])

            for _ in range(n_clones):
                if avaliador.n_avaliacoes >= max_evals:
                    break
                clone = _hipermutacao(pop[i], taxa_mut, rng)
                clone = avaliador.repair(clone, rng)
                f_clone = avaliador.evaluate(clone)[0]
                clones_pop.append(clone)
                clones_fit.append(f_clone)

            if avaliador.n_avaliacoes >= max_evals:
                break

        todos_pop = np.vstack([pop, clones_pop]) if clones_pop else pop
        todos_fit = np.concatenate([fit, clones_fit]) if clones_fit else fit
        melhores  = np.argsort(-todos_fit)[:n_pop]
        pop = todos_pop[melhores]
        fit = todos_fit[melhores]

        # receptor editing (diversidade)
        for j in range(d):
            if avaliador.n_avaliacoes >= max_evals:
                break
            novo = avaliador.repair(rng.integers(0, 2, size=n), rng)
            f_novo = avaliador.evaluate(novo)[0]
            pop[-d + j] = novo
            fit[-d + j] = f_novo

        idx_m = int(np.argmax(fit))
        if fit[idx_m] > melhor_fit:
            melhor_fit = float(fit[idx_m])
            melhor_sol = pop[idx_m].copy()

        historico.append(melhor_fit)
        hist_evals.append(avaliador.n_avaliacoes)

    return {
        "algoritmo":    "CLONALG",
        "melhor_valor": melhor_fit,
        "melhor_sol":   melhor_sol.tolist(),
        "historico":    historico,
        "hist_evals":   hist_evals,
        "n_avaliacoes": avaliador.n_avaliacoes,
        "viavel":       avaliador.is_valid(melhor_sol),
    }
