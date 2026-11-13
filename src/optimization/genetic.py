"""
Algoritmo Genetico para a mochila multidimensional 0/1.

Representacao: cromossomo binario de tamanho n.
Selecao:       torneio de tamanho k (default k=3)
Cruzamento:    2 pontos (default) ou uniforme
Mutacao:       bit-flip com prob p_m = 1/n
Elitismo:      preserva o melhor individuo de cada geracao
"""

import numpy as np
from src.optimization.problem import MochilaAvaliador


def _torneio(pop_fitness, k, rng):
    """Seleciona um individuo por torneio de tamanho k.

    Retorna o indice do vencedor.
    """
    candidatos = rng.choice(len(pop_fitness), size=k, replace=False)
    return candidatos[np.argmax(pop_fitness[candidatos])]


def _crossover_2pontos(pai1, pai2, rng):
    """Cruzamento de 2 pontos. Retorna dois filhos."""
    n = len(pai1)
    p1, p2 = sorted(rng.choice(n, size=2, replace=False))
    filho1 = np.concatenate([pai1[:p1], pai2[p1:p2], pai1[p2:]])
    filho2 = np.concatenate([pai2[:p1], pai1[p1:p2], pai2[p2:]])
    return filho1, filho2


def _crossover_uniforme(pai1, pai2, rng):
    """Cruzamento uniforme: cada gene vem do pai1 ou pai2 com prob 0.5."""
    mask = rng.integers(0, 2, size=len(pai1)).astype(bool)
    filho1 = np.where(mask, pai1, pai2)
    filho2 = np.where(mask, pai2, pai1)
    return filho1, filho2


def _mutacao_bitflip(ind, p_m, rng):
    """Flipa cada bit com probabilidade p_m."""
    flips = rng.random(size=len(ind)) < p_m
    return np.where(flips, 1 - ind, ind)


def rodar_ag(
    avaliador: MochilaAvaliador,
    tam_pop=50,
    max_evals=10000,
    p_cross=0.85,
    tipo_cross="2pontos",
    k_torneio=3,
    rng: np.random.Generator = None,
):
    """Executa o Algoritmo Genetico e retorna historico e melhor solucao encontrada."""
    if rng is None:
        rng = np.random.default_rng()

    n   = avaliador.n
    p_m = 1.0 / n   # taxa de mutacao classica

    # populacao inicial (aleatorio + reparo)
    pop = []
    for _ in range(tam_pop):
        s = rng.integers(0, 2, size=n)
        s = avaliador.repair(s, rng)
        pop.append(s)
    pop = np.array(pop)

    # avalia populacao inicial contabilizando no orcamento
    fitness = np.array([avaliador.evaluate(ind)[0] for ind in pop])

    historico = []   # melhor fitness por geracao (curva de convergencia)
    hist_evals = []  # numero de avaliacoes no momento de cada registro

    melhor_idx = int(np.argmax(fitness))
    melhor_sol = pop[melhor_idx].copy()
    melhor_fit = fitness[melhor_idx]
    historico.append(melhor_fit)
    hist_evals.append(avaliador.n_avaliacoes)

    while avaliador.n_avaliacoes < max_evals:
        nova_pop = []
        nova_fit = []

        # elitismo: copia o melhor direto
        nova_pop.append(melhor_sol.copy())
        nova_fit.append(melhor_fit)

        while len(nova_pop) < tam_pop:
            # selecao
            i1 = _torneio(fitness, k_torneio, rng)
            i2 = _torneio(fitness, k_torneio, rng)

            # cruzamento
            if rng.random() < p_cross:
                if tipo_cross == "uniforme":
                    f1, f2 = _crossover_uniforme(pop[i1], pop[i2], rng)
                else:
                    f1, f2 = _crossover_2pontos(pop[i1], pop[i2], rng)
            else:
                f1, f2 = pop[i1].copy(), pop[i2].copy()

            # mutacao
            f1 = _mutacao_bitflip(f1, p_m, rng)
            f2 = _mutacao_bitflip(f2, p_m, rng)

            # reparo pra garantir viabilidade
            f1 = avaliador.repair(f1, rng)
            f2 = avaliador.repair(f2, rng)

            if avaliador.n_avaliacoes >= max_evals:
                break

            fit1 = avaliador.evaluate(f1)[0]
            if avaliador.n_avaliacoes >= max_evals:
                nova_pop.append(f1); nova_fit.append(fit1)
                break
            fit2 = avaliador.evaluate(f2)[0]

            nova_pop.append(f1); nova_fit.append(fit1)
            if len(nova_pop) < tam_pop:
                nova_pop.append(f2); nova_fit.append(fit2)

        pop     = np.array(nova_pop[:tam_pop])
        fitness = np.array(nova_fit[:tam_pop])

        melhor_idx = int(np.argmax(fitness))
        if fitness[melhor_idx] > melhor_fit:
            melhor_fit = fitness[melhor_idx]
            melhor_sol = pop[melhor_idx].copy()

        historico.append(melhor_fit)
        hist_evals.append(avaliador.n_avaliacoes)

    return {
        "algoritmo":        "AG",
        "melhor_valor":     melhor_fit,
        "melhor_sol":       melhor_sol.tolist(),
        "historico":        historico,
        "hist_evals":       hist_evals,
        "n_avaliacoes":     avaliador.n_avaliacoes,
        "viavel":           avaliador.is_valid(melhor_sol),
    }
