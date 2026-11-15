"""
PSO Binario para a mochila multidimensional 0/1.

Particulas possuem posicao binaria e velocidade continua.
Mapeamento binario via funcao sigmoide: P(x_i=1) = sigmoid(v_i).
"""

import numpy as np
from src.optimization.problem import MochilaAvaliador


def _sigmoid(v):
    """Sigmoide numericamente estavel."""
    # clipa antes pra nao nem chegar no overflow
    v_clip = np.clip(v, -6.0, 6.0)
    return 1.0 / (1.0 + np.exp(-v_clip))


def rodar_pso(
    avaliador: MochilaAvaliador,
    n_particulas=30,
    max_evals=10000,
    w=0.7,
    c1=1.5,
    c2=1.5,
    v_max=6.0,
    rng: np.random.Generator = None,
):
    """Executa o PSO Binario e retorna historico e melhor solucao encontrada."""
    if rng is None:
        rng = np.random.default_rng()

    n = avaliador.n

    # inicializa posicoes e velocidades
    # posicoes binarias aleatorias reparadas
    pos = np.array([
        avaliador.repair(rng.integers(0, 2, size=n), rng)
        for _ in range(n_particulas)
    ])
    vel = rng.uniform(-v_max / 2, v_max / 2, size=(n_particulas, n))

    # avalia enxame inicial
    fit = np.array([avaliador.evaluate(pos[i])[0] for i in range(n_particulas)])

    # pbest: melhor posicao individual
    pbest_pos = pos.copy()
    pbest_fit = fit.copy()

    # gbest: melhor global
    gbest_idx = int(np.argmax(pbest_fit))
    gbest_pos = pbest_pos[gbest_idx].copy()
    gbest_fit = pbest_fit[gbest_idx]

    historico  = [gbest_fit]
    hist_evals = [avaliador.n_avaliacoes]

    while avaliador.n_avaliacoes < max_evals:
        r1 = rng.random(size=(n_particulas, n))
        r2 = rng.random(size=(n_particulas, n))

        # atualiza velocidade (formula padrao PSO)
        vel = (
            w * vel
            + c1 * r1 * (pbest_pos - pos)
            + c2 * r2 * (gbest_pos - pos)
        )
        # clipa velocidade para evitar overflow na sigmoide
        # mesmo com v_max=6 a sigmoide ja satura em ~0.998, suficiente
        vel = np.clip(vel, -v_max, v_max)

        # atualiza posicao binaria via sigmoide
        prob = _sigmoid(vel)
        pos_nova = (rng.random(size=(n_particulas, n)) < prob).astype(int)

        # repara cada particula
        for i in range(n_particulas):
            if avaliador.n_avaliacoes >= max_evals:
                break
            pos[i] = avaliador.repair(pos_nova[i], rng)
            fit[i] = avaliador.evaluate(pos[i])[0]

            # atualiza pbest
            if fit[i] > pbest_fit[i]:
                pbest_fit[i] = fit[i]
                pbest_pos[i] = pos[i].copy()

        # atualiza gbest
        melhor_idx = int(np.argmax(pbest_fit))
        if pbest_fit[melhor_idx] > gbest_fit:
            gbest_fit = pbest_fit[melhor_idx]
            gbest_pos = pbest_pos[melhor_idx].copy()

        historico.append(gbest_fit)
        hist_evals.append(avaliador.n_avaliacoes)

    return {
        "algoritmo":    "PSO",
        "melhor_valor": gbest_fit,
        "melhor_sol":   gbest_pos.tolist(),
        "historico":    historico,
        "hist_evals":   hist_evals,
        "n_avaliacoes": avaliador.n_avaliacoes,
        "viavel":       avaliador.is_valid(gbest_pos),
    }
