"""
Heuristica gulosa de referencia e gerador de solucoes aleatorias viaveis.

Serve como baseline comparativo para os algoritmos de CI.
"""

import numpy as np
from src.optimization.problem import MochilaAvaliador


def solucao_gulosa(avaliador: MochilaAvaliador):
    """Heuristica gulosa classica: ordena por densidade e adiciona enquanto cabe.

    densidade_i = v_i / (w_i/W + u_i/V)

    Retorna (sol, valor, n_evals_usados).
    """
    n  = avaliador.n
    W  = avaliador.cap_peso
    V  = avaliador.cap_volume
    pesos   = avaliador.pesos
    volumes = avaliador.volumes
    valores = avaliador.valores

    denom     = (pesos / W) + (volumes / V)
    densidade = valores / (denom + 1e-9)
    ordem     = np.argsort(-densidade)   # melhor primeiro

    sol  = np.zeros(n, dtype=int)
    peso_acc   = 0.0
    volume_acc = 0.0

    for idx in ordem:
        if peso_acc + pesos[idx] <= W and volume_acc + volumes[idx] <= V:
            sol[idx]    = 1
            peso_acc   += pesos[idx]
            volume_acc += volumes[idx]

    valor, _, _ = avaliador.evaluate(sol)
    return sol, valor


def solucao_aleatoria(avaliador: MochilaAvaliador, rng: np.random.Generator):
    """Gera vetor binario aleatorio e aplica reparo pra garantir viabilidade."""
    s = rng.integers(0, 2, size=avaliador.n)
    s = avaliador.repair(s, rng)
    valor, _, _ = avaliador.evaluate(s)
    return s, valor


def baseline_guloso(instancia=None):
    """Roda heuristica gulosa e retorna resultado como dict."""
    av = MochilaAvaliador(instancia)
    sol, valor = solucao_gulosa(av)
    return {
        "algoritmo": "Guloso",
        "melhor_valor": valor,
        "n_itens_selecionados": int(sol.sum()),
        "viavel": av.is_valid(sol),
    }


if __name__ == "__main__":
    res = baseline_guloso()
    print(res)
