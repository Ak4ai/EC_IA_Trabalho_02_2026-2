"""
Definicao da instancia da mochila multidimensional 0/1 (peso + volume)
e funcoes de avaliacao, viabilidade e reparo.

Instancia fixa gerada com rng(0) e salva em data/knapsack_instance.json
pra garantir reproducibilidade.
"""

import json
import pathlib
import numpy as np

# caminho padrao da instancia
_INST_PATH = pathlib.Path(__file__).parents[2] / "data" / "knapsack_instance.json"


def gerar_instancia(n=30, seed=0, salvar=True):
    """Gera instancia aleatoria com n itens e dois recursos (peso, volume).

    Capacidades = 50% da soma total de cada recurso (heuristica classica).
    """
    rng = np.random.default_rng(seed)

    valores  = rng.integers(10, 100, size=n).tolist()   # v_i em [10, 99]
    pesos    = rng.integers(5,  50,  size=n).tolist()   # w_i em [5, 49]
    volumes  = rng.integers(5,  50,  size=n).tolist()   # u_i em [5, 49]

    limite_peso   = int(0.50 * sum(pesos))
    limite_volume = int(0.50 * sum(volumes))

    instancia = {
        "n": n,
        "valores":        valores,
        "pesos":          pesos,
        "volumes":        volumes,
        "limite_peso":    limite_peso,
        "limite_volume":  limite_volume,
    }

    if salvar:
        _INST_PATH.parent.mkdir(parents=True, exist_ok=True)
        with open(_INST_PATH, "w") as f:
            json.dump(instancia, f, indent=2)

    return instancia


def carregar_instancia(path=None):
    """Carrega instancia do disco. Gera e salva se nao existir."""
    p = pathlib.Path(path) if path else _INST_PATH
    if not p.exists():
        return gerar_instancia()
    with open(p) as f:
        return json.load(f)


class MochilaAvaliador:
    """Avalia solucoes binarias para a instancia dada.

    Atributos expostos:
        n_avaliacoes  -- contador de chamadas a evaluate()
    """

    def __init__(self, instancia=None):
        inst = instancia if instancia else carregar_instancia()
        self.n       = inst["n"]
        self.valores  = np.array(inst["valores"],  dtype=float)
        self.pesos    = np.array(inst["pesos"],    dtype=float)
        self.volumes  = np.array(inst["volumes"],  dtype=float)
        self.cap_peso   = inst["limite_peso"]
        self.cap_volume = inst["limite_volume"]
        self.n_avaliacoes = 0

    def _peso_total(self, sol):
        return float(np.dot(sol, self.pesos))

    def _volume_total(self, sol):
        return float(np.dot(sol, self.volumes))

    def evaluate(self, sol):
        """Avalia vetor binario sol (array ou lista de 0/1).

        Retorna tupla (valor, viavel, violacoes):
            valor     -- soma dos valores dos itens selecionados
            viavel    -- True se ambas restricoes respeitadas
            violacoes -- dict com excesso de peso e volume (0 se ok)
        """
        self.n_avaliacoes += 1
        s = np.asarray(sol, dtype=int)
        valor  = float(np.dot(s, self.valores))
        peso   = self._peso_total(s)
        volume = self._volume_total(s)

        exc_peso   = max(0.0, peso   - self.cap_peso)
        exc_volume = max(0.0, volume - self.cap_volume)
        viavel = (exc_peso == 0.0 and exc_volume == 0.0)

        violacoes = {"excesso_peso": exc_peso, "excesso_volume": exc_volume}
        return valor, viavel, violacoes

    def is_valid(self, sol):
        """Retorna True se sol e viavel."""
        _, ok, _ = self.evaluate(sol)
        self.n_avaliacoes -= 1
        return ok

    def repair(self, sol, rng=None):
        """Reparo guloso: remove itens com pior densidade ate viabilidade.

        densidade_i = v_i / (w_i/W + u_i/V)

        Modifica e retorna uma copia de sol.
        """
        s = np.array(sol, dtype=int)
        # densidade normalizada pelos limites de cada recurso
        denom = (self.pesos / self.cap_peso) + (self.volumes / self.cap_volume)
        densidade = self.valores / (denom + 1e-9)

        # ordena itens selecionados candidatos a remocao
        selecionados = np.where(s == 1)[0]
        ordem = selecionados[np.argsort(densidade[selecionados])]

        for idx in ordem:
            if self._peso_total(s) <= self.cap_peso and self._volume_total(s) <= self.cap_volume:
                break
            s[idx] = 0

        return s
