"""
Testes para o modulo de otimizacao (problem.py, baseline.py).

Usa instancia pequena de n=5 com solucao otima conhecida.
"""

import numpy as np
import pytest

from src.optimization.problem import MochilaAvaliador, gerar_instancia


# instancia pequena de n=5 com otimo conhecido
_INST_PEQUENA = {
    "n": 5,
    "valores":        [10, 20, 30, 40, 50],
    "pesos":          [2,  4,  6,  8,  10],
    "volumes":        [3,  5,  7,  9,  11],
    "limite_peso":    15,
    "limite_volume":  18,
}
# solucao otima viavel para n=5: itens 1 e 4 (valor=70, peso=14<=15, volume=16<=18)
_OTIMO_PEQUENO_SOL   = [0, 1, 0, 0, 1]
_OTIMO_PEQUENO_VALOR = 70


class TestMochilaAvaliador:
    def setup_method(self):
        self.av = MochilaAvaliador(_INST_PEQUENA)

    def test_evaluate_vazio(self):
        sol = [0, 0, 0, 0, 0]
        valor, viavel, viol = self.av.evaluate(sol)
        assert valor == 0
        assert viavel is True
        assert viol["excesso_peso"] == 0

    def test_evaluate_tudo_selecionado(self):
        sol = [1, 1, 1, 1, 1]
        valor, viavel, viol = self.av.evaluate(sol)
        assert valor == sum(_INST_PEQUENA["valores"])
        assert viavel is False

    def test_avalia_solucao_otima(self):
        valor, viavel, _ = self.av.evaluate(_OTIMO_PEQUENO_SOL)
        assert viavel is True
        assert valor == pytest.approx(_OTIMO_PEQUENO_VALOR)

    def test_is_valid_vazio(self):
        assert self.av.is_valid([0, 0, 0, 0, 0]) is True

    def test_is_valid_nao_conta_avaliacao(self):
        antes = self.av.n_avaliacoes
        self.av.is_valid([0, 0, 0, 0, 0])
        assert self.av.n_avaliacoes == antes  # is_valid nao deve incrementar

    def test_repair_torna_viavel(self):
        """Solucao inviavel (todos 1s) deve virar viavel apos reparo."""
        sol_ruim = np.ones(5, dtype=int)
        sol_fix  = self.av.repair(sol_ruim)
        assert self.av.is_valid(sol_fix)

    def test_repair_mantem_viavel(self):
        """Solucao ja viavel nao deve ser alterada pelo reparo."""
        sol_ok = np.array(_OTIMO_PEQUENO_SOL)
        sol_fix = self.av.repair(sol_ok)
        assert self.av.is_valid(sol_fix)
        assert np.array_equal(sol_fix, sol_ok)

    def test_contador_avaliacoes(self):
        av2 = MochilaAvaliador(_INST_PEQUENA)
        for _ in range(5):
            av2.evaluate([0, 0, 0, 0, 0])
        assert av2.n_avaliacoes == 5


class TestInstanciaGrande:
    def test_gerar_instancia_sem_salvar(self):
        inst = gerar_instancia(n=30, seed=42, salvar=False)
        assert inst["n"] == 30
        assert len(inst["valores"]) == 30
        assert inst["limite_peso"] > 0
        assert inst["limite_volume"] > 0

    def test_reparo_instancia_padrao(self):
        from src.optimization.problem import carregar_instancia
        inst = carregar_instancia()
        av = MochilaAvaliador(inst)
        rng = np.random.default_rng(99)
        sol = rng.integers(0, 2, size=av.n)
        sol_fix = av.repair(sol)
        assert av.is_valid(sol_fix)


class TestPSO:
    """Testes de viabilidade e convergencia do PSO Binario."""

    def setup_method(self):
        from src.optimization.problem import carregar_instancia
        self.inst = carregar_instancia()

    def test_pso_retorna_solucao_viavel(self):
        from src.optimization.swarm import rodar_pso
        av  = MochilaAvaliador(self.inst)
        rng = np.random.default_rng(7)
        res = rodar_pso(av, n_particulas=20, max_evals=600, rng=rng)
        assert res["viavel"]

    def test_pso_melhora_em_relacao_a_zero(self):
        from src.optimization.swarm import rodar_pso
        av  = MochilaAvaliador(self.inst)
        rng = np.random.default_rng(42)
        res = rodar_pso(av, n_particulas=20, max_evals=600, rng=rng)
        assert res["melhor_valor"] > 0

    def test_pso_historico_nao_decresce(self):
        """Historico de gbest nunca pode diminuir (e o melhor global acumulado)."""
        from src.optimization.swarm import rodar_pso
        av  = MochilaAvaliador(self.inst)
        rng = np.random.default_rng(13)
        res = rodar_pso(av, n_particulas=20, max_evals=600, rng=rng)
        hist = res["historico"]
        for i in range(1, len(hist)):
            assert hist[i] >= hist[i-1] - 1e-9

    def test_pso_respeita_orcamento(self):
        from src.optimization.swarm import rodar_pso
        max_e = 400
        av  = MochilaAvaliador(self.inst)
        rng = np.random.default_rng(0)
        res = rodar_pso(av, n_particulas=20, max_evals=max_e, rng=rng)
        # pode passar um pouco por completar o ultimo ciclo, mas nao muito
        assert res["n_avaliacoes"] <= max_e + 20 + 1


class TestCLONALG:
    def setup_method(self):
        from src.optimization.problem import carregar_instancia
        self.inst = carregar_instancia()

    def test_hipermutacao_preserva_estrutura(self):
        from src.optimization.immune import _hipermutacao
        rng = np.random.default_rng(42)
        ind = np.array([0, 1, 0, 1, 1, 0])
        mut = _hipermutacao(ind, taxa=0.5, rng=rng)
        assert len(mut) == len(ind)
        assert set(np.unique(mut)).issubset({0, 1})

    def test_clonalg_retorna_solucao_viavel(self):
        from src.optimization.immune import rodar_clonalg
        av  = MochilaAvaliador(self.inst)
        rng = np.random.default_rng(7)
        res = rodar_clonalg(av, n_pop=15, max_evals=600, rng=rng)
        assert res["viavel"]

    def test_clonalg_melhora_em_relacao_a_zero(self):
        from src.optimization.immune import rodar_clonalg
        av  = MochilaAvaliador(self.inst)
        rng = np.random.default_rng(42)
        res = rodar_clonalg(av, n_pop=15, max_evals=600, rng=rng)
        assert res["melhor_valor"] > 0

    def test_clonalg_historico_nao_decresce(self):
        from src.optimization.immune import rodar_clonalg
        av  = MochilaAvaliador(self.inst)
        rng = np.random.default_rng(13)
        res = rodar_clonalg(av, n_pop=15, max_evals=600, rng=rng)
        hist = res["historico"]
        for i in range(1, len(hist)):
            assert hist[i] >= hist[i-1] - 1e-9

    def test_clonalg_respeita_orcamento(self):
        from src.optimization.immune import rodar_clonalg
        max_e = 400
        av  = MochilaAvaliador(self.inst)
        rng = np.random.default_rng(0)
        res = rodar_clonalg(av, n_pop=15, max_evals=max_e, rng=rng)
        assert res["n_avaliacoes"] <= max_e

