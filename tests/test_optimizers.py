"""Testes automatizados para os otimizadores bioinspirados da Parte 2 (Problema 13).

Cobre a validação unitária e integrada do Algoritmo Genético (`src/optimization/genetic.py`),
incluindo operadores implementados do zero (inicialização viável, torneio binário, cruzamento
de 2 pontos e uniforme, mutação bit-flip com reparo, elitismo, respeito estrito ao orçamento B
e reprodutibilidade por semente).
"""

from __future__ import annotations

import numpy as np
import pytest

from src.optimization.genetic import (
    GeneticAlgorithm,
    bit_flip_mutation,
    initialize_population,
    run_genetic_algorithm,
    tournament_selection,
    two_point_crossover,
    uniform_crossover,
)
from src.optimization.problem import FeatureSelectionProblem, check_feasibility


@pytest.fixture(scope="module")
def controlled_problem() -> FeatureSelectionProblem:
    """Pequena instância controlada (D = 8, 2 atributos informativos + 6 ruídos) para testes rápidos."""
    rng = np.random.default_rng(42)
    n_samples = 100
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2), dtype=np.int64)
    informative = np.column_stack(
        [
            y * 3.5 + rng.normal(0.0, 0.4, size=n_samples),
            y * -3.5 + rng.normal(0.0, 0.4, size=n_samples),
        ]
    )
    noise = rng.normal(0.0, 4.0, size=(n_samples, 6))
    X = np.hstack([informative, noise])
    return FeatureSelectionProblem(X_train=X, y_train=y, alpha=0.05, cv_splits=5, seed=42)


def test_ga_population_initialization_is_feasible_and_reproducible() -> None:
    """Verifica inicialização binária 100% viável e determinística por semente."""
    rng1 = np.random.default_rng(42)
    rng2 = np.random.default_rng(42)

    pop1 = initialize_population(pop_size=25, n_features=30, rng=rng1)
    pop2 = initialize_population(pop_size=25, n_features=30, rng=rng2)

    assert pop1.shape == (25, 30)
    assert np.all(np.isin(pop1, [0, 1]))
    assert np.all(np.sum(pop1, axis=1) >= 1)
    assert np.array_equal(pop1, pop2)


def test_ga_tournament_selection_prefers_fitter_individual() -> None:
    """Verifica que o torneio binário seleciona o melhor entre os competidores sorteados."""
    population = np.array(
        [
            [1, 0, 0, 0],
            [1, 1, 1, 1],
        ],
        dtype=np.int64,
    )
    fitnesses = [0.20, 0.95]
    rng = np.random.default_rng(10)

    # Em população de tamanho 2 com torneio k=2 sem reposição, o indivíduo 1 deve vencer sempre
    for _ in range(10):
        winner = tournament_selection(population, fitnesses, rng, k=2)
        assert np.array_equal(winner, population[1])


def test_ga_crossover_operators_preserve_binary_domain_and_genes() -> None:
    """Testa cruzamento de 2 pontos e uniforme com p_c = 1.0 e p_c = 0.0."""
    p1 = np.zeros(12, dtype=np.int64)
    p2 = np.ones(12, dtype=np.int64)
    rng = np.random.default_rng(42)

    # Com p_c = 0.0 deve retornar cópias idênticas aos pais
    c1_no, c2_no = two_point_crossover(p1, p2, rng, crossover_prob=0.0)
    assert np.array_equal(c1_no, p1)
    assert np.array_equal(c2_no, p2)

    # Com p_c = 1.0 a soma dos genes entre child1 e child2 em cada posição deve ser igual a p1 + p2
    c1_tp, c2_tp = two_point_crossover(p1, p2, rng, crossover_prob=1.0)
    assert np.all(np.isin(c1_tp, [0, 1]))
    assert np.all(np.isin(c2_tp, [0, 1]))
    assert np.array_equal(c1_tp + c2_tp, p1 + p2)
    assert int(np.sum(c1_tp)) > 0 and int(np.sum(c2_tp)) > 0

    c1_uf, c2_uf = uniform_crossover(p1, p2, rng, crossover_prob=1.0)
    assert np.all(np.isin(c1_uf, [0, 1]))
    assert np.all(np.isin(c2_uf, [0, 1]))
    assert np.array_equal(c1_uf + c2_uf, p1 + p2)


def test_ga_bit_flip_mutation_and_immediate_repair() -> None:
    """Verifica que a mutação bit-flip aplica repair imediato caso gere vetor nulo."""
    rng = np.random.default_rng(42)
    all_ones = np.ones(10, dtype=np.int64)

    # Com p_m = 1.0, todos os 1s viram 0s, acionando obrigatoriamente o repair(x)
    mutated = bit_flip_mutation(all_ones, rng, mutation_prob=1.0)
    is_feasible, n_violations = check_feasibility(mutated)

    assert is_feasible is True
    assert n_violations == 0
    assert int(np.sum(mutated)) == 1


def test_ga_strict_budget_monotonic_elitism_and_reproducibility(
    controlled_problem: FeatureSelectionProblem,
) -> None:
    """Valida orçamento exato B, convergência monótona por elitismo e reprodutibilidade."""
    budget = 63  # Valor não múltiplo de pop_size para testar parada exata no meio de uma geração
    res1 = run_genetic_algorithm(
        problem=controlled_problem,
        pop_size=12,
        elitism_count=2,
        max_evaluations=budget,
        seed=42,
    )
    res2 = run_genetic_algorithm(
        problem=controlled_problem,
        pop_size=12,
        elitism_count=2,
        max_evaluations=budget,
        seed=42,
    )

    assert res1.n_evaluations == budget
    assert len(res1.convergence_history) == budget
    assert res1.is_feasible is True
    assert res1.n_violations == 0
    assert res1.feasibility_rate == 1.0

    # Elitismo garante que o histórico da melhor solução jamais decresce
    diffs = np.diff(res1.convergence_history)
    assert np.all(diffs >= -1e-12)

    # Reprodutibilidade exata com a mesma semente
    assert np.isclose(res1.best_fitness, res2.best_fitness, atol=1e-12)
    assert np.array_equal(res1.best_solution, res2.best_solution)
    assert np.allclose(res1.convergence_history, res2.convergence_history)

    # Na instância controlada (2 features relevantes), o AG deve superar todas as 8 features
    all_features_eval = controlled_problem.evaluate(np.ones(8, dtype=np.int64))
    assert res1.best_fitness >= all_features_eval.fitness


def test_ga_on_uci_breast_cancer_dataset() -> None:
    """Executa o AG sobre a base oficial UCI Breast Cancer e verifica todos os campos exigidos."""
    problem = FeatureSelectionProblem(seed=42, max_evaluations=80)
    ga = GeneticAlgorithm(
        pop_size=20,
        tournament_size=2,
        crossover_prob=0.85,
        elitism_count=2,
        crossover_type="uniform",
        max_evaluations=80,
        seed=42,
    )
    result = ga.run(problem=problem)

    required_keys = {
        "method",
        "best_solution",
        "best_selected_indices",
        "best_selected_features",
        "best_fitness",
        "best_f1_cv",
        "best_n_features",
        "best_feature_ratio",
        "is_feasible",
        "n_violations",
        "feasibility_rate",
        "n_evaluations",
        "elapsed_time",
        "convergence_history",
        "generation_history",
    }
    assert required_keys.issubset(result.keys())
    assert result.n_evaluations == 80
    assert result.is_feasible is True
    assert 1 <= result.best_n_features <= 30
    assert 0.94 <= result.best_f1_cv <= 1.0
