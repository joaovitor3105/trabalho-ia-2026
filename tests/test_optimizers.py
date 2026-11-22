"""Testes automatizados para os otimizadores bioinspirados da Parte 2 (Problema 13).

Cobre a validação unitária e integrada do Algoritmo Genético (`src/optimization/genetic.py`),
incluindo operadores implementados do zero (inicialização viável, torneio binário, cruzamento
de 2 pontos e uniforme, mutação bit-flip com reparo, elitismo, respeito estrito ao orçamento B
e reprodutibilidade por semente), e do CLONALG (`src/optimization/immune.py`): repertório
viável, seleção dos n1 mais afins, clonagem proporcional ao ranking, hipermutação inversamente
proporcional à afinidade, re-seleção, edição de receptores, orçamento estrito e interface de
resultado idêntica à do AG, e do PSO Binário (`src/optimization/swarm.py`): função de
transferência sigmoide, enxame inicial viável, atualização de velocidade com clamping,
amostragem probabilística com reparo, inércia, orçamento estrito, convergência e interface de
resultado idêntica à do AG e do CLONALG.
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
from src.optimization.immune import (
    CLONALG,
    clone_counts,
    generate_receptors,
    hypermutate,
    hypermutation_rates,
    rank_by_affinity,
    run_clonalg,
)
from src.optimization.problem import FeatureSelectionProblem, check_feasibility
from src.optimization.swarm import (
    BinaryPSO,
    clamp_velocity,
    inertia_schedule,
    initialize_swarm,
    planned_iterations,
    run_bpso,
    sample_position,
    sigmoid,
    update_velocity,
)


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


# ---------------------------------------------------------------------------
# CLONALG — Sistema Imunológico Artificial (Seleção Clonal)
# ---------------------------------------------------------------------------
def test_clonalg_receptors_are_feasible_binary_and_reproducible() -> None:
    """Repertório inicial / novos receptores: binários, viáveis e determinísticos por semente."""
    rec1 = generate_receptors(20, 30, np.random.default_rng(7))
    rec2 = generate_receptors(20, 30, np.random.default_rng(7))
    assert rec1.shape == (20, 30)
    assert np.all(np.isin(rec1, [0, 1]))
    assert np.all(rec1.sum(axis=1) >= 1)
    assert np.array_equal(rec1, rec2)

    # D = 1: metade dos sorteios produziria o vetor nulo, que deve ser reparado
    tiny = generate_receptors(50, 1, np.random.default_rng(0))
    assert np.all(tiny == 1)
    assert generate_receptors(0, 30, np.random.default_rng(0)).shape == (0, 30)


def test_clonalg_rank_by_affinity_is_descending_and_stable() -> None:
    order = rank_by_affinity([0.5, 0.9, 0.7, 0.9, -1.0])
    assert order.tolist() == [1, 3, 2, 0, 4]  # empate 0.9: mantém a ordem do repertório


def test_clonalg_clone_counts_proportional_to_ranking() -> None:
    """n_c(r) = max(1, round(beta * N / r)): mais clones para anticorpos mais afins."""
    counts = clone_counts(n_select=10, pop_size=20, clone_factor=0.5)
    assert counts.tolist() == [10, 5, 3, 3, 2, 2, 1, 1, 1, 1]
    assert np.all(np.diff(counts) <= 0)
    assert np.all(counts >= 1)
    assert clone_counts(1, 20, 0.5).tolist() == [10]
    assert clone_counts(4, 2, 0.1).tolist() == [1, 1, 1, 1]  # ao menos 1 clone por selecionado
    with pytest.raises(ValueError):
        clone_counts(0, 20, 0.5)
    with pytest.raises(ValueError):
        clone_counts(5, 20, 0.0)


def test_clonalg_hypermutation_rates_inversely_proportional_to_affinity() -> None:
    rates = hypermutation_rates(n_select=10, p_min=0.05, p_max=0.30)
    assert np.isclose(rates[0], 0.05) and np.isclose(rates[-1], 0.30)
    assert np.all(np.diff(rates) > 0)  # ranking pior (menor afinidade) -> taxa maior
    np.testing.assert_allclose(np.diff(rates), (0.30 - 0.05) / 9)
    assert hypermutation_rates(1, 0.05, 0.30).tolist() == [0.05]
    with pytest.raises(ValueError):
        hypermutation_rates(5, 0.4, 0.2)
    with pytest.raises(ValueError):
        hypermutation_rates(5, -0.1, 0.2)


def test_clonalg_hypermutate_flips_bits_and_repairs() -> None:
    rng = np.random.default_rng(42)
    parent = np.zeros(30, dtype=np.int64)
    parent[[0, 5, 9]] = 1

    # Taxa 0 com ensure_change: exatamente 1 bit invertido
    child = hypermutate(parent, 0.0, rng)
    assert int(np.sum(child != parent)) == 1
    assert np.array_equal(hypermutate(parent, 0.0, rng, ensure_change=False), parent)

    # Taxa 1: inverte todos os bits; vetor só de uns vira nulo e é reparado (viável)
    repaired = hypermutate(np.ones(30, dtype=np.int64), 1.0, rng)
    assert check_feasibility(repaired) == (True, 0)
    assert int(repaired.sum()) == 1

    # Número médio de bits invertidos cresce com a taxa (menor afinidade -> mais perturbação)
    low = np.mean([np.sum(hypermutate(parent, 1 / 30, rng) != parent) for _ in range(400)])
    high = np.mean([np.sum(hypermutate(parent, 0.20, rng) != parent) for _ in range(400)])
    assert 1.0 <= low < 2.0
    assert 5.0 <= high <= 7.0
    with pytest.raises(ValueError):
        hypermutate(parent, 1.5, rng)


def test_clonalg_parameter_validation() -> None:
    with pytest.raises(ValueError):
        CLONALG(pop_size=1)
    with pytest.raises(ValueError):
        CLONALG(pop_size=10, n_select=11)
    with pytest.raises(ValueError):
        CLONALG(pop_size=10, n_replace=10)  # o melhor anticorpo precisa ser preservado
    with pytest.raises(ValueError):
        CLONALG(p_min=0.5, p_max=0.2)
    with pytest.raises(ValueError):
        CLONALG(clone_factor=0.0)
    with pytest.raises(ValueError):
        CLONALG(max_evaluations=0)


@pytest.mark.parametrize("budget", [7, 57, 100])
def test_clonalg_strict_budget_monotonic_and_reproducible(
    controlled_problem: FeatureSelectionProblem, budget: int
) -> None:
    """Orçamento exato B (inclusive B < N e parada no meio de uma geração) e reprodutibilidade."""
    kwargs = dict(pop_size=10, n_select=5, clone_factor=0.5, n_replace=2, max_evaluations=budget, seed=42)
    res1 = run_clonalg(problem=controlled_problem, **kwargs)
    res2 = run_clonalg(problem=controlled_problem, **kwargs)

    assert res1.n_evaluations == budget
    assert controlled_problem.n_evaluations == budget
    assert len(res1.convergence_history) == budget
    assert len(res1.f1_history) == budget
    assert res1.is_feasible is True and res1.n_violations == 0
    assert res1.feasibility_rate == 1.0
    assert np.all(np.diff(res1.convergence_history) >= -1e-12)
    assert np.isclose(res1.convergence_history[-1], res1.best_fitness)

    assert np.array_equal(res1.best_solution, res2.best_solution)
    assert np.allclose(res1.convergence_history, res2.convergence_history)
    assert res1.generation_history == res2.generation_history


def test_clonalg_generation_accounting(controlled_problem: FeatureSelectionProblem) -> None:
    """Cada geração completa gasta sum(n_c) clones + d receptores; o total fecha com B."""
    budget = 150
    res = run_clonalg(problem=controlled_problem, pop_size=10, n_select=5, clone_factor=0.5,
                      n_replace=2, max_evaluations=budget, seed=3)
    per_gen = int(clone_counts(5, 10, 0.5).sum())  # 5 + 3 + 2 + 1 + 1 = 12
    hist = res.generation_history
    assert per_gen == 12

    assert hist[0]["generation"] == 0 and hist[0]["n_receptors_evaluated"] == 10
    for entry in hist[1:-1]:
        assert entry["n_clones_evaluated"] == per_gen
        assert entry["n_receptors_evaluated"] == 2
    total = sum(e["n_clones_evaluated"] + e["n_receptors_evaluated"] for e in hist)
    assert total == budget == hist[-1]["n_evaluations"]
    assert res.n_generations == len(hist) - 1
    best_curve = [e["best_fitness"] for e in hist]
    assert np.all(np.diff(best_curve) >= -1e-12)


def test_clonalg_finds_informative_features(controlled_problem: FeatureSelectionProblem) -> None:
    """Na instância controlada (2 atributos informativos + 6 ruídos) o CLONALG descarta o ruído."""
    res = run_clonalg(problem=controlled_problem, pop_size=10, n_select=5, n_replace=2,
                      max_evaluations=120, seed=42)
    all_features = controlled_problem.evaluate(np.ones(8, dtype=np.int64))
    assert res.best_fitness > all_features.fitness
    assert set(res.best_selected_indices) <= {0, 1}
    assert res.best_f1_cv >= 0.99


def test_clonalg_on_uci_breast_cancer_matches_ga_interface() -> None:
    """Executa o CLONALG na base UCI e verifica a mesma interface de resultado do AG."""
    problem = FeatureSelectionProblem(seed=42, max_evaluations=80)
    result = CLONALG(max_evaluations=80, seed=42).run(problem=problem)
    ga_result = run_genetic_algorithm(problem=problem, pop_size=20, max_evaluations=80, seed=42)

    assert set(ga_result.keys()) <= set(result.keys())
    assert set(ga_result.generation_history[0]) <= set(result.generation_history[0])
    assert result.method == "CLONALG"
    assert result.n_evaluations == 80
    assert result.is_feasible is True
    assert 1 <= result.best_n_features <= 30
    assert len(result.best_selected_features) == result.best_n_features
    assert 0.94 <= result.best_f1_cv <= 1.0
    # Afinidade na mesma escala de f(x): fitness = F1-CV - alpha * |S| / D
    assert np.isclose(result.best_fitness, result.best_f1_cv - 0.05 * result.best_n_features / 30)
    assert result.hyperparameters["clones_per_rank"] == [10, 5, 3, 3, 2, 2, 1, 1, 1, 1]
    assert np.isclose(result.hyperparameters["p_min"], 1 / 30)


# ---------------------------------------------------------------------------
# PSO Binário (BPSO) — Inteligência de Enxame com função de transferência sigmoide
# ---------------------------------------------------------------------------
def test_bpso_sigmoid_transfer_function() -> None:
    """S(v) = 1 / (1 + e^-v): S(0) = 0.5, simétrica, crescente e sem overflow."""
    v = np.linspace(-6.0, 6.0, 25)
    s = sigmoid(v)
    assert np.isclose(sigmoid(np.array([0.0]))[0], 0.5)
    np.testing.assert_allclose(s, 1.0 / (1.0 + np.exp(-v)))
    np.testing.assert_allclose(sigmoid(-v), 1.0 - s)
    assert np.all(np.diff(s) > 0)
    # v_max = 4 limita a probabilidade de ativação a [0.018, 0.982]
    assert np.isclose(sigmoid(np.array([4.0]))[0], 0.98201, atol=1e-5)
    with np.errstate(over="raise"):
        extreme = sigmoid(np.array([-1e4, 1e4]))
    assert extreme[0] == pytest.approx(0.0) and extreme[1] == pytest.approx(1.0)


def test_bpso_swarm_initialization_is_feasible_bounded_and_reproducible() -> None:
    pos1, vel1 = initialize_swarm(20, 30, 4.0, np.random.default_rng(7))
    pos2, vel2 = initialize_swarm(20, 30, 4.0, np.random.default_rng(7))
    assert pos1.shape == vel1.shape == (20, 30)
    assert pos1.dtype == np.int64 and vel1.dtype == np.float64
    assert np.all(np.isin(pos1, [0, 1]))
    assert np.all(pos1.sum(axis=1) >= 1)
    assert np.all(np.abs(vel1) <= 4.0)
    assert vel1.min() < 0 < vel1.max()  # velocidades contínuas nos dois sentidos
    assert np.array_equal(pos1, pos2) and np.array_equal(vel1, vel2)

    tiny, _ = initialize_swarm(50, 1, 4.0, np.random.default_rng(0))  # D = 1 exige reparo
    assert np.all(tiny == 1)
    with pytest.raises(ValueError):
        initialize_swarm(5, 30, 0.0, np.random.default_rng(0))


def test_bpso_velocity_update_and_clamping() -> None:
    rng = np.random.default_rng(42)
    d = 30
    ones, zeros = np.ones(d, dtype=np.int64), np.zeros(d, dtype=np.int64)

    # Sem atração (c1 = c2 = 0) resta apenas o termo de inércia w * v
    v = np.linspace(-2.0, 2.0, d)
    np.testing.assert_allclose(update_velocity(v, zeros, ones, ones, 0.5, 0.0, 0.0, 4.0, rng), 0.5 * v)
    # x = p_best = g_best: termos cognitivo e social se anulam
    np.testing.assert_allclose(update_velocity(v, ones, ones, ones, 0.7, 2.0, 2.0, 4.0, rng), 0.7 * v)

    # p_best = g_best = 1 e x = 0: a velocidade cresce em direção a ativar todos os bits
    up = update_velocity(np.zeros(d), zeros, ones, ones, 1.0, 2.0, 2.0, 4.0, rng)
    assert np.all(up > 0) and np.all(up <= 4.0)
    down = update_velocity(np.zeros(d), ones, zeros, zeros, 1.0, 2.0, 2.0, 4.0, rng)
    assert np.all(down < 0) and np.all(down >= -4.0)

    # Componentes individual e social separadas: p_best puxa para 1, g_best para 0
    pb, gb = ones.copy(), zeros.copy()
    only_cog = update_velocity(np.zeros(d), np.full(d, 0), pb, gb, 1.0, 2.0, 0.0, 4.0, rng)
    assert np.all(only_cog >= 0)

    # Clamping em [-v_max, v_max]
    huge = update_velocity(np.full(d, 100.0), zeros, ones, ones, 1.0, 2.0, 2.0, 4.0, rng)
    assert np.all(huge == 4.0)
    np.testing.assert_allclose(clamp_velocity(np.array([-9.0, -1.0, 0.5, 7.0]), 4.0), [-4.0, -1.0, 0.5, 4.0])
    with pytest.raises(ValueError):
        clamp_velocity(np.zeros(3), 0.0)


def test_bpso_sigmoid_sampling_rule_and_repair() -> None:
    """x_d = 1 se u_d < S(v_d): frequência empírica de ativação ≈ S(v) e reparo do vetor nulo."""
    rng = np.random.default_rng(0)
    d = 30
    assert np.all(sample_position(np.full(d, 50.0), rng) == 1)
    nulled = sample_position(np.full(d, -50.0), rng)  # todos os bits em 0 → repair ativa 1
    assert check_feasibility(nulled) == (True, 0)
    assert int(nulled.sum()) == 1

    v = np.array([-4.0, -1.0, 0.0, 1.0, 4.0])
    draws = np.array([sample_position(v, rng) for _ in range(20000)])
    np.testing.assert_allclose(draws.mean(axis=0), sigmoid(v), atol=0.015)


def test_bpso_inertia_schedule_and_planned_iterations() -> None:
    w = inertia_schedule(6, 0.9, 0.4)
    assert np.isclose(w[0], 0.9) and np.isclose(w[-1], 0.4)
    np.testing.assert_allclose(np.diff(w), -0.1)
    assert inertia_schedule(5, 1.0, 1.0).tolist() == [1.0] * 5
    assert inertia_schedule(1, 0.9, 0.4).tolist() == [0.9]
    assert inertia_schedule(0, 0.9, 0.4).size == 0
    with pytest.raises(ValueError):
        inertia_schedule(5, 0.4, 0.9)

    assert planned_iterations(1000, 20) == 49  # 20 + 49 * 20 = 1000 avaliações
    assert planned_iterations(57, 10) == 5  # 10 + 4 * 10 + 7 (última iteração parcial)
    assert planned_iterations(7, 20) == 0  # orçamento menor que o enxame


def test_bpso_parameter_validation() -> None:
    with pytest.raises(ValueError):
        BinaryPSO(swarm_size=1)
    with pytest.raises(ValueError):
        BinaryPSO(w_max=0.4, w_min=0.9)
    with pytest.raises(ValueError):
        BinaryPSO(c1=-1.0)
    with pytest.raises(ValueError):
        BinaryPSO(c1=0.0, c2=0.0)
    with pytest.raises(ValueError):
        BinaryPSO(v_max=0.0)
    with pytest.raises(ValueError):
        BinaryPSO(max_evaluations=0)


@pytest.mark.parametrize("budget", [7, 57, 100])
def test_bpso_strict_budget_monotonic_and_reproducible(
    controlled_problem: FeatureSelectionProblem, budget: int
) -> None:
    """Orçamento exato B (inclusive B < N e parada no meio de uma iteração) e reprodutibilidade."""
    kwargs = dict(swarm_size=10, max_evaluations=budget, seed=42)
    res1 = run_bpso(problem=controlled_problem, **kwargs)
    res2 = run_bpso(problem=controlled_problem, **kwargs)

    assert res1.n_evaluations == budget
    assert controlled_problem.n_evaluations == budget
    assert len(res1.convergence_history) == budget
    assert len(res1.f1_history) == budget
    assert res1.is_feasible is True and res1.n_violations == 0
    assert res1.feasibility_rate == 1.0
    assert np.all(np.diff(res1.convergence_history) >= -1e-12)
    assert np.isclose(res1.convergence_history[-1], res1.best_fitness)

    assert np.array_equal(res1.best_solution, res2.best_solution)
    assert np.allclose(res1.convergence_history, res2.convergence_history)
    assert res1.generation_history == res2.generation_history


def test_bpso_iteration_accounting_and_inertia(controlled_problem: FeatureSelectionProblem) -> None:
    """Cada iteração completa avalia as N partículas; a inércia segue o cronograma linear."""
    budget, n = 57, 10
    res = run_bpso(problem=controlled_problem, swarm_size=n, w_max=0.9, w_min=0.4,
                   max_evaluations=budget, seed=3)
    hist = res.generation_history

    assert hist[0]["generation"] == 0 and hist[0]["n_particles_evaluated"] == n
    assert hist[0]["inertia"] is None
    assert [e["n_particles_evaluated"] for e in hist[1:]] == [10, 10, 10, 10, 7]
    assert sum(e["n_particles_evaluated"] for e in hist) == budget == hist[-1]["n_evaluations"]
    assert res.n_generations == len(hist) - 1 == res.hyperparameters["n_iterations_planned"]
    np.testing.assert_allclose([e["inertia"] for e in hist[1:]], inertia_schedule(5, 0.9, 0.4))
    for entry in hist:
        assert entry["mean_abs_velocity"] <= 4.0
        assert 0.0 <= entry["mean_activation_prob"] <= 1.0
        assert 0.0 <= entry["diversity"] <= 1.0
    assert np.all(np.diff([e["best_fitness"] for e in hist]) >= -1e-12)


def test_bpso_converges_and_finds_informative_features(controlled_problem: FeatureSelectionProblem) -> None:
    """Na instância controlada o enxame converge para os 2 atributos informativos."""
    res = run_bpso(problem=controlled_problem, swarm_size=10, max_evaluations=200, seed=42)
    all_features = controlled_problem.evaluate(np.ones(8, dtype=np.int64))
    assert res.best_fitness > all_features.fitness
    assert set(res.best_selected_indices) <= {0, 1}
    assert res.best_f1_cv >= 0.99
    # Com w = 1 as velocidades saturam e a diversidade em torno de g_best diminui
    hist = res.generation_history
    assert hist[-1]["diversity"] < hist[0]["diversity"]
    assert hist[-1]["mean_abs_velocity"] > hist[0]["mean_abs_velocity"]


def test_bpso_on_uci_breast_cancer_matches_ga_and_clonalg_interface() -> None:
    """Executa o BPSO na base UCI e verifica a mesma interface de resultado do AG e do CLONALG."""
    problem = FeatureSelectionProblem(seed=42, max_evaluations=80)
    result = BinaryPSO(max_evaluations=80, seed=42).run(problem=problem)
    ga_result = run_genetic_algorithm(problem=problem, pop_size=20, max_evaluations=80, seed=42)
    clonalg_result = run_clonalg(problem=problem, max_evaluations=80, seed=42)

    for other in (ga_result, clonalg_result):
        assert set(other.keys()) == set(result.keys())
    assert set(ga_result.generation_history[0]) <= set(result.generation_history[0])
    assert result.method == "BPSO"
    assert result.n_evaluations == 80
    assert result.n_generations == 3  # 20 iniciais + 3 iterações de 20
    assert result.is_feasible is True
    assert 1 <= result.best_n_features <= 30
    assert len(result.best_selected_features) == result.best_n_features
    assert 0.94 <= result.best_f1_cv <= 1.0
    assert np.isclose(result.best_fitness, result.best_f1_cv - 0.05 * result.best_n_features / 30)
    hp = result.hyperparameters
    assert (hp["swarm_size"], hp["c1"], hp["c2"], hp["v_max"]) == (20, 2.0, 2.0, 4.0)
    assert hp["w_max"] == hp["w_min"] == 1.0
    assert hp["transfer_function"] == "sigmoid"
