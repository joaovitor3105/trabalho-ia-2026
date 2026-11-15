"""Testes automatizados para a formulação e avaliador único do Problema 13 (Parte 2).

Atende aos critérios mínimos de validação da Seção 8 e do Apêndice B do edital:
1. Solução sabidamente viável (x = 1^D e subconjuntos válidos);
2. Solução inválida (vetor nulo x = 0^D) e verificação explícita de violações;
3. Mecanismo de reparo (`repair(x)`) e preservação de soluções já viáveis;
4. Pequena instância controlada verificável;
5. Controle estrito do orçamento de avaliações (`n_evaluations`) e reprodutibilidade por semente.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.optimization.problem import (
    DEFAULT_ALPHA,
    PROBLEM_NAME,
    PROBLEM_NUMBER,
    BudgetExceededError,
    FeatureSelectionProblem,
    check_feasibility,
    decode,
    evaluate,
    evaluate_all_features_baseline,
    random_search_baseline,
    repair,
)


@pytest.fixture(scope="module")
def uci_problem() -> FeatureSelectionProblem:
    """Instância oficial do Problema 13 sobre a base UCI Breast Cancer Wisconsin (D = 30)."""
    return FeatureSelectionProblem(seed=42, max_evaluations=1000)


def test_problem_official_metadata(uci_problem: FeatureSelectionProblem) -> None:
    """Garante que o número e o nome oficial do Problema 13 na lista de 50 temas estão corretos."""
    assert uci_problem.problem_number == 13
    assert PROBLEM_NUMBER == 13
    assert "13." in PROBLEM_NAME
    assert "Seleção de features" in uci_problem.problem_name
    assert uci_problem.n_features == 30
    assert uci_problem.X_train.shape == (455, 30)
    assert uci_problem.X_test is not None and uci_problem.X_test.shape == (114, 30)


def test_decode_various_representations() -> None:
    """Testa a decodificação inequívoca para máscara binária {0, 1}^D."""
    # Lista binária
    mask_list = decode([1, 0, 1, 0, 1], n_features=5)
    assert np.array_equal(mask_list, np.array([1, 0, 1, 0, 1], dtype=np.int64))

    # Vetor booleano
    mask_bool = decode(np.array([True, False, False, True]), n_features=4)
    assert np.array_equal(mask_bool, np.array([1, 0, 0, 1], dtype=np.int64))

    # Vetor de probabilidades contínuas (ex.: saída da sigmoide)
    mask_prob = decode(np.array([0.85, 0.12, 0.50, 0.49]), n_features=4, threshold=0.5)
    assert np.array_equal(mask_prob, np.array([1, 0, 1, 0], dtype=np.int64))

    # Erro para dimensão incorreta ou valor inteiro fora de {0, 1}
    with pytest.raises(ValueError):
        decode([1, 0, 1], n_features=5)
    with pytest.raises(ValueError):
        decode([1, 2, 0], n_features=3)


def test_known_feasible_solution_all_features(uci_problem: FeatureSelectionProblem) -> None:
    """Testa uma solução sabidamente viável: todas as 30 features selecionadas (x = 1^30)."""
    uci_problem.reset_counter()
    all_ones = np.ones(uci_problem.n_features, dtype=np.int64)

    res = uci_problem.evaluate(all_ones)

    assert res.is_feasible is True
    assert res.n_violations == 0
    assert res.n_features == 30
    assert np.isclose(res.feature_ratio, 1.0)
    assert 0.90 <= res.f1_cv <= 1.0
    expected_fitness = res.f1_cv - DEFAULT_ALPHA * 1.0
    assert np.isclose(res.fitness, expected_fitness, atol=1e-12)
    assert uci_problem.n_evaluations == 1


def test_invalid_zero_solution_and_violations(uci_problem: FeatureSelectionProblem) -> None:
    """Testa a solução sabidamente inválida (vetor nulo x = 0^30) sem reparo prévio."""
    uci_problem.reset_counter()
    all_zeros = np.zeros(uci_problem.n_features, dtype=np.int64)

    is_feasible, n_violations = check_feasibility(all_zeros)
    assert is_feasible is False
    assert n_violations == 1

    res = uci_problem.evaluate(all_zeros)
    assert res.is_feasible is False
    assert res.n_violations == 1
    assert res.n_features == 0
    assert res.f1_cv == 0.0
    assert res.fitness == -1.0
    assert uci_problem.n_infeasible_evaluations == 1


def test_repair_operator_restores_feasibility_and_reproducibility() -> None:
    """Verifica que `repair(x)` recupera a viabilidade do vetor nulo de forma reprodutível."""
    zero_vec = np.zeros(30, dtype=np.int64)

    repaired_a = repair(zero_vec, seed=101)
    repaired_b = repair(zero_vec, seed=101)

    assert int(np.sum(repaired_a)) == 1
    assert check_feasibility(repaired_a) == (True, 0)
    assert np.array_equal(repaired_a, repaired_b)

    # Uma solução já viável não deve ser alterada pelo repair
    valid_vec = np.zeros(30, dtype=np.int64)
    valid_vec[[2, 7, 21]] = 1
    repaired_valid = repair(valid_vec, seed=101)
    assert np.array_equal(repaired_valid, valid_vec)


def test_small_controlled_instance() -> None:
    """Valida o avaliador em uma pequena instância sintética controlada (D = 6).

    Os 2 primeiros atributos separam perfeitamente as classes, enquanto os outros 4 são ruído.
    A máscara que seleciona apenas os 2 atributos informativos deve obter fitness superior
    (maior F1-CV e menor penalização de cardinalidade) do que a máscara com todos os 6.
    """
    rng = np.random.default_rng(42)
    n_samples = 120
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2), dtype=np.int64)

    # Atributos 0 e 1 fortemente discriminativos; atributos 2..5 puro ruído gaussiano
    informative = np.column_stack(
        [
            y * 4.0 + rng.normal(0.0, 0.3, size=n_samples),
            y * -4.0 + rng.normal(0.0, 0.3, size=n_samples),
        ]
    )
    noise = rng.normal(0.0, 5.0, size=(n_samples, 4))
    X_small = np.hstack([informative, noise])

    small_problem = FeatureSelectionProblem(
        X_train=X_small,
        y_train=y,
        alpha=0.05,
        cv_splits=5,
        seed=42,
    )

    res_optimal = small_problem.evaluate([1, 1, 0, 0, 0, 0])
    res_all = small_problem.evaluate([1, 1, 1, 1, 1, 1])
    res_noise_only = small_problem.evaluate([0, 0, 1, 1, 1, 1])

    assert res_optimal.is_feasible is True
    assert res_optimal.n_features == 2
    assert res_optimal.f1_cv >= 0.98
    assert res_optimal.fitness > res_all.fitness
    assert res_optimal.fitness > res_noise_only.fitness


def test_budget_counter_and_strict_enforcement() -> None:
    """Testa o contador de avaliações e o bloqueio quando `strict_budget=True`."""
    problem = FeatureSelectionProblem(seed=42, max_evaluations=3, strict_budget=True)

    mask = np.ones(problem.n_features, dtype=np.int64)
    for expected_count in range(1, 4):
        res = problem.evaluate(mask)
        assert problem.n_evaluations == expected_count
        assert res.evaluation_id == expected_count

    assert problem.budget_exhausted is True
    assert problem.remaining_evaluations == 0

    with pytest.raises(BudgetExceededError):
        problem.evaluate(mask)


def test_baselines_and_seed_reproducibility() -> None:
    """Testa os baselines (todas as features e busca aleatória) e a reprodutibilidade por seed."""
    problem = FeatureSelectionProblem(seed=42, max_evaluations=25)
    base_all = evaluate_all_features_baseline(problem)
    assert base_all.n_features == 30
    assert base_all.is_feasible is True

    run1 = random_search_baseline(problem, max_evaluations=20, seed=42)
    run2 = random_search_baseline(problem, max_evaluations=20, seed=42)

    assert run1["n_evaluations"] == 20
    assert run1["feasibility_rate"] == 1.0
    assert len(run1["convergence_history"]) == 20
    assert np.isclose(run1["best_fitness"], run2["best_fitness"], atol=1e-12)
    assert np.array_equal(run1["best_solution"], run2["best_solution"])

    # Testa também a função utilitária de módulo `evaluate()` e `evaluate_on_test()`
    single_eval = evaluate(run1["best_solution"], problem=problem)
    assert np.isclose(single_eval.fitness, run1["best_fitness"], atol=1e-12)

    test_metrics = problem.evaluate_on_test(run1["best_solution"])
    assert 0.0 <= test_metrics["test_f1_macro"] <= 1.0
    assert test_metrics["n_features"] == run1["best_n_features"]
