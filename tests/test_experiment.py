"""Testes do protocolo experimental comparativo da Parte 2 (Issue #8)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.optimization.experiment import (
    DEFAULT_SEEDS,
    METHOD_KEYS,
    METHOD_LABELS,
    ComparativeExperimentResult,
    SingleRunResult,
    build_detailed_runs_table,
    build_statistical_tests_table,
    build_summary_table,
    build_test_comparison_table,
    plot_boxplots,
    plot_convergence_curves,
    plot_f1_convergence,
    plot_feature_frequencies,
    plot_tradeoff,
    run_comparative_experiment,
    save_experiment,
)
from src.optimization.problem import FeatureSelectionProblem, evaluate_all_features_baseline


@pytest.fixture(scope="module")
def quick_experiment() -> ComparativeExperimentResult:
    """Executa um experimento rápido (orçamento pequeno = 20, 2 seeds) para testes unitários."""
    seeds = [42, 101]
    budget = 20
    methods = ["ga", "bpso", "clonalg", "random_search"]
    return run_comparative_experiment(seeds=seeds, budget=budget, methods=methods, n_jobs=2)


def test_quick_experiment_structure_and_types(quick_experiment: ComparativeExperimentResult) -> None:
    """Verifica se o resultado do experimento contém todas as execuções e tipos corretos."""
    assert len(quick_experiment.seeds) == 2
    assert quick_experiment.budget == 20
    # 4 métodos x 2 seeds = 8 execuções
    assert len(quick_experiment.runs) == 8

    for run in quick_experiment.runs:
        assert isinstance(run, SingleRunResult)
        assert run.method in ["ga", "bpso", "clonalg", "random_search"]
        assert run.seed in [42, 101]
        assert 0.0 <= run.best_fitness <= 1.0
        assert 0.0 <= run.best_f1_cv <= 1.0
        assert 1 <= run.best_n_features <= 30
        assert run.is_feasible is True
        assert run.feasibility_rate == 1.0
        assert run.n_evaluations == 20
        assert len(run.convergence_history) == 20
        assert len(run.best_solution) == 30
        assert all(b in (0, 1) for b in run.best_solution)
        assert sum(run.best_solution) == run.best_n_features
        # Métricas de teste
        assert "test_f1_macro" in run.test_metrics
        assert "test_accuracy" in run.test_metrics
        assert 0.0 <= run.test_metrics["test_f1_macro"] <= 1.0


def test_summary_table_columns_and_criteria(quick_experiment: ComparativeExperimentResult) -> None:
    """Verifica os critérios de aceite da Issue #8 na tabela de resumo comparativo."""
    summary = quick_experiment.summary_table
    assert not summary.empty

    # Verifica colunas obrigatórias da rubrica e Issue #8
    required_cols = [
        "metodo",
        "melhor_fitness",
        "fitness_medio",
        "fitness_std",
        "fitness_mediana",
        "fitness_iqr",
        "f1_cv_medio",
        "n_features_medio",
        "taxa_solucoes_viaveis_pct",
        "tempo_execucao_s_medio",
        "n_avaliacoes",
        "test_f1_macro_medio",
        "melhor_test_f1_macro",
    ]
    for col in required_cols:
        assert col in summary.columns, f"Coluna obrigatória ausente: {col}"

    # Deve conter 4 métodos estocásticos + 1 linha de baseline (Todas as Features)
    assert len(summary) == 5
    baseline_row = summary[summary["metodo"] == METHOD_LABELS["all_features"]]
    assert not baseline_row.empty
    assert baseline_row.iloc[0]["n_features_medio"] == 30.0
    assert baseline_row.iloc[0]["n_avaliacoes"] == 1


def test_statistical_tests_structure(quick_experiment: ComparativeExperimentResult) -> None:
    """Verifica a geração dos testes de hipótese (Wilcoxon e Kruskal-Wallis)."""
    stats_df = quick_experiment.statistical_tests_table
    assert not stats_df.empty

    cols = ["comparacao", "metrica", "tipo_teste", "estatistica", "p_valor", "significativo_05", "conclusao"]
    for c in cols:
        assert c in stats_df.columns

    # Deve conter comparações de fitness, features e F1
    metrics = set(stats_df["metrica"].unique())
    assert "Fitness f(x)" in metrics
    assert "Nº Features" in metrics


def test_test_comparison_table_structure(quick_experiment: ComparativeExperimentResult) -> None:
    """Verifica a tabela comparativa do conjunto de teste final."""
    test_df = quick_experiment.test_comparison_table
    assert not test_df.empty

    cols = [
        "metodo",
        "seed_melhor",
        "fitness_cv",
        "f1_cv",
        "n_features",
        "reducao_features_pct",
        "test_f1_macro",
        "test_accuracy",
        "test_precision_macro",
        "test_recall_macro",
        "test_roc_auc",
        "features_selecionadas",
    ]
    for c in cols:
        assert c in test_df.columns

    # 4 métodos estocásticos + baseline
    assert len(test_df) == 5


def test_save_experiment_artifacts(tmp_path: Path, quick_experiment: ComparativeExperimentResult) -> None:
    """Verifica se todas as tabelas (CSV/MD) e figuras (PNG) são salvas corretamente."""
    tables_dir = tmp_path / "tables"
    figures_dir = tmp_path / "figures"

    saved = save_experiment(quick_experiment, tables_dir=tables_dir, figures_dir=figures_dir, prefix="test_p2")

    # Verifica se os arquivos foram criados e não estão vazios
    expected_files = [
        tables_dir / "test_p2_execucoes_detalhadas.csv",
        tables_dir / "test_p2_comparativo_resumo.csv",
        tables_dir / "test_p2_comparativo_resumo.md",
        tables_dir / "test_p2_teste_final_melhores.csv",
        tables_dir / "test_p2_teste_final_melhores.md",
        tables_dir / "test_p2_testes_estatisticos.csv",
        tables_dir / "test_p2_testes_estatisticos.md",
        figures_dir / "test_p2_convergencia_comparativa.png",
        figures_dir / "test_p2_convergencia_f1.png",
        figures_dir / "test_p2_boxplots_fitness_features.png",
        figures_dir / "test_p2_tradeoff_f1_features.png",
        figures_dir / "test_p2_frequencia_atributos.png",
    ]

    for fpath in expected_files:
        assert fpath.exists(), f"Arquivo não encontrado: {fpath}"
        assert fpath.stat().st_size > 0, f"Arquivo está vazio: {fpath}"
