"""Protocolo experimental comparativo da Parte 2 (Computação Natural / Meta-heurísticas).

Executa o protocolo experimental comparativo obrigatório sobre o Problema 13 (Seleção de Features
na base Breast Cancer Wisconsin do UCI Machine Learning Repository):

- 10 execuções independentes por algoritmo com sementes registradas:
    seeds = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]
- Orçamento estrito e idêntico de avaliações da função objetivo:
    B = 1.000 avaliações de evaluate() para AG, PSO Binário (BPSO), CLONALG e Busca Aleatória.
- Referência determinística:
    Modelo baseline com todas as D = 30 features (x = 1^D).
- Avaliação final de generalização:
    O conjunto de teste final (retido) é avaliado exclusivamente após a otimização sobre a melhor
    máscara de atributos encontrada por cada método/semente.
- Tabelas comparativas completas em results/tables/:
    * p2_comparativo_resumo.csv / .md (melhor, média, desvio, mediana, IQR, F1-CV, nº features, viabilidade, tempo, avaliações)
    * p2_execucoes_detalhadas.csv (todas as 10 seeds de cada método)
    * p2_teste_final_melhores.csv / .md (desempenho no teste final das melhores soluções)
    * p2_testes_estatisticos.csv / .md (Wilcoxon signed-rank pareado e Kruskal-Wallis)
- Figuras de alta resolução em results/figures/:
    * p2_convergencia_comparativa.png (média ± desvio-padrão ao longo de 1..1.000 avaliações)
    * p2_convergencia_f1.png (evolução do F1-CV)
    * p2_boxplots_fitness_features.png (boxplots de fitness e número de features)
    * p2_tradeoff_f1_features.png (trade-off entre F1 e dimensionalidade)
    * p2_frequencia_atributos.png (frequência de seleção de cada uma das 30 features)

Execução::
    python -m src.optimization.experiment       # ou make part2
"""

from __future__ import annotations

import concurrent.futures
import multiprocessing as mp
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

from src.optimization.genetic import run_genetic_algorithm
from src.optimization.immune import run_clonalg
from src.optimization.problem import (
    DEFAULT_ALPHA,
    DEFAULT_BUDGET,
    DEFAULT_CV_SPLITS,
    DEFAULT_SEED,
    FeatureSelectionProblem,
    evaluate_all_features_baseline,
    random_search_baseline,
)
from src.optimization.swarm import run_bpso

matplotlib.use("Agg")

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
TABLES_DIR: Path = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR: Path = PROJECT_ROOT / "results" / "figures"

# 10 sementes independentes registradas (Seção 5 do edital)
DEFAULT_SEEDS: List[int] = [42, 101, 202, 303, 404, 505, 606, 707, 808, 909]

METHOD_KEYS: List[str] = ["ga", "bpso", "clonalg", "random_search"]
METHOD_LABELS: Dict[str, str] = {
    "ga": "Algoritmo Genético (AG)",
    "bpso": "PSO Binário (BPSO)",
    "clonalg": "CLONALG",
    "random_search": "Busca Aleatória (Random Search)",
    "all_features": "Todas as Features (Baseline)",
}
METHOD_SHORT_LABELS: Dict[str, str] = {
    "ga": "AG",
    "bpso": "BPSO",
    "clonalg": "CLONALG",
    "random_search": "Busca Aleatória",
    "all_features": "Todas as Features",
}
METHOD_COLORS: Dict[str, str] = {
    "ga": "#1f77b4",          # Azul
    "bpso": "#2ca02c",        # Verde
    "clonalg": "#d62728",     # Vermelho
    "random_search": "#ff7f0e", # Laranja
    "all_features": "#7f7f7f",  # Cinza
}


@dataclass
class SingleRunResult:
    """Resultado estruturado de uma única execução de um otimizador."""

    method: str
    method_label: str
    seed: int
    best_fitness: float
    best_f1_cv: float
    best_penalty: float
    best_n_features: int
    best_feature_ratio: float
    is_feasible: bool
    n_violations: int
    feasibility_rate: float
    n_evaluations: int
    elapsed_time: float
    best_solution: List[int]
    best_selected_indices: List[int]
    best_selected_features: List[str]
    convergence_history: List[float]
    f1_history: List[float]
    test_metrics: Dict[str, Any]

    def to_dict(self) -> Dict[str, Any]:
        """Converte para dicionário plano para exportação tabular."""
        row = {
            "method": self.method,
            "method_label": self.method_label,
            "seed": self.seed,
            "best_fitness": self.best_fitness,
            "best_f1_cv": self.best_f1_cv,
            "best_penalty": self.best_penalty,
            "best_n_features": self.best_n_features,
            "best_feature_ratio": self.best_feature_ratio,
            "is_feasible": self.is_feasible,
            "n_violations": self.n_violations,
            "feasibility_rate": self.feasibility_rate,
            "n_evaluations": self.n_evaluations,
            "elapsed_time": self.elapsed_time,
            "selected_features_count": len(self.best_selected_features),
            "selected_features": "; ".join(self.best_selected_features),
        }
        for k, v in self.test_metrics.items():
            if k not in ("selected_indices", "selected_features"):
                row[f"test_{k}" if not k.startswith("test_") else k] = v
        return row


@dataclass
class ComparativeExperimentResult:
    """Resultado consolidado do protocolo experimental comparativo da Parte 2."""

    seeds: List[int]
    budget: int
    runs: List[SingleRunResult]
    all_features_baseline: Dict[str, Any]
    feature_names: List[str]
    summary_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    detailed_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    test_comparison_table: pd.DataFrame = field(default_factory=pd.DataFrame)
    statistical_tests_table: pd.DataFrame = field(default_factory=pd.DataFrame)

    def get_runs_by_method(self, method: str) -> List[SingleRunResult]:
        return [r for r in self.runs if r.method == method]


def _execute_run(args: Tuple[str, int, int, float, int]) -> SingleRunResult:
    """Função de trabalho para execução independente de uma run (compatível com multiprocessing)."""
    method, seed, budget, alpha, cv_splits = args
    problem = FeatureSelectionProblem(alpha=alpha, cv_splits=cv_splits, seed=seed, max_evaluations=budget)

    if method == "ga":
        raw = run_genetic_algorithm(problem=problem, max_evaluations=budget, seed=seed)
    elif method == "bpso":
        raw = run_bpso(problem=problem, max_evaluations=budget, seed=seed)
    elif method == "clonalg":
        raw = run_clonalg(problem=problem, max_evaluations=budget, seed=seed)
    elif method == "random_search":
        raw = random_search_baseline(problem=problem, max_evaluations=budget, seed=seed)
    else:
        raise ValueError(f"Método desconhecido: {method}")

    best_solution = list(raw["best_solution"])
    test_metrics = problem.evaluate_on_test(best_solution)

    penalty = raw.get("best_penalty", alpha * (raw["best_n_features"] / len(best_solution)))

    return SingleRunResult(
        method=method,
        method_label=METHOD_LABELS.get(method, method),
        seed=seed,
        best_fitness=float(raw["best_fitness"]),
        best_f1_cv=float(raw["best_f1_cv"]),
        best_penalty=float(penalty),
        best_n_features=int(raw["best_n_features"]),
        best_feature_ratio=float(raw["best_feature_ratio"]),
        is_feasible=bool(raw.get("is_feasible", True)),
        n_violations=int(raw.get("n_violations", 0)),
        feasibility_rate=float(raw.get("feasibility_rate", 1.0)),
        n_evaluations=int(raw["n_evaluations"]),
        elapsed_time=float(raw["elapsed_time"]),
        best_solution=[int(b) for b in best_solution],
        best_selected_indices=[int(idx) for idx in raw["best_selected_indices"]],
        best_selected_features=list(raw["best_selected_features"]),
        convergence_history=[float(v) for v in raw["convergence_history"]],
        f1_history=[float(v) for v in raw.get("f1_history", [])],
        test_metrics=test_metrics,
    )


def run_comparative_experiment(
    seeds: Sequence[int] = DEFAULT_SEEDS,
    budget: int = DEFAULT_BUDGET,
    alpha: float = DEFAULT_ALPHA,
    cv_splits: int = DEFAULT_CV_SPLITS,
    methods: Sequence[str] = METHOD_KEYS,
    n_jobs: Optional[int] = -1,
) -> ComparativeExperimentResult:
    """Executa o protocolo experimental comparativo com todas as sementes e métodos.

    Args:
        seeds: Lista de sementes independentes (padrão: 10 sementes oficiais).
        budget: Orçamento fixo de avaliações da função objetivo (padrão: 1.000).
        alpha: Fator de penalização de cardinalidade (padrão: 0.05).
        cv_splits: Folds de validação cruzada no treino (padrão: 5).
        methods: Métodos a executar (ga, bpso, clonalg, random_search).
        n_jobs: Número de processos paralelos (-1 usa todos os cores disponíveis).

    Returns:
        ComparativeExperimentResult contendo todas as execuções, baseline e tabelas.
    """
    seeds_list = list(seeds)
    methods_list = list(methods)

    # 1. Baseline com Todas as Features (determinístico, 1 avaliação)
    base_problem = FeatureSelectionProblem(alpha=alpha, cv_splits=cv_splits, seed=DEFAULT_SEED)
    raw_all = evaluate_all_features_baseline(base_problem)
    test_all = base_problem.evaluate_on_test(raw_all["solution"])
    all_features_baseline = {**raw_all, **test_all, "method": "all_features", "method_label": METHOD_LABELS["all_features"]}

    feature_names = list(base_problem.feature_names)

    # Monta a lista de tarefas
    tasks = [(m, s, budget, alpha, cv_splits) for m in methods_list for s in seeds_list]
    total_tasks = len(tasks)

    print(f"Iniciando protocolo experimental: {len(methods_list)} métodos × {len(seeds_list)} sementes "
          f"({total_tasks} execuções, B = {budget} avaliações cada)...")

    runs: List[SingleRunResult] = []

    if n_jobs == 1 or total_tasks == 1:
        for i, task in enumerate(tasks, start=1):
            t0 = time.perf_counter()
            res = _execute_run(task)
            dt = time.perf_counter() - t0
            runs.append(res)
            print(f"  [{i}/{total_tasks}] {res.method_label} (seed={res.seed}): "
                  f"fitness={res.best_fitness:.4f}, F1-CV={res.best_f1_cv:.4f}, "
                  f"features={res.best_n_features}/30, tempo={dt:.1f}s")
    else:
        max_workers = None if n_jobs is None or n_jobs < 0 else n_jobs
        ctx = mp.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers, mp_context=ctx) as executor:
            future_to_task = {executor.submit(_execute_run, task): task for task in tasks}
            done_count = 0
            for future in concurrent.futures.as_completed(future_to_task):
                done_count += 1
                res = future.result()
                runs.append(res)
                print(f"  [{done_count}/{total_tasks}] {res.method_label} (seed={res.seed}): "
                      f"fitness={res.best_fitness:.4f}, F1-CV={res.best_f1_cv:.4f}, "
                      f"features={res.best_n_features}/30, tempo={res.elapsed_time:.1f}s")

    # Ordena as runs de forma determinística por método e semente
    runs.sort(key=lambda r: (methods_list.index(r.method) if r.method in methods_list else 99, r.seed))

    experiment_res = ComparativeExperimentResult(
        seeds=seeds_list,
        budget=budget,
        runs=runs,
        all_features_baseline=all_features_baseline,
        feature_names=feature_names,
    )

    # Gera DataFrames analíticos
    experiment_res.detailed_table = build_detailed_runs_table(runs)
    experiment_res.summary_table = build_summary_table(runs, all_features_baseline)
    experiment_res.test_comparison_table = build_test_comparison_table(runs, all_features_baseline, feature_names)
    experiment_res.statistical_tests_table = build_statistical_tests_table(runs)

    return experiment_res


def _to_markdown(df: pd.DataFrame) -> str:
    """Converte um DataFrame em tabela Markdown sem depender do tabulate."""
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join(":---" if i == 0 else "---:" for i in range(df.shape[1])) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body]) + "\n"


def build_detailed_runs_table(runs: List[SingleRunResult]) -> pd.DataFrame:
    """Gera tabela completa com os dados individuais de cada uma das execuções."""
    rows = [r.to_dict() for r in runs]
    return pd.DataFrame(rows)


def build_summary_table(
    runs: List[SingleRunResult],
    all_features_baseline: Dict[str, Any],
) -> pd.DataFrame:
    """Gera tabela comparativa consolidada (Seção 5 do edital e critérios de aceite da Issue #8).

    Contém:
    - Melhor valor (máximo)
    - Média ± Desvio-Padrão
    - Mediana
    - Intervalo Interquartil (IQR = Q3 - Q1)
    - F1-CV Bruto Médio ± Desvio-Padrão
    - Nº Médio de Features Selecionadas ± Desvio-Padrão
    - Taxa de Soluções Viáveis (%)
    - Tempo Médio de Execução (s) ± Desvio-Padrão
    - Nº de Avaliações da Função Objetivo
    - F1-Macro no Teste Final (Média ± Desvio-Padrão e Melhor Solução)
    """
    summary_rows: List[Dict[str, Any]] = []

    # Agrupa por método
    methods_present = list(dict.fromkeys(r.method for r in runs))

    for m in methods_present:
        m_runs = [r for r in runs if r.method == m]
        fits = np.array([r.best_fitness for r in m_runs])
        f1s = np.array([r.best_f1_cv for r in m_runs])
        feats = np.array([r.best_n_features for r in m_runs])
        feas = np.array([r.feasibility_rate * 100.0 for r in m_runs])
        times = np.array([r.elapsed_time for r in m_runs])
        evals = np.array([r.n_evaluations for r in m_runs])
        test_f1s = np.array([r.test_metrics.get("test_f1_macro", np.nan) for r in m_runs])
        test_accs = np.array([r.test_metrics.get("test_accuracy", np.nan) for r in m_runs])

        # Melhor run
        best_run = max(m_runs, key=lambda r: r.best_fitness)

        q75, q25 = np.percentile(fits, [75, 25])
        iqr_val = float(q75 - q25)

        summary_rows.append({
            "metodo": METHOD_LABELS.get(m, m),
            "melhor_fitness": float(np.max(fits)),
            "fitness_medio": float(np.mean(fits)),
            "fitness_std": float(np.std(fits, ddof=1) if len(fits) > 1 else 0.0),
            "fitness_mediana": float(np.median(fits)),
            "fitness_iqr": iqr_val,
            "f1_cv_medio": float(np.mean(f1s)),
            "f1_cv_std": float(np.std(f1s, ddof=1) if len(f1s) > 1 else 0.0),
            "n_features_medio": float(np.mean(feats)),
            "n_features_std": float(np.std(feats, ddof=1) if len(feats) > 1 else 0.0),
            "taxa_features_media_pct": float(np.mean(feats) / 30.0 * 100.0),
            "taxa_solucoes_viaveis_pct": float(np.mean(feas)),
            "tempo_execucao_s_medio": float(np.mean(times)),
            "tempo_execucao_s_std": float(np.std(times, ddof=1) if len(times) > 1 else 0.0),
            "n_avaliacoes": int(np.mean(evals)),
            "test_f1_macro_medio": float(np.mean(test_f1s)),
            "test_f1_macro_std": float(np.std(test_f1s, ddof=1) if len(test_f1s) > 1 else 0.0),
            "melhor_test_f1_macro": float(best_run.test_metrics.get("test_f1_macro", np.nan)),
            "melhor_test_accuracy": float(best_run.test_metrics.get("test_accuracy", np.nan)),
        })

    # Adiciona a linha de baseline com todas as features
    summary_rows.append({
        "metodo": METHOD_LABELS["all_features"],
        "melhor_fitness": float(all_features_baseline["fitness"]),
        "fitness_medio": float(all_features_baseline["fitness"]),
        "fitness_std": 0.0,
        "fitness_mediana": float(all_features_baseline["fitness"]),
        "fitness_iqr": 0.0,
        "f1_cv_medio": float(all_features_baseline["f1_cv"]),
        "f1_cv_std": 0.0,
        "n_features_medio": 30.0,
        "n_features_std": 0.0,
        "taxa_features_media_pct": 100.0,
        "taxa_solucoes_viaveis_pct": 100.0,
        "tempo_execucao_s_medio": 0.0,
        "tempo_execucao_s_std": 0.0,
        "n_avaliacoes": 1,
        "test_f1_macro_medio": float(all_features_baseline.get("test_f1_macro", np.nan)),
        "test_f1_macro_std": 0.0,
        "melhor_test_f1_macro": float(all_features_baseline.get("test_f1_macro", np.nan)),
        "melhor_test_accuracy": float(all_features_baseline.get("test_accuracy", np.nan)),
    })

    return pd.DataFrame(summary_rows)


def build_test_comparison_table(
    runs: List[SingleRunResult],
    all_features_baseline: Dict[str, Any],
    feature_names: List[str],
) -> pd.DataFrame:
    """Compara o melhor indivíduo absoluto de cada método no conjunto de teste final."""
    methods_present = list(dict.fromkeys(r.method for r in runs))
    rows: List[Dict[str, Any]] = []

    for m in methods_present:
        m_runs = [r for r in runs if r.method == m]
        best_run = max(m_runs, key=lambda r: r.best_fitness)
        rows.append({
            "metodo": METHOD_LABELS.get(m, m),
            "seed_melhor": best_run.seed,
            "fitness_cv": best_run.best_fitness,
            "f1_cv": best_run.best_f1_cv,
            "n_features": best_run.best_n_features,
            "reducao_features_pct": (1.0 - best_run.best_n_features / len(feature_names)) * 100.0,
            "test_f1_macro": best_run.test_metrics.get("test_f1_macro", np.nan),
            "test_accuracy": best_run.test_metrics.get("test_accuracy", np.nan),
            "test_precision_macro": best_run.test_metrics.get("test_precision_macro", np.nan),
            "test_recall_macro": best_run.test_metrics.get("test_recall_macro", np.nan),
            "test_roc_auc": best_run.test_metrics.get("test_roc_auc", np.nan),
            "features_selecionadas": "; ".join(best_run.best_selected_features),
        })

    # Baseline todas as features
    rows.append({
        "metodo": METHOD_LABELS["all_features"],
        "seed_melhor": 42,
        "fitness_cv": all_features_baseline["fitness"],
        "f1_cv": all_features_baseline["f1_cv"],
        "n_features": 30,
        "reducao_features_pct": 0.0,
        "test_f1_macro": all_features_baseline.get("test_f1_macro", np.nan),
        "test_accuracy": all_features_baseline.get("test_accuracy", np.nan),
        "test_precision_macro": all_features_baseline.get("test_precision_macro", np.nan),
        "test_recall_macro": all_features_baseline.get("test_recall_macro", np.nan),
        "test_roc_auc": all_features_baseline.get("test_roc_auc", np.nan),
        "features_selecionadas": "Todas as 30 features",
    })

    return pd.DataFrame(rows)


def build_statistical_tests_table(runs: List[SingleRunResult]) -> pd.DataFrame:
    """Executa testes de hipótese estatística pareados (Wilcoxon) e globais (Kruskal-Wallis).

    Comparações pareadas sobre as 10 sementes independentes:
    - AG vs. BPSO
    - AG vs. CLONALG
    - BPSO vs. CLONALG
    - Cada meta-heurística vs. Busca Aleatória
    """
    rows: List[Dict[str, Any]] = []

    methods = ["ga", "bpso", "clonalg", "random_search"]
    method_data: Dict[str, Dict[str, np.ndarray]] = {}

    for m in methods:
        m_runs = [r for r in runs if r.method == m]
        m_runs.sort(key=lambda r: r.seed)
        method_data[m] = {
            "fitness": np.array([r.best_fitness for r in m_runs]),
            "f1_cv": np.array([r.best_f1_cv for r in m_runs]),
            "features": np.array([r.best_n_features for r in m_runs]),
            "test_f1": np.array([r.test_metrics.get("test_f1_macro", 0.0) for r in m_runs]),
        }

    # Teste global não paramétrico de Kruskal-Wallis (Fitness entre todas as meta-heurísticas)
    all_fitness_groups = [method_data[m]["fitness"] for m in ["ga", "bpso", "clonalg"] if m in method_data]
    if len(all_fitness_groups) >= 2:
        try:
            stat_kw, p_kw = stats.kruskal(*all_fitness_groups)
            rows.append({
                "comparacao": "Kruskal-Wallis (AG vs BPSO vs CLONALG)",
                "metrica": "Fitness f(x)",
                "tipo_teste": "Kruskal-Wallis (H)",
                "estatistica": float(stat_kw),
                "p_valor": float(p_kw),
                "significativo_05": bool(p_kw < 0.05),
                "conclusao": "Diferença estatisticamente significante" if p_kw < 0.05 else "Sem diferença significante (p >= 0.05)",
            })
        except Exception as e:
            pass

    # Pares para o teste de Wilcoxon signed-rank
    pairs = [
        ("ga", "bpso"),
        ("ga", "clonalg"),
        ("bpso", "clonalg"),
        ("ga", "random_search"),
        ("bpso", "random_search"),
        ("clonalg", "random_search"),
    ]

    for m1, m2 in pairs:
        if m1 not in method_data or m2 not in method_data:
            continue
        d1 = method_data[m1]
        d2 = method_data[m2]

        label1 = METHOD_SHORT_LABELS.get(m1, m1)
        label2 = METHOD_SHORT_LABELS.get(m2, m2)

        for metric_name, key in [("Fitness f(x)", "fitness"), ("Nº Features", "features"), ("F1-CV Bruto", "f1_cv")]:
            v1 = d1[key]
            v2 = d2[key]
            diff = v1 - v2

            if np.all(diff == 0):
                w_stat, p_val = 0.0, 1.0
            else:
                try:
                    res_w = stats.wilcoxon(v1, v2, zero_method="wilcox")
                    w_stat = float(res_w.statistic)
                    p_val = float(res_w.pvalue)
                except Exception:
                    try:
                        res_w = stats.wilcoxon(v1, v2, zero_method="zsplit")
                        w_stat = float(res_w.statistic)
                        p_val = float(res_w.pvalue)
                    except Exception:
                        w_stat, p_val = float("nan"), float("nan")

            sig = bool(p_val < 0.05) if not np.isnan(p_val) else False
            mean_diff = float(np.mean(diff))

            if sig:
                concl = f"{label1} melhor que {label2}" if mean_diff > 0 else f"{label2} melhor que {label1}"
                if key == "features":
                    concl = f"{label1} selecionou menos atributos" if mean_diff < 0 else f"{label2} selecionou menos atributos"
            else:
                concl = "Sem diferença estatística significante (p >= 0.05)"

            rows.append({
                "comparacao": f"{label1} vs. {label2}",
                "metrica": metric_name,
                "tipo_teste": "Wilcoxon Signed-Rank (W)",
                "estatistica": w_stat,
                "p_valor": p_val,
                "significativo_05": sig,
                "conclusao": concl,
            })

    return pd.DataFrame(rows)


def plot_convergence_curves(
    runs: List[SingleRunResult],
    all_features_fitness: float,
    output_path: Path,
) -> Path:
    """Gera gráfico com as curvas de convergência média ± desvio-padrão ao longo de 1..1.000 avaliações."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9.5, 5.8), dpi=300)

    eval_grid = None
    methods = ["ga", "bpso", "clonalg", "random_search"]

    for m in methods:
        m_runs = [r for r in runs if r.method == m]
        if not m_runs:
            continue

        histories = np.array([r.convergence_history for r in m_runs])
        n_evals = histories.shape[1]
        x = np.arange(1, n_evals + 1)
        eval_grid = x

        mean_curve = np.mean(histories, axis=0)
        std_curve = np.std(histories, axis=0, ddof=1) if histories.shape[0] > 1 else np.zeros_like(mean_curve)

        color = METHOD_COLORS.get(m, "#333333")
        label = f"{METHOD_LABELS.get(m, m)} (final: {mean_curve[-1]:.4f} ± {std_curve[-1]:.4f})"

        plt.plot(x, mean_curve, label=label, color=color, linewidth=2.0)
        plt.fill_between(x, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.15)

    if eval_grid is not None:
        plt.axhline(
            y=all_features_fitness,
            color=METHOD_COLORS["all_features"],
            linestyle="--",
            linewidth=1.8,
            label=f"{METHOD_LABELS['all_features']} ({all_features_fitness:.4f})",
        )

    plt.title("Curvas de Convergência da Função Objetivo f(x) — Problema 13 (Média ± Desvio)", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Avaliações da Função Objetivo (B = 1.000)", fontsize=11)
    plt.ylabel("Fitness f(x) = F1_macro,CV - 0.05 * (|x|_1 / 30)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    return output_path


def plot_f1_convergence(
    runs: List[SingleRunResult],
    all_features_f1: float,
    output_path: Path,
) -> Path:
    """Gera gráfico da evolução do F1-Macro CV ao longo das avaliações."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9.5, 5.8), dpi=300)

    methods = ["ga", "bpso", "clonalg", "random_search"]
    for m in methods:
        m_runs = [r for r in runs if r.method == m and r.f1_history]
        if not m_runs:
            continue

        histories = np.array([r.f1_history for r in m_runs])
        n_evals = histories.shape[1]
        x = np.arange(1, n_evals + 1)

        mean_curve = np.mean(histories, axis=0)
        std_curve = np.std(histories, axis=0, ddof=1) if histories.shape[0] > 1 else np.zeros_like(mean_curve)

        color = METHOD_COLORS.get(m, "#333333")
        label = f"{METHOD_LABELS.get(m, m)} ({mean_curve[-1]:.4f} ± {std_curve[-1]:.4f})"

        plt.plot(x, mean_curve, label=label, color=color, linewidth=2.0)
        plt.fill_between(x, mean_curve - std_curve, mean_curve + std_curve, color=color, alpha=0.15)

    plt.axhline(
        y=all_features_f1,
        color=METHOD_COLORS["all_features"],
        linestyle="--",
        linewidth=1.8,
        label=f"{METHOD_LABELS['all_features']} ({all_features_f1:.4f})",
    )

    plt.title("Evolução do F1-Macro na Validação Cruzada (CV) — Problema 13", fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Avaliações da Função Objetivo (B = 1.000)", fontsize=11)
    plt.ylabel("F1-Macro (5-fold Stratified CV)", fontsize=11)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower right", frameon=True, framealpha=0.9, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    return output_path


def plot_boxplots(
    runs: List[SingleRunResult],
    all_features_baseline: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Gera boxplots comparativos do Fitness final e do Número de Atributos Selecionados."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.5), dpi=300)

    methods = ["ga", "bpso", "clonalg", "random_search"]
    labels = [METHOD_SHORT_LABELS[m] for m in methods]
    palette = [METHOD_COLORS[m] for m in methods]

    # Prepara dados
    data_fit = [[r.best_fitness for r in runs if r.method == m] for m in methods]
    data_feat = [[r.best_n_features for r in runs if r.method == m] for m in methods]

    # Subplot 1: Fitness
    bp1 = ax1.boxplot(data_fit, tick_labels=labels, patch_artist=True, medianprops={"color": "black", "linewidth": 1.5})
    for patch, color in zip(bp1["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax1.axhline(all_features_baseline["fitness"], color=METHOD_COLORS["all_features"], linestyle="--", linewidth=1.5,
                label=f"Todas as Features ({all_features_baseline['fitness']:.4f})")
    ax1.set_title("Distribuição do Fitness f(x) (10 Execuções)", fontsize=11, fontweight="bold")
    ax1.set_ylabel("Fitness f(x)", fontsize=10)
    ax1.grid(True, linestyle=":", alpha=0.6)
    ax1.legend(loc="lower left", fontsize=9)

    # Subplot 2: Número de Features
    bp2 = ax2.boxplot(data_feat, tick_labels=labels, patch_artist=True, medianprops={"color": "black", "linewidth": 1.5})
    for patch, color in zip(bp2["boxes"], palette):
        patch.set_facecolor(color)
        patch.set_alpha(0.65)
    ax2.axhline(30, color=METHOD_COLORS["all_features"], linestyle="--", linewidth=1.5, label="Total de Atributos (30)")
    ax2.set_title("Distribuição do Nº de Atributos Selecionados", fontsize=11, fontweight="bold")
    ax2.set_ylabel("Atributos Selecionados (|x|_1)", fontsize=10)
    ax2.grid(True, linestyle=":", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=9)

    fig.suptitle("Comparação Estatística das 10 Execuções Independentes — Problema 13", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close()
    return output_path


def plot_tradeoff(
    runs: List[SingleRunResult],
    all_features_baseline: Dict[str, Any],
    output_path: Path,
) -> Path:
    """Gera gráfico de dispersão demonstrando o trade-off entre F1-Score e Dimensionalidade."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(9.0, 5.8), dpi=300)

    methods = ["ga", "bpso", "clonalg", "random_search"]

    for m in methods:
        m_runs = [r for r in runs if r.method == m]
        if not m_runs:
            continue
        feats = [r.best_n_features for r in m_runs]
        f1s = [r.best_f1_cv for r in m_runs]
        color = METHOD_COLORS.get(m, "#333333")
        label = METHOD_LABELS.get(m, m)

        plt.scatter(feats, f1s, color=color, alpha=0.8, s=80, edgecolors="k", linewidths=0.6, label=label)

    # Baseline todas as features
    plt.scatter([30], [all_features_baseline["f1_cv"]], color=METHOD_COLORS["all_features"],
                marker="*", s=220, edgecolors="k", linewidths=1.0, label=METHOD_LABELS["all_features"], zorder=5)

    plt.title("Trade-off: F1-Macro (CV) vs. Dimensionalidade (|x|_1)", fontsize=12, fontweight="bold", pad=12)
    plt.xlabel("Número de Atributos Selecionados (|x|_1)", fontsize=11)
    plt.ylabel("F1-Macro (5-fold Stratified CV)", fontsize=11)
    plt.xlim(0, 31)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(loc="lower left", frameon=True, framealpha=0.9, fontsize=9.5)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    return output_path


def plot_feature_frequencies(
    runs: List[SingleRunResult],
    feature_names: List[str],
    output_path: Path,
) -> Path:
    """Gera gráfico de barras com a frequência de seleção de cada uma das 30 features da base UCI."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    n_features = len(feature_names)

    methods = ["ga", "bpso", "clonalg"]
    freqs: Dict[str, np.ndarray] = {}

    for m in methods:
        m_runs = [r for r in runs if r.method == m]
        total = max(1, len(m_runs))
        counts = np.zeros(n_features, dtype=float)
        for r in m_runs:
            counts += np.array(r.best_solution, dtype=float)
        freqs[m] = (counts / total) * 100.0

    plt.figure(figsize=(14.0, 7.0), dpi=300)
    x = np.arange(n_features)
    width = 0.26

    for i, m in enumerate(methods):
        plt.bar(x + (i - 1) * width, freqs[m], width=width, label=METHOD_LABELS[m],
                color=METHOD_COLORS[m], alpha=0.85, edgecolor="black", linewidth=0.5)

    plt.title("Frequência de Seleção dos 30 Atributos nas 10 Execuções (AG vs. BPSO vs. CLONALG)",
              fontsize=13, fontweight="bold", pad=12)
    plt.xlabel("Atributos da Base Breast Cancer Wisconsin (Diagnostic)", fontsize=11)
    plt.ylabel("Frequência de Seleção (%)", fontsize=11)
    plt.xticks(x, feature_names, rotation=75, ha="right", fontsize=9)
    plt.ylim(0, 105)
    plt.grid(True, axis="y", linestyle=":", alpha=0.6)
    plt.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=10)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    return output_path


def _format_markdown_summary(summary_df: pd.DataFrame) -> str:
    """Formata a tabela de resumo comparativo para Markdown elegante."""
    formatted = summary_df.copy()
    display_df = pd.DataFrame()
    display_df["Método"] = formatted["metodo"]
    display_df["Melhor f(x)"] = formatted["melhor_fitness"].apply(lambda v: f"{v:.4f}")
    display_df["f(x) Médio ± DP"] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(formatted["fitness_medio"], formatted["fitness_std"])]
    display_df["Mediana"] = formatted["fitness_mediana"].apply(lambda v: f"{v:.4f}")
    display_df["IQR"] = formatted["fitness_iqr"].apply(lambda v: f"{v:.4f}")
    display_df["F1-CV Médio ± DP"] = [f"{m:.4f} ± {s:.4f}" for m, s in zip(formatted["f1_cv_medio"], formatted["f1_cv_std"])]
    display_df["Features Médias"] = [f"{m:.1f} ± {s:.1f} ({r:.1f}%)" for m, s, r in zip(
        formatted["n_features_medio"], formatted["n_features_std"], formatted["taxa_features_media_pct"])]
    display_df["Viáveis (%)"] = formatted["taxa_solucoes_viaveis_pct"].apply(lambda v: f"{v:.1f}%")
    display_df["Tempo (s)"] = [f"{m:.1f}s ± {s:.1f}s" for m, s in zip(formatted["tempo_execucao_s_medio"], formatted["tempo_execucao_s_std"])]
    display_df["Avaliações"] = formatted["n_avaliacoes"]
    display_df["F1 Teste (Melhor)"] = formatted["melhor_test_f1_macro"].apply(lambda v: f"{v:.4f}")
    display_df["Acurácia Teste"] = formatted["melhor_test_accuracy"].apply(lambda v: f"{v:.4f}")
    return _to_markdown(display_df)


def _format_markdown_test_comparison(test_df: pd.DataFrame) -> str:
    """Formata a tabela do teste final para Markdown."""
    formatted = test_df.copy()
    display_df = pd.DataFrame()
    display_df["Método"] = formatted["metodo"]
    display_df["Seed"] = formatted["seed_melhor"]
    display_df["f(x) CV"] = formatted["fitness_cv"].apply(lambda v: f"{v:.4f}")
    display_df["F1-CV"] = formatted["f1_cv"].apply(lambda v: f"{v:.4f}")
    display_df["Nº Features"] = [f"{n} ({r:.1f}% redução)" for n, r in zip(formatted["n_features"], formatted["reducao_features_pct"])]
    display_df["F1 Teste"] = formatted["test_f1_macro"].apply(lambda v: f"{v:.4f}")
    display_df["Acurácia Teste"] = formatted["test_accuracy"].apply(lambda v: f"{v:.4f}")
    display_df["Precisão Teste"] = formatted["test_precision_macro"].apply(lambda v: f"{v:.4f}")
    display_df["Revocação Teste"] = formatted["test_recall_macro"].apply(lambda v: f"{v:.4f}")
    display_df["ROC-AUC Teste"] = formatted["test_roc_auc"].apply(lambda v: f"{v:.4f}")
    return _to_markdown(display_df)


def save_experiment(
    result: ComparativeExperimentResult,
    tables_dir: Union[str, Path] = TABLES_DIR,
    figures_dir: Union[str, Path] = FIGURES_DIR,
    prefix: str = "p2",
) -> Dict[str, Path]:
    """Salva todas as tabelas (CSV/Markdown) e figuras geradas pelo protocolo experimental."""
    t_dir = Path(tables_dir)
    f_dir = Path(figures_dir)
    t_dir.mkdir(parents=True, exist_ok=True)
    f_dir.mkdir(parents=True, exist_ok=True)

    paths: Dict[str, Path] = {}

    # 1. Tabelas
    paths["detailed_csv"] = t_dir / f"{prefix}_execucoes_detalhadas.csv"
    result.detailed_table.to_csv(paths["detailed_csv"], index=False)

    paths["summary_csv"] = t_dir / f"{prefix}_comparativo_resumo.csv"
    paths["summary_md"] = t_dir / f"{prefix}_comparativo_resumo.md"
    result.summary_table.to_csv(paths["summary_csv"], index=False)
    paths["summary_md"].write_text(_format_markdown_summary(result.summary_table), encoding="utf-8")

    paths["test_csv"] = t_dir / f"{prefix}_teste_final_melhores.csv"
    paths["test_md"] = t_dir / f"{prefix}_teste_final_melhores.md"
    result.test_comparison_table.to_csv(paths["test_csv"], index=False)
    paths["test_md"].write_text(_format_markdown_test_comparison(result.test_comparison_table), encoding="utf-8")

    paths["stats_csv"] = t_dir / f"{prefix}_testes_estatisticos.csv"
    paths["stats_md"] = t_dir / f"{prefix}_testes_estatisticos.md"
    result.statistical_tests_table.to_csv(paths["stats_csv"], index=False)
    paths["stats_md"].write_text(_to_markdown(result.statistical_tests_table), encoding="utf-8")

    # 2. Figuras
    all_fit = result.all_features_baseline["fitness"]
    all_f1 = result.all_features_baseline["f1_cv"]

    paths["fig_convergencia"] = plot_convergence_curves(result.runs, all_fit, f_dir / f"{prefix}_convergencia_comparativa.png")
    paths["fig_f1"] = plot_f1_convergence(result.runs, all_f1, f_dir / f"{prefix}_convergencia_f1.png")
    paths["fig_boxplots"] = plot_boxplots(result.runs, result.all_features_baseline, f_dir / f"{prefix}_boxplots_fitness_features.png")
    paths["fig_tradeoff"] = plot_tradeoff(result.runs, result.all_features_baseline, f_dir / f"{prefix}_tradeoff_f1_features.png")
    paths["fig_features"] = plot_feature_frequencies(result.runs, result.feature_names, f_dir / f"{prefix}_frequencia_atributos.png")

    return paths


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main(
    seeds: Sequence[int] = DEFAULT_SEEDS,
    budget: int = DEFAULT_BUDGET,
    tables_dir: Union[str, Path] = TABLES_DIR,
    figures_dir: Union[str, Path] = FIGURES_DIR,
    n_jobs: Optional[int] = -1,
) -> ComparativeExperimentResult:
    """Função principal executada via `python -m src.optimization.experiment` ou `make part2`."""
    print("=== Parte 2 — Computação Natural (Meta-heurísticas no Problema 13) ===")
    print(f"Orçamento comum: B = {budget} avaliações da função objetivo por execução")
    print(f"Sementes: {list(seeds)}")
    print(f"Métodos: Algoritmo Genético (AG), PSO Binário (BPSO), CLONALG e Busca Aleatória\n")

    t_start = time.perf_counter()
    result = run_comparative_experiment(seeds=seeds, budget=budget, n_jobs=n_jobs)
    total_time = time.perf_counter() - t_start

    paths = save_experiment(result, tables_dir=tables_dir, figures_dir=figures_dir)

    print("\n" + "=" * 80)
    print("RESUMO COMPARATIVO DAS 10 EXECUÇÕES (MÉDIA ± DESVIO-PADRÃO, MEDIANA, IQR)")
    print("=" * 80)
    print(_format_markdown_summary(result.summary_table))

    print("\n" + "=" * 80)
    print("DESEMPENHO DO MELHOR SUBCONJUNTO NO CONJUNTO DE TESTE FINAL (GENERALIZAÇÃO)")
    print("=" * 80)
    print(_format_markdown_test_comparison(result.test_comparison_table))

    print("\n" + "=" * 80)
    print("TESTES ESTATÍSTICOS DE HIPÓTESE (WILCOXON SIGNED-RANK E KRUSKAL-WALLIS)")
    print("=" * 80)
    print(_to_markdown(result.statistical_tests_table))

    print(f"\nTempo total do experimento: {total_time:.2f}s")
    print("Arquivos gerados com sucesso:")
    for key, path in paths.items():
        print(f"  - {_relative(path)}")

    return result


if __name__ == "__main__":
    main()
