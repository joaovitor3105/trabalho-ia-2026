"""Implementação do zero do Sistema Imunológico Artificial — Seleção Clonal (CLONALG).

Problema 13 (Apêndice A):
    "13. Seleção de features em um dataset usando uma string binária para indicar atributos."

Adaptação do CLONALG (de Castro & Von Zuben, 2002) à otimização de máscaras binárias,
consumindo o avaliador único de ``src/optimization/problem.py``:

- **Repertório de anticorpos:** ``N`` cadeias binárias ``x ∈ {0, 1}^D`` (``D = 30``), todas
  viáveis (``repair(x)`` garante ``sum(x) >= 1``).
- **Afinidade:** é a própria função objetivo ``f(x) = F1_macro,CV - alpha * |S(x)| / D``
  (maximização). Os resultados são reportados na mesma escala de ``f(x)``.
- **Seleção:** a cada geração os ``n1`` anticorpos de maior afinidade são selecionados
  (``rank = 1`` é o mais afim; empates mantêm a ordem atual do repertório).
- **Clonagem proporcional ao ranking:** o anticorpo de ranking ``r`` gera
  ``n_c(r) = max(1, round(beta * N / r))`` clones (regra clássica do CLONALG).
- **Hipermutação somática inversamente proporcional à afinidade:** cada bit de um clone do
  anticorpo de ranking ``r`` é invertido com probabilidade
  ``p_mut(r) = p_min + (p_max - p_min) * (r - 1) / (n1 - 1)``, de modo que os anticorpos mais
  afins sofrem perturbações pequenas (busca local) e os menos afins, perturbações maiores
  (exploração). Se nenhum bit for sorteado, um bit aleatório é invertido, evitando gastar
  avaliações do orçamento com clones idênticos ao anticorpo de origem. Em seguida aplica-se
  ``repair(x)``.
- **Re-seleção:** cada anticorpo selecionado é substituído pelo seu melhor clone se este
  tiver afinidade estritamente maior (o melhor anticorpo nunca é perdido).
- **Diversificação (edição de receptores):** os ``d`` anticorpos de menor afinidade são
  substituídos por novos receptores aleatórios viáveis.
- **Orçamento estrito:** toda chamada a ``evaluate()`` (repertório inicial, clones e novos
  receptores) é contabilizada; a execução para exatamente em ``B = max_evaluations``.

Justificativa dos parâmetros padrão (``B = 1.000``):
    ``N = 20``, ``n1 = 10``, ``beta = 0.5`` → 30 clones por geração (10, 5, 3, 3, 2, 2, 1, 1,
    1, 1) + ``d = 4`` receptores (20% do repertório) = 34 avaliações por geração; descontadas
    as 20 do repertório inicial, são ~29 gerações completas dentro do orçamento. ``p_min = 1/D`` (≈ 1 bit por clone no melhor anticorpo,
    a mesma taxa de mutação do AG) e ``p_max = 0.20`` (≈ 6 bits no 10º anticorpo).
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

from src.optimization.problem import (
    DEFAULT_BUDGET,
    DEFAULT_SEED,
    EvaluationResult,
    FeatureSelectionProblem,
    repair,
)

DEFAULT_POP_SIZE: int = 20
DEFAULT_N_SELECT: int = 10
DEFAULT_CLONE_FACTOR: float = 0.5
DEFAULT_P_MAX: float = 0.20
DEFAULT_N_REPLACE: int = 4

RepairFn = Callable[[np.ndarray, np.random.Generator], np.ndarray]


# ---------------------------------------------------------------------------
# Operadores do CLONALG
# ---------------------------------------------------------------------------
def generate_receptors(
    n_receptors: int,
    n_features: int,
    rng: np.random.Generator,
    repair_fn: Optional[RepairFn] = None,
) -> np.ndarray:
    """Gera ``n_receptors`` anticorpos binários aleatórios viáveis (bits ~ Bernoulli(0.5)).

    Usado tanto na inicialização do repertório quanto na edição de receptores.

    Returns
    -------
    np.ndarray de shape (n_receptors, n_features) e dtype int64
    """
    if n_receptors < 0:
        raise ValueError("n_receptors deve ser >= 0.")
    if n_features < 1:
        raise ValueError("n_features deve ser >= 1.")

    receptors = rng.integers(0, 2, size=(n_receptors, n_features), dtype=np.int64)
    for i in range(n_receptors):
        receptors[i] = repair_fn(receptors[i], rng) if repair_fn is not None else repair(receptors[i], rng=rng)
    return receptors


def rank_by_affinity(affinities: Sequence[float]) -> np.ndarray:
    """Índices em ordem decrescente de afinidade (posição 0 = ranking 1).

    A ordenação é estável: em caso de empate prevalece a ordem atual do repertório.
    """
    aff = np.asarray(affinities, dtype=np.float64)
    return np.argsort(-aff, kind="stable")


def clone_counts(n_select: int, pop_size: int, clone_factor: float = DEFAULT_CLONE_FACTOR) -> np.ndarray:
    """Número de clones por ranking: ``n_c(r) = max(1, round(beta * N / r))``, ``r = 1..n1``.

    O arredondamento é "meio para cima" (``floor(x + 0.5)``), evitando o arredondamento
    bancário do NumPy. A sequência é não crescente no ranking (clonagem proporcional à
    afinidade).
    """
    if n_select < 1:
        raise ValueError("n_select deve ser >= 1.")
    if pop_size < 1:
        raise ValueError("pop_size deve ser >= 1.")
    if clone_factor <= 0:
        raise ValueError("clone_factor (beta) deve ser > 0.")
    ranks = np.arange(1, n_select + 1, dtype=np.float64)
    return np.maximum(1, np.floor(clone_factor * pop_size / ranks + 0.5)).astype(np.int64)


def hypermutation_rates(n_select: int, p_min: float, p_max: float) -> np.ndarray:
    """Taxa de inversão por bit para cada ranking (linear de ``p_min`` a ``p_max``).

    ``p_mut(r) = p_min + (p_max - p_min) * (r - 1) / (n1 - 1)``: inversamente proporcional à
    afinidade (o ranking 1, mais afim, recebe ``p_min``; o ranking ``n1`` recebe ``p_max``).
    """
    if n_select < 1:
        raise ValueError("n_select deve ser >= 1.")
    if not 0.0 <= p_min <= p_max <= 1.0:
        raise ValueError(f"Exige-se 0 <= p_min <= p_max <= 1; recebido p_min={p_min}, p_max={p_max}.")
    if n_select == 1:
        return np.array([p_min], dtype=np.float64)
    return p_min + (p_max - p_min) * np.arange(n_select, dtype=np.float64) / (n_select - 1)


def hypermutate(
    antibody: np.ndarray,
    rate: float,
    rng: np.random.Generator,
    repair_fn: Optional[RepairFn] = None,
    ensure_change: bool = True,
) -> np.ndarray:
    """Hipermutação somática: inverte cada bit com probabilidade ``rate`` e repara o clone.

    Com ``ensure_change=True``, se nenhum bit for sorteado, um bit aleatório é invertido para
    que o clone difira do anticorpo de origem (antes do reparo).
    """
    if not 0.0 <= rate <= 1.0:
        raise ValueError(f"A taxa de hipermutação deve estar em [0, 1]; recebido {rate}.")

    clone = np.asarray(antibody, dtype=np.int64).copy()
    flip_mask = rng.random(size=clone.size) < rate
    if ensure_change and not flip_mask.any():
        flip_mask[int(rng.integers(0, clone.size))] = True
    clone[flip_mask] = 1 - clone[flip_mask]
    return repair_fn(clone, rng) if repair_fn is not None else repair(clone, rng=rng)


# ---------------------------------------------------------------------------
# Algoritmo
# ---------------------------------------------------------------------------
class CLONALG:
    """Algoritmo de Seleção Clonal (CLONALG) implementado do zero para o Problema 13.

    Attributes
    ----------
    pop_size : int
        Tamanho do repertório de anticorpos (N).
    n_select : int
        Número de anticorpos de maior afinidade selecionados para clonagem (n1).
    clone_factor : float
        Fator multiplicativo de clonagem (beta).
    p_min, p_max : float
        Taxas mínima (ranking 1) e máxima (ranking n1) de inversão por bit. ``p_min=None``
        usa ``1 / D``.
    n_replace : int
        Número de anticorpos de menor afinidade substituídos por receptores aleatórios (d).
    max_evaluations : int
        Orçamento máximo de avaliações da função objetivo (B).
    seed : int
        Semente do gerador pseudoaleatório (``np.random.default_rng(seed)``).
    """

    def __init__(
        self,
        pop_size: int = DEFAULT_POP_SIZE,
        n_select: int = DEFAULT_N_SELECT,
        clone_factor: float = DEFAULT_CLONE_FACTOR,
        p_min: Optional[float] = None,
        p_max: float = DEFAULT_P_MAX,
        n_replace: int = DEFAULT_N_REPLACE,
        max_evaluations: int = DEFAULT_BUDGET,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if pop_size < 2:
            raise ValueError("pop_size deve ser >= 2.")
        if not 1 <= n_select <= pop_size:
            raise ValueError("n_select deve estar entre 1 e pop_size.")
        if clone_factor <= 0:
            raise ValueError("clone_factor deve ser > 0.")
        if not 0 <= n_replace <= pop_size - 1:
            raise ValueError("n_replace deve estar entre 0 e pop_size - 1 (o melhor anticorpo é preservado).")
        if p_min is not None and not 0.0 <= p_min <= 1.0:
            raise ValueError("p_min deve estar em [0, 1].")
        if not 0.0 <= p_max <= 1.0:
            raise ValueError("p_max deve estar em [0, 1].")
        if p_min is not None and p_min > p_max:
            raise ValueError("p_min deve ser <= p_max.")
        if max_evaluations < 1:
            raise ValueError("max_evaluations deve ser >= 1.")

        self.pop_size = int(pop_size)
        self.n_select = int(n_select)
        self.clone_factor = float(clone_factor)
        self.p_min = float(p_min) if p_min is not None else None
        self.p_max = float(p_max)
        self.n_replace = int(n_replace)
        self.max_evaluations = int(max_evaluations)
        self.seed = int(seed)

    def run(self, problem: Optional[FeatureSelectionProblem] = None) -> EvaluationResult:
        """Executa o CLONALG respeitando estritamente o orçamento ``max_evaluations``.

        Parameters
        ----------
        problem : FeatureSelectionProblem, optional
            Instância do avaliador único do Problema 13. Se omitida, instancia a base oficial.

        Returns
        -------
        EvaluationResult
            Mesmos campos retornados pelo AG (melhor solução, métricas, viabilidade, número de
            avaliações, tempo, ``convergence_history`` por avaliação e ``generation_history``).
        """
        active_problem = (
            problem
            if problem is not None
            else FeatureSelectionProblem(max_evaluations=self.max_evaluations, seed=self.seed)
        )
        active_problem.reset_counter()
        active_problem.max_evaluations = self.max_evaluations

        n_features = active_problem.n_features
        p_min = self.p_min if self.p_min is not None else float(1.0 / n_features)
        if p_min > self.p_max:
            raise ValueError(f"p_min = {p_min:.4f} (1/D) excede p_max = {self.p_max:.4f}.")
        counts = clone_counts(self.n_select, self.pop_size, self.clone_factor)
        rates = hypermutation_rates(self.n_select, p_min, self.p_max)

        rng = np.random.default_rng(self.seed)
        start_time = time.perf_counter()

        def repair_cb(sol: np.ndarray, gen: np.random.Generator) -> np.ndarray:
            return active_problem.repair(sol, rng=gen)

        best_result: Optional[EvaluationResult] = None
        convergence_history: List[float] = []
        f1_history: List[float] = []
        generation_history: List[Dict[str, Any]] = []

        def budget_left() -> bool:
            return active_problem.n_evaluations < self.max_evaluations

        def evaluate(candidate: np.ndarray) -> EvaluationResult:
            nonlocal best_result
            res = active_problem.evaluate(candidate)
            if best_result is None or res.fitness > best_result.fitness:
                best_result = res
            convergence_history.append(float(best_result.fitness))
            f1_history.append(float(best_result.f1_cv))
            return res

        def log_generation(generation: int, repertoire: List[EvaluationResult], n_clones: int, n_new: int) -> None:
            assert best_result is not None
            affinities = np.array([r.fitness for r in repertoire], dtype=np.float64)
            generation_history.append(
                {
                    "generation": generation,
                    "n_evaluations": int(active_problem.n_evaluations),
                    "best_fitness": float(best_result.fitness),
                    "mean_fitness": float(np.mean(affinities)),
                    "std_fitness": float(np.std(affinities)),
                    "best_f1_cv": float(best_result.f1_cv),
                    "best_n_features": int(best_result.n_features),
                    "n_clones_evaluated": int(n_clones),
                    "n_receptors_evaluated": int(n_new),
                }
            )

        # 1. Repertório inicial de anticorpos viáveis
        initial = generate_receptors(self.pop_size, n_features, rng, repair_fn=repair_cb)
        repertoire: List[EvaluationResult] = []
        for antibody in initial:
            if not budget_left():
                break
            repertoire.append(evaluate(antibody))
        log_generation(0, repertoire, n_clones=0, n_new=len(repertoire))

        # 2. Ciclo: seleção -> clonagem -> hipermutação -> re-seleção -> edição de receptores
        generation = 0
        while budget_left():
            generation += 1
            order = rank_by_affinity([r.fitness for r in repertoire])
            n_sel = min(self.n_select, len(order))
            n_clones_gen = 0

            for rank_pos in range(n_sel):
                if not budget_left():
                    break
                idx = int(order[rank_pos])
                parent = repertoire[idx]
                best_clone: Optional[EvaluationResult] = None
                for _ in range(int(counts[rank_pos])):
                    if not budget_left():
                        break
                    clone = hypermutate(parent.solution, float(rates[rank_pos]), rng, repair_fn=repair_cb)
                    res = evaluate(clone)
                    n_clones_gen += 1
                    if best_clone is None or res.fitness > best_clone.fitness:
                        best_clone = res
                # Re-seleção: o clone só substitui o anticorpo se for estritamente melhor
                if best_clone is not None and best_clone.fitness > parent.fitness:
                    repertoire[idx] = best_clone

            # Edição de receptores: substitui os d anticorpos de menor afinidade
            n_new_gen = 0
            n_replace = min(self.n_replace, len(repertoire) - 1)
            if n_replace > 0 and budget_left():
                order = rank_by_affinity([r.fitness for r in repertoire])
                worst = [int(i) for i in order[::-1][:n_replace]]
                newcomers = generate_receptors(n_replace, n_features, rng, repair_fn=repair_cb)
                for idx, receptor in zip(worst, newcomers):
                    if not budget_left():
                        break
                    repertoire[idx] = evaluate(receptor)
                    n_new_gen += 1

            log_generation(generation, repertoire, n_clones=n_clones_gen, n_new=n_new_gen)

        assert best_result is not None
        elapsed_time = time.perf_counter() - start_time

        return EvaluationResult(
            method="CLONALG",
            algorithm_name="Sistema Imunológico Artificial — Seleção Clonal (CLONALG)",
            seed=self.seed,
            best_solution=best_result.solution.copy(),
            best_selected_indices=list(best_result.selected_indices),
            best_selected_features=list(best_result.selected_features),
            best_fitness=float(best_result.fitness),
            best_f1_cv=float(best_result.f1_cv),
            best_penalty=float(best_result.penalty),
            best_n_features=int(best_result.n_features),
            best_feature_ratio=float(best_result.feature_ratio),
            is_feasible=bool(best_result.is_feasible),
            n_violations=int(best_result.n_violations),
            feasibility_rate=float(active_problem.feasibility_rate),
            n_evaluations=int(active_problem.n_evaluations),
            n_generations=int(generation),
            elapsed_time=float(elapsed_time),
            convergence_history=convergence_history,
            f1_history=f1_history,
            generation_history=generation_history,
            hyperparameters={
                "pop_size": self.pop_size,
                "n_select": self.n_select,
                "clone_factor": self.clone_factor,
                "clones_per_rank": [int(c) for c in counts],
                "p_min": float(p_min),
                "p_max": self.p_max,
                "mutation_rates_per_rank": [float(r) for r in rates],
                "n_replace": self.n_replace,
                "max_evaluations": self.max_evaluations,
            },
        )


def run_clonalg(
    problem: Optional[FeatureSelectionProblem] = None,
    pop_size: int = DEFAULT_POP_SIZE,
    n_select: int = DEFAULT_N_SELECT,
    clone_factor: float = DEFAULT_CLONE_FACTOR,
    p_min: Optional[float] = None,
    p_max: float = DEFAULT_P_MAX,
    n_replace: int = DEFAULT_N_REPLACE,
    max_evaluations: int = DEFAULT_BUDGET,
    seed: int = DEFAULT_SEED,
) -> EvaluationResult:
    """Função utilitária de alto nível para executar o CLONALG no Problema 13."""
    algorithm = CLONALG(
        pop_size=pop_size,
        n_select=n_select,
        clone_factor=clone_factor,
        p_min=p_min,
        p_max=p_max,
        n_replace=n_replace,
        max_evaluations=max_evaluations,
        seed=seed,
    )
    return algorithm.run(problem=problem)


if __name__ == "__main__":
    prob = FeatureSelectionProblem(seed=DEFAULT_SEED, max_evaluations=DEFAULT_BUDGET)
    out = run_clonalg(problem=prob, max_evaluations=DEFAULT_BUDGET, seed=DEFAULT_SEED)
    print(f"=== {out.algorithm_name} — Problema 13 ===")
    print(
        f"Semente: {out.seed} | Avaliações: {out.n_evaluations}/{DEFAULT_BUDGET} | "
        f"Gerações: {out.n_generations} | Tempo: {out.elapsed_time:.2f}s"
    )
    print(
        f"Melhor Fitness: {out.best_fitness:.4f} | F1-CV Bruto: {out.best_f1_cv:.4f} | "
        f"Features: {out.best_n_features}/{prob.n_features} ({out.best_feature_ratio * 100:.1f}%) | "
        f"Viável: {out.is_feasible} (Taxa: {out.feasibility_rate * 100:.1f}%)"
    )
    print(f"Atributos selecionados ({out.best_n_features}): {', '.join(out.best_selected_features)}")
