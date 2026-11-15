"""Implementação do zero do Algoritmo Genético (AG) para o Problema 13 (Parte 2).

Problema 13 (Apêndice A):
    "13. Seleção de features em um dataset usando uma string binária para indicar atributos."

Justificativa Técnica da Parametrização e Operadores (Seção 4.3 do Edital):
    - Representação: Cromossomo binário direto x in {0, 1}^D (D = 30 atributos).
    - Tamanho da População (N = 25): Permite diversidade inicial suficiente no espaço {0,1}^30
      enquanto viabiliza ~42 gerações completas dentro do orçamento fixo B = 1.000 avaliações.
    - Seleção por Torneio Binário (k = 2): Impõe pressão seletiva moderada, reduzindo o risco
      de convergência prematura em comparação com torneios maiores ou seleção proporcional.
    - Cruzamento (2 pontos e Uniforme, p_c = 0.85): Combina subconjuntos de atributos (blocos
      construtivos) de pais distintos com alta probabilidade. Suporta tanto cruzamento de
      2 pontos (preserva segmentos contíguos de features, como grupos mean/se/worst) quanto
      cruzamento uniforme (mistura independente bit a bit).
    - Mutação Bit-Flip (p_m = 1/D ≈ 0.0333): Inverte cada bit independentemente com probabilidade
      1/D, produzindo em média 1 alteração de atributo por cromossomo mutado, seguida de
      `repair(x)` imediato caso gere o vetor nulo.
    - Substituição Geracional com Elitismo (e = 2): Preserva os 2 melhores indivíduos na
      geração seguinte sem reavaliação redundante, garantindo convergência monótona da melhor
      solução encontrada ao longo do orçamento B.
"""

from __future__ import annotations

import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from src.optimization.problem import (
    DEFAULT_BUDGET,
    DEFAULT_SEED,
    EvaluationResult,
    FeatureSelectionProblem,
    repair,
)

DEFAULT_POP_SIZE: int = 25
DEFAULT_TOURNAMENT_SIZE: int = 2
DEFAULT_CROSSOVER_PROB: float = 0.85
DEFAULT_ELITISM_COUNT: int = 2
DEFAULT_CROSSOVER_TYPE: str = "two_point"


def initialize_population(
    pop_size: int,
    n_features: int,
    rng: np.random.Generator,
    repair_fn: Optional[Callable[[np.ndarray, np.random.Generator], np.ndarray]] = None,
) -> np.ndarray:
    """Inicializa uma população de cromossomos binários viáveis de dimensão (pop_size, n_features).

    Parameters
    ----------
    pop_size : int
        Número de indivíduos na população (N).
    n_features : int
        Número de genes/atributos por cromossomo (D).
    rng : np.random.Generator
        Gerador pseudoaleatório controlado pela semente da execução.
    repair_fn : Callable, optional
        Função de reparo para garantir sum(x) >= 1 em cada indivíduo.

    Returns
    -------
    population : np.ndarray de shape (pop_size, n_features) e dtype int64
    """
    if pop_size < 2:
        raise ValueError("O tamanho da população (pop_size) deve ser pelo menos 2.")
    if n_features < 1:
        raise ValueError("O número de atributos (n_features) deve ser pelo menos 1.")

    population = rng.integers(0, 2, size=(pop_size, n_features), dtype=np.int64)
    for i in range(pop_size):
        if repair_fn is not None:
            population[i] = repair_fn(population[i], rng)
        else:
            population[i] = repair(population[i], rng=rng)
    return population


def tournament_selection(
    population: np.ndarray,
    fitnesses: Sequence[float],
    rng: np.random.Generator,
    k: int = DEFAULT_TOURNAMENT_SIZE,
) -> np.ndarray:
    """Seleciona um indivíduo genitor via torneio de tamanho k (padrão: torneio binário k=2).

    Parameters
    ----------
    population : np.ndarray de shape (N, D)
        População atual de cromossomos binários.
    fitnesses : Sequence[float] de comprimento N
        Valores da função objetivo (fitness) correspondentes a cada indivíduo.
    rng : np.random.Generator
        Gerador pseudoaleatório controlado pela semente.
    k : int, default=2
        Tamanho do torneio.

    Returns
    -------
    winner : np.ndarray de shape (D,)
        Cópia do cromossomo vencedor do torneio.
    """
    pop_size = population.shape[0]
    if k < 1 or k > pop_size:
        raise ValueError(f"Tamanho de torneio k={k} inválido para população de tamanho {pop_size}.")

    contenders_idx = rng.choice(pop_size, size=k, replace=False)
    fit_array = np.asarray(fitnesses, dtype=np.float64)
    best_local_idx = int(np.argmax(fit_array[contenders_idx]))
    winner_idx = int(contenders_idx[best_local_idx])
    return population[winner_idx].copy()


def two_point_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    rng: np.random.Generator,
    crossover_prob: float = DEFAULT_CROSSOVER_PROB,
) -> Tuple[np.ndarray, np.ndarray]:
    """Operador de cruzamento de 2 pontos sobre cromossomos binários.

    Com probabilidade `crossover_prob`, sorteia dois pontos de corte distintos
    0 < p1 < p2 < D e permuta o segmento intermediário entre os dois genitores.
    Caso contrário, retorna cópias exatas dos pais.
    """
    p1 = np.asarray(parent1, dtype=np.int64).copy()
    p2 = np.asarray(parent2, dtype=np.int64).copy()
    n_features = p1.size

    if n_features < 2 or rng.random() >= crossover_prob:
        return p1, p2

    if n_features == 2:
        cut = 1
        child1 = np.concatenate([p1[:cut], p2[cut:]])
        child2 = np.concatenate([p2[:cut], p1[cut:]])
        return child1, child2

    pts = np.sort(rng.choice(np.arange(1, n_features), size=2, replace=False))
    cut1, cut2 = int(pts[0]), int(pts[1])

    child1 = p1.copy()
    child2 = p2.copy()
    child1[cut1:cut2] = p2[cut1:cut2]
    child2[cut1:cut2] = p1[cut1:cut2]
    return child1, child2


def uniform_crossover(
    parent1: np.ndarray,
    parent2: np.ndarray,
    rng: np.random.Generator,
    crossover_prob: float = DEFAULT_CROSSOVER_PROB,
    swap_prob: float = 0.5,
) -> Tuple[np.ndarray, np.ndarray]:
    """Operador de cruzamento uniforme sobre cromossomos binários.

    Com probabilidade `crossover_prob`, cada gene i é trocado independentemente entre
    os dois pais com probabilidade `swap_prob` (0.5).
    """
    p1 = np.asarray(parent1, dtype=np.int64).copy()
    p2 = np.asarray(parent2, dtype=np.int64).copy()
    n_features = p1.size

    if rng.random() >= crossover_prob:
        return p1, p2

    swap_mask = rng.random(size=n_features) < swap_prob
    child1 = np.where(swap_mask, p2, p1).astype(np.int64)
    child2 = np.where(swap_mask, p1, p2).astype(np.int64)
    return child1, child2


def bit_flip_mutation(
    individual: np.ndarray,
    rng: np.random.Generator,
    mutation_prob: Optional[float] = None,
    repair_fn: Optional[Callable[[np.ndarray, np.random.Generator], np.ndarray]] = None,
) -> np.ndarray:
    """Operador de mutação por inversão de bits (bit-flip) seguido de reparo de viabilidade.

    Cada gene i sofre inversão (0 -> 1 ou 1 -> 0) com probabilidade `mutation_prob`
    (padrão: 1 / D). Ao final, aplica `repair(x)` caso todos os bits tenham se tornado zero.
    """
    mutated = np.asarray(individual, dtype=np.int64).copy()
    n_features = mutated.size
    pm = float(mutation_prob) if mutation_prob is not None else float(1.0 / n_features)

    if pm < 0.0 or pm > 1.0:
        raise ValueError(f"A probabilidade de mutação deve estar em [0, 1], recebido {pm}.")

    flip_mask = rng.random(size=n_features) < pm
    mutated[flip_mask] = 1 - mutated[flip_mask]

    if repair_fn is not None:
        mutated = repair_fn(mutated, rng)
    else:
        mutated = repair(mutated, rng=rng)
    return mutated


class GeneticAlgorithm:
    """Algoritmo Genético (AG) implementado do zero para Seleção de Features (Problema 13).

    Attributes
    ----------
    pop_size : int
        Tamanho da população (N).
    tournament_size : int
        Tamanho do torneio de seleção (k).
    crossover_prob : float
        Probabilidade de cruzamento (p_c).
    mutation_prob : float | None
        Probabilidade de mutação por bit (p_m). Se None, utiliza 1 / D.
    elitism_count : int
        Quantidade de indivíduos de elite preservados entre gerações (e).
    crossover_type : str
        Tipo de operador de cruzamento: `"two_point"` ou `"uniform"`.
    max_evaluations : int
        Orçamento máximo de avaliações da função objetivo (B).
    seed : int
        Semente do gerador pseudoaleatório (`np.random.default_rng(seed)`).
    """

    def __init__(
        self,
        pop_size: int = DEFAULT_POP_SIZE,
        tournament_size: int = DEFAULT_TOURNAMENT_SIZE,
        crossover_prob: float = DEFAULT_CROSSOVER_PROB,
        mutation_prob: Optional[float] = None,
        elitism_count: int = DEFAULT_ELITISM_COUNT,
        crossover_type: str = DEFAULT_CROSSOVER_TYPE,
        max_evaluations: int = DEFAULT_BUDGET,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if pop_size < 2:
            raise ValueError("pop_size deve ser >= 2.")
        if elitism_count < 0 or elitism_count >= pop_size:
            raise ValueError("elitism_count deve estar entre 0 e pop_size - 1.")
        if crossover_type not in ("two_point", "uniform"):
            raise ValueError("crossover_type deve ser 'two_point' ou 'uniform'.")
        if max_evaluations < 1:
            raise ValueError("max_evaluations deve ser >= 1.")

        self.pop_size = int(pop_size)
        self.tournament_size = int(tournament_size)
        self.crossover_prob = float(crossover_prob)
        self.mutation_prob = float(mutation_prob) if mutation_prob is not None else None
        self.elitism_count = int(elitism_count)
        self.crossover_type = str(crossover_type)
        self.max_evaluations = int(max_evaluations)
        self.seed = int(seed)

    def _crossover(
        self,
        parent1: np.ndarray,
        parent2: np.ndarray,
        rng: np.random.Generator,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.crossover_type == "uniform":
            return uniform_crossover(parent1, parent2, rng, crossover_prob=self.crossover_prob)
        return two_point_crossover(parent1, parent2, rng, crossover_prob=self.crossover_prob)

    def run(
        self,
        problem: Optional[FeatureSelectionProblem] = None,
    ) -> EvaluationResult:
        """Executa o Algoritmo Genético respeitando estritamente o orçamento `max_evaluations`.

        Parameters
        ----------
        problem : FeatureSelectionProblem, optional
            Instância do avaliador único do Problema 13. Se omitida, instancia a base oficial.

        Returns
        -------
        result : EvaluationResult
            Dicionário/objeto com a melhor solução, métricas detalhadas e curvas de convergência.
        """
        active_problem = (
            problem
            if problem is not None
            else FeatureSelectionProblem(max_evaluations=self.max_evaluations, seed=self.seed)
        )
        active_problem.reset_counter()
        active_problem.max_evaluations = self.max_evaluations

        n_features = active_problem.n_features
        pm = self.mutation_prob if self.mutation_prob is not None else float(1.0 / n_features)
        rng = np.random.default_rng(self.seed)
        start_time = time.perf_counter()

        repair_cb = lambda sol, gen: active_problem.repair(sol, rng=gen)

        # 1. Inicialização da população viável
        init_candidates = initialize_population(
            pop_size=self.pop_size,
            n_features=n_features,
            rng=rng,
            repair_fn=repair_cb,
        )

        population_list: List[np.ndarray] = []
        eval_results: List[EvaluationResult] = []
        best_result: Optional[EvaluationResult] = None
        convergence_history: List[float] = []
        f1_history: List[float] = []
        generation_history: List[Dict[str, Any]] = []

        for i in range(self.pop_size):
            if active_problem.n_evaluations >= self.max_evaluations:
                break
            res = active_problem.evaluate(init_candidates[i])
            population_list.append(res.solution.copy())
            eval_results.append(res)

            if best_result is None or res.fitness > best_result.fitness:
                best_result = res

            convergence_history.append(float(best_result.fitness))
            f1_history.append(float(best_result.f1_cv))

        assert best_result is not None
        population = np.vstack(population_list)
        fitnesses = np.array([r.fitness for r in eval_results], dtype=np.float64)

        generation = 0
        generation_history.append(
            {
                "generation": generation,
                "n_evaluations": int(active_problem.n_evaluations),
                "best_fitness": float(best_result.fitness),
                "mean_fitness": float(np.mean(fitnesses)),
                "std_fitness": float(np.std(fitnesses)),
                "best_f1_cv": float(best_result.f1_cv),
                "best_n_features": int(best_result.n_features),
            }
        )

        # 2. Ciclo Evolutivo (Seleção -> Cruzamento -> Mutação -> Reparo -> Elitismo)
        while active_problem.n_evaluations < self.max_evaluations:
            generation += 1
            current_pop_size = population.shape[0]
            effective_elitism = min(self.elitism_count, current_pop_size - 1)
            effective_k = min(self.tournament_size, current_pop_size)

            # Preserva os `e` melhores indivíduos (Elitismo) sem gastar avaliações extras
            elite_order = np.argsort(fitnesses)[::-1][:effective_elitism]
            new_population: List[np.ndarray] = [population[idx].copy() for idx in elite_order]
            new_results: List[EvaluationResult] = [eval_results[int(idx)] for idx in elite_order]

            # Gera novos descendentes até completar a população ou esgotar o orçamento B
            while (
                len(new_population) < self.pop_size
                and active_problem.n_evaluations < self.max_evaluations
            ):
                parent1 = tournament_selection(population, fitnesses, rng, k=effective_k)
                parent2 = tournament_selection(population, fitnesses, rng, k=effective_k)

                child1, child2 = self._crossover(parent1, parent2, rng)
                child1 = bit_flip_mutation(child1, rng, mutation_prob=pm, repair_fn=repair_cb)
                child2 = bit_flip_mutation(child2, rng, mutation_prob=pm, repair_fn=repair_cb)

                for child in (child1, child2):
                    if (
                        len(new_population) >= self.pop_size
                        or active_problem.n_evaluations >= self.max_evaluations
                    ):
                        break
                    res = active_problem.evaluate(child)
                    new_population.append(res.solution.copy())
                    new_results.append(res)

                    if res.fitness > best_result.fitness:
                        best_result = res

                    convergence_history.append(float(best_result.fitness))
                    f1_history.append(float(best_result.f1_cv))

            population = np.vstack(new_population)
            eval_results = new_results
            fitnesses = np.array([r.fitness for r in eval_results], dtype=np.float64)

            generation_history.append(
                {
                    "generation": generation,
                    "n_evaluations": int(active_problem.n_evaluations),
                    "best_fitness": float(best_result.fitness),
                    "mean_fitness": float(np.mean(fitnesses)),
                    "std_fitness": float(np.std(fitnesses)),
                    "best_f1_cv": float(best_result.f1_cv),
                    "best_n_features": int(best_result.n_features),
                }
            )

        elapsed_time = time.perf_counter() - start_time

        return EvaluationResult(
            method="GA",
            algorithm_name="Algoritmo Genético (AG)",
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
                "tournament_size": self.tournament_size,
                "crossover_prob": self.crossover_prob,
                "crossover_type": self.crossover_type,
                "mutation_prob": pm,
                "elitism_count": self.elitism_count,
                "max_evaluations": self.max_evaluations,
            },
        )


def run_genetic_algorithm(
    problem: Optional[FeatureSelectionProblem] = None,
    pop_size: int = DEFAULT_POP_SIZE,
    tournament_size: int = DEFAULT_TOURNAMENT_SIZE,
    crossover_prob: float = DEFAULT_CROSSOVER_PROB,
    mutation_prob: Optional[float] = None,
    elitism_count: int = DEFAULT_ELITISM_COUNT,
    crossover_type: str = DEFAULT_CROSSOVER_TYPE,
    max_evaluations: int = DEFAULT_BUDGET,
    seed: int = DEFAULT_SEED,
) -> EvaluationResult:
    """Função utilitária de alto nível para executar o Algoritmo Genético no Problema 13."""
    ga = GeneticAlgorithm(
        pop_size=pop_size,
        tournament_size=tournament_size,
        crossover_prob=crossover_prob,
        mutation_prob=mutation_prob,
        elitism_count=elitism_count,
        crossover_type=crossover_type,
        max_evaluations=max_evaluations,
        seed=seed,
    )
    return ga.run(problem=problem)


if __name__ == "__main__":
    prob = FeatureSelectionProblem(seed=DEFAULT_SEED, max_evaluations=DEFAULT_BUDGET)
    out = run_genetic_algorithm(problem=prob, max_evaluations=DEFAULT_BUDGET, seed=DEFAULT_SEED)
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
