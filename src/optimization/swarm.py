"""Implementação do zero da Inteligência de Enxame — PSO Binário (BPSO) via função sigmoide.

Problema 13 (Apêndice A):
    "13. Seleção de features em um dataset usando uma string binária para indicar atributos."

Adaptação do PSO binário de Kennedy & Eberhart (1997) à otimização de máscaras binárias,
consumindo o avaliador único de ``src/optimization/problem.py``:

- **Partículas:** cada partícula ``i`` mantém uma posição binária ``x_i ∈ {0, 1}^D``
  (``D = 30``), sempre viável (``repair(x)`` garante ``sum(x) >= 1``), e uma velocidade real
  ``v_i ∈ [-v_max, v_max]^D``. A inicialização sorteia bits ~ Bernoulli(0.5) (seguidos de
  ``repair``) e velocidades ~ U(-v_max, v_max).
- **Memórias:** ``p_best,i`` é a melhor posição já visitada pela partícula ``i`` e ``g_best``
  é a melhor posição de todo o enxame (topologia global). As memórias só mudam diante de uma
  melhora estrita de ``f(x)``.
- **Atualização de velocidade (componentes cognitiva e social):**
  ``v_i(t+1) = w(t) v_i(t) + c1 r1 (p_best,i - x_i(t)) + c2 r2 (g_best - x_i(t))``, com
  ``r1, r2 ~ U(0, 1)^D`` sorteados por dimensão, seguida de *clamping* em ``[-v_max, v_max]``.
  A atualização é síncrona: todas as partículas de uma iteração usam o ``g_best`` do fim da
  iteração anterior.
- **Adaptação discreta (regra sigmoide, Apêndice A):** a velocidade não é somada à posição;
  ela define a probabilidade de ativar cada atributo,
  ``S(v_id) = 1 / (1 + exp(-v_id))``, e a nova posição é amostrada como
  ``x_id = 1  se  u_id < S(v_id)`` (``u_id ~ U(0, 1)``) e ``0`` caso contrário. Em seguida
  aplica-se ``repair(x)`` antes da avaliação.
- **Inércia:** ``w(t)`` pode decrescer linearmente de ``w_max`` a ``w_min`` ao longo das
  iterações previstas pelo orçamento (Shi & Eberhart, 1998); o padrão é ``w = 1`` constante
  (formulação original do BPSO), pelo motivo explicado abaixo.
- **Orçamento estrito:** toda chamada a ``evaluate()`` (enxame inicial e cada nova posição) é
  contabilizada; a execução para exatamente em ``B = max_evaluations``, mesmo no meio de uma
  iteração.

Justificativa dos parâmetros padrão (``B = 1.000``):
    ``N = 20`` partículas → 20 avaliações no enxame inicial + 49 iterações de 20 avaliações,
    fechando exatamente ``B``. ``c1 = c2 = 2.0`` (valores do BPSO original, equilíbrio entre
    as componentes cognitiva e social). ``v_max = 4.0`` limita ``S(v)`` a ``[0.018, 0.982]``:
    nenhum bit fica "congelado", o que mantém uma probabilidade mínima de exploração (~1,8% por
    bit, cerca de meio bit por partícula e iteração) e funciona como uma mutação residual.

    ``w = 1`` (sem decaimento): no BPSO a velocidade não é deslocamento, e sim a *certeza* sobre
    cada bit (``|v|`` grande → ``S(v)`` perto de 0 ou 1). Uma inércia ``w < 1`` faz as
    velocidades das dimensões já em consenso (``x = p_best = g_best``, termos de atração nulos)
    encolherem para 0, levando ``S(v) → 0.5``: o enxame volta a amostrar ao acaso justamente no
    fim da busca, o efeito oposto ao do PSO contínuo. Com o esquema 0.9 → 0.4, na base UCI, a
    probabilidade média de ativação terminava em ~0.45 e as partículas diferiam de ``g_best`` em
    ~38% dos bits. Com ``w = 1`` as velocidades saturam perto de ``±v_max`` e o enxame converge
    (diversidade final ~5% dos bits). O decaimento linear continua disponível via
    ``w_max``/``w_min`` para análises de sensibilidade.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from src.optimization.problem import (
    DEFAULT_BUDGET,
    DEFAULT_SEED,
    EvaluationResult,
    FeatureSelectionProblem,
    repair,
)

DEFAULT_SWARM_SIZE: int = 20
DEFAULT_W_MAX: float = 1.0
DEFAULT_W_MIN: float = 1.0
DEFAULT_C1: float = 2.0
DEFAULT_C2: float = 2.0
DEFAULT_V_MAX: float = 4.0

RepairFn = Callable[[np.ndarray, np.random.Generator], np.ndarray]


# ---------------------------------------------------------------------------
# Operadores do BPSO
# ---------------------------------------------------------------------------
def sigmoid(velocity: np.ndarray) -> np.ndarray:
    """Função de transferência ``S(v) = 1 / (1 + exp(-v))`` aplicada elemento a elemento.

    A entrada é limitada a ``[-500, 500]`` apenas para evitar *overflow* de ``exp`` em
    velocidades extremas (no BPSO as velocidades já estão em ``[-v_max, v_max]``).
    """
    v = np.clip(np.asarray(velocity, dtype=np.float64), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-v))


def clamp_velocity(velocity: np.ndarray, v_max: float) -> np.ndarray:
    """Limita (*clamping*) cada componente da velocidade a ``[-v_max, v_max]``."""
    if v_max <= 0:
        raise ValueError("v_max deve ser > 0.")
    return np.clip(np.asarray(velocity, dtype=np.float64), -v_max, v_max)


def initialize_swarm(
    swarm_size: int,
    n_features: int,
    v_max: float,
    rng: np.random.Generator,
    repair_fn: Optional[RepairFn] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Gera o enxame inicial: posições binárias viáveis e velocidades contínuas.

    Returns
    -------
    positions : np.ndarray de shape (swarm_size, n_features), dtype int64
        Bits ~ Bernoulli(0.5), reparados para garantir ``sum(x) >= 1``.
    velocities : np.ndarray de shape (swarm_size, n_features), dtype float64
        Componentes ~ U(-v_max, v_max).
    """
    if swarm_size < 0:
        raise ValueError("swarm_size deve ser >= 0.")
    if n_features < 1:
        raise ValueError("n_features deve ser >= 1.")
    if v_max <= 0:
        raise ValueError("v_max deve ser > 0.")

    positions = rng.integers(0, 2, size=(swarm_size, n_features), dtype=np.int64)
    for i in range(swarm_size):
        positions[i] = repair_fn(positions[i], rng) if repair_fn is not None else repair(positions[i], rng=rng)
    velocities = rng.uniform(-v_max, v_max, size=(swarm_size, n_features))
    return positions, velocities


def update_velocity(
    velocity: np.ndarray,
    position: np.ndarray,
    personal_best: np.ndarray,
    global_best: np.ndarray,
    inertia: float,
    c1: float,
    c2: float,
    v_max: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Atualização de velocidade do PSO com componentes individual e social e *clamping*.

    ``v' = clamp(w v + c1 r1 (p_best - x) + c2 r2 (g_best - x), -v_max, v_max)``, com
    ``r1, r2 ~ U(0, 1)`` sorteados independentemente para cada dimensão.
    """
    v = np.asarray(velocity, dtype=np.float64)
    x = np.asarray(position, dtype=np.float64)
    r1 = rng.random(size=v.shape)
    r2 = rng.random(size=v.shape)
    cognitive = c1 * r1 * (np.asarray(personal_best, dtype=np.float64) - x)
    social = c2 * r2 * (np.asarray(global_best, dtype=np.float64) - x)
    return clamp_velocity(inertia * v + cognitive + social, v_max)


def sample_position(
    velocity: np.ndarray,
    rng: np.random.Generator,
    repair_fn: Optional[RepairFn] = None,
) -> np.ndarray:
    """Regra de decisão sigmoide: ``x_d = 1`` se ``u_d < S(v_d)``, senão ``0``; depois ``repair``."""
    probabilities = sigmoid(velocity)
    position = (rng.random(size=probabilities.shape) < probabilities).astype(np.int64)
    return repair_fn(position, rng) if repair_fn is not None else repair(position, rng=rng)


def inertia_schedule(n_iterations: int, w_max: float, w_min: float) -> np.ndarray:
    """Inércia linearmente decrescente: ``w(t) = w_max - (w_max - w_min) (t - 1) / (T - 1)``.

    ``t = 1..T``; a primeira iteração usa ``w_max`` e a última ``w_min``. Com ``T = 1`` usa-se
    ``w_max``; com ``w_max == w_min`` a inércia é constante.
    """
    if n_iterations < 0:
        raise ValueError("n_iterations deve ser >= 0.")
    if not 0.0 <= w_min <= w_max:
        raise ValueError(f"Exige-se 0 <= w_min <= w_max; recebido w_min={w_min}, w_max={w_max}.")
    if n_iterations <= 1:
        return np.full(n_iterations, w_max, dtype=np.float64)
    return w_max - (w_max - w_min) * np.arange(n_iterations, dtype=np.float64) / (n_iterations - 1)


def planned_iterations(max_evaluations: int, swarm_size: int) -> int:
    """Número de iterações de atualização previstas pelo orçamento (após o enxame inicial)."""
    initial = min(swarm_size, max_evaluations)
    return int(math.ceil((max_evaluations - initial) / swarm_size))


# ---------------------------------------------------------------------------
# Algoritmo
# ---------------------------------------------------------------------------
class BinaryPSO:
    """PSO Binário (BPSO) com função de transferência sigmoide, implementado do zero.

    Attributes
    ----------
    swarm_size : int
        Número de partículas (N).
    w_max, w_min : float
        Inércia inicial e final (decrescimento linear ao longo das iterações previstas). O
        padrão ``w_max = w_min = 1`` corresponde à inércia constante do BPSO original.
    c1, c2 : float
        Coeficientes de aceleração cognitivo (``p_best``) e social (``g_best``).
    v_max : float
        Limite de velocidade (*clamping*) em ``[-v_max, v_max]``.
    max_evaluations : int
        Orçamento máximo de avaliações da função objetivo (B).
    seed : int
        Semente do gerador pseudoaleatório (``np.random.default_rng(seed)``).
    """

    def __init__(
        self,
        swarm_size: int = DEFAULT_SWARM_SIZE,
        w_max: float = DEFAULT_W_MAX,
        w_min: float = DEFAULT_W_MIN,
        c1: float = DEFAULT_C1,
        c2: float = DEFAULT_C2,
        v_max: float = DEFAULT_V_MAX,
        max_evaluations: int = DEFAULT_BUDGET,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if swarm_size < 2:
            raise ValueError("swarm_size deve ser >= 2.")
        if not 0.0 <= w_min <= w_max:
            raise ValueError("Exige-se 0 <= w_min <= w_max.")
        if c1 < 0 or c2 < 0:
            raise ValueError("c1 e c2 devem ser >= 0.")
        if c1 + c2 <= 0:
            raise ValueError("Ao menos um dos coeficientes c1, c2 deve ser > 0.")
        if v_max <= 0:
            raise ValueError("v_max deve ser > 0.")
        if max_evaluations < 1:
            raise ValueError("max_evaluations deve ser >= 1.")

        self.swarm_size = int(swarm_size)
        self.w_max = float(w_max)
        self.w_min = float(w_min)
        self.c1 = float(c1)
        self.c2 = float(c2)
        self.v_max = float(v_max)
        self.max_evaluations = int(max_evaluations)
        self.seed = int(seed)

    def run(self, problem: Optional[FeatureSelectionProblem] = None) -> EvaluationResult:
        """Executa o BPSO respeitando estritamente o orçamento ``max_evaluations``.

        Parameters
        ----------
        problem : FeatureSelectionProblem, optional
            Instância do avaliador único do Problema 13. Se omitida, instancia a base oficial.

        Returns
        -------
        EvaluationResult
            Mesmos campos retornados pelo AG e pelo CLONALG (melhor solução, métricas,
            viabilidade, número de avaliações, tempo, ``convergence_history`` por avaliação e
            ``generation_history`` por iteração).
        """
        active_problem = (
            problem
            if problem is not None
            else FeatureSelectionProblem(max_evaluations=self.max_evaluations, seed=self.seed)
        )
        active_problem.reset_counter()
        active_problem.max_evaluations = self.max_evaluations

        n_features = active_problem.n_features
        n_planned = planned_iterations(self.max_evaluations, self.swarm_size)
        inertias = inertia_schedule(n_planned, self.w_max, self.w_min)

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

        # 1. Enxame inicial: posições binárias viáveis e velocidades em [-v_max, v_max]
        init_positions, init_velocities = initialize_swarm(
            self.swarm_size, n_features, self.v_max, rng, repair_fn=repair_cb
        )
        positions: List[np.ndarray] = []
        velocities: List[np.ndarray] = []
        current: List[EvaluationResult] = []
        for x0, v0 in zip(init_positions, init_velocities):
            if not budget_left():
                break
            positions.append(x0)
            velocities.append(v0)
            current.append(evaluate(x0))
        personal_best: List[EvaluationResult] = list(current)
        assert best_result is not None
        global_best: EvaluationResult = best_result

        def log_iteration(iteration: int, inertia: Optional[float], n_evaluated: int) -> None:
            assert best_result is not None
            fitnesses = np.array([r.fitness for r in current], dtype=np.float64)
            pos = np.vstack(positions)
            vel = np.vstack(velocities)
            hamming = np.mean(pos != np.asarray(global_best.solution)[None, :], axis=1)
            generation_history.append(
                {
                    "generation": iteration,
                    "n_evaluations": int(active_problem.n_evaluations),
                    "best_fitness": float(best_result.fitness),
                    "mean_fitness": float(np.mean(fitnesses)),
                    "std_fitness": float(np.std(fitnesses)),
                    "best_f1_cv": float(best_result.f1_cv),
                    "best_n_features": int(best_result.n_features),
                    "n_particles_evaluated": int(n_evaluated),
                    "inertia": None if inertia is None else float(inertia),
                    "mean_abs_velocity": float(np.mean(np.abs(vel))),
                    "mean_activation_prob": float(np.mean(sigmoid(vel))),
                    "diversity": float(np.mean(hamming)),
                }
            )

        log_iteration(0, inertia=None, n_evaluated=len(current))

        # 2. Ciclo: velocidade -> sigmoide -> amostragem -> repair -> avaliação -> memórias
        iteration = 0
        while budget_left():
            iteration += 1
            w = float(inertias[iteration - 1]) if iteration <= n_planned else self.w_min
            gbest_solution = np.asarray(global_best.solution)  # atualização síncrona
            n_evaluated = 0
            for i in range(len(positions)):
                if not budget_left():
                    break
                velocities[i] = update_velocity(
                    velocities[i], positions[i], personal_best[i].solution, gbest_solution,
                    w, self.c1, self.c2, self.v_max, rng,
                )
                positions[i] = sample_position(velocities[i], rng, repair_fn=repair_cb)
                current[i] = evaluate(positions[i])
                n_evaluated += 1
                if current[i].fitness > personal_best[i].fitness:
                    personal_best[i] = current[i]

            best_pbest = max(personal_best, key=lambda r: r.fitness)
            if best_pbest.fitness > global_best.fitness:
                global_best = best_pbest

            log_iteration(iteration, inertia=w, n_evaluated=n_evaluated)

        assert best_result is not None
        elapsed_time = time.perf_counter() - start_time

        return EvaluationResult(
            method="BPSO",
            algorithm_name="Inteligência de Enxame — PSO Binário (BPSO, sigmoide)",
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
            n_generations=int(iteration),
            elapsed_time=float(elapsed_time),
            convergence_history=convergence_history,
            f1_history=f1_history,
            generation_history=generation_history,
            hyperparameters={
                "swarm_size": self.swarm_size,
                "w_max": self.w_max,
                "w_min": self.w_min,
                "c1": self.c1,
                "c2": self.c2,
                "v_max": self.v_max,
                "n_iterations_planned": int(n_planned),
                "transfer_function": "sigmoid",
                "topology": "global (gbest), atualização síncrona",
                "max_evaluations": self.max_evaluations,
            },
        )


def run_bpso(
    problem: Optional[FeatureSelectionProblem] = None,
    swarm_size: int = DEFAULT_SWARM_SIZE,
    w_max: float = DEFAULT_W_MAX,
    w_min: float = DEFAULT_W_MIN,
    c1: float = DEFAULT_C1,
    c2: float = DEFAULT_C2,
    v_max: float = DEFAULT_V_MAX,
    max_evaluations: int = DEFAULT_BUDGET,
    seed: int = DEFAULT_SEED,
) -> EvaluationResult:
    """Função utilitária de alto nível para executar o PSO Binário no Problema 13."""
    algorithm = BinaryPSO(
        swarm_size=swarm_size,
        w_max=w_max,
        w_min=w_min,
        c1=c1,
        c2=c2,
        v_max=v_max,
        max_evaluations=max_evaluations,
        seed=seed,
    )
    return algorithm.run(problem=problem)


if __name__ == "__main__":
    prob = FeatureSelectionProblem(seed=DEFAULT_SEED, max_evaluations=DEFAULT_BUDGET)
    out = run_bpso(problem=prob, max_evaluations=DEFAULT_BUDGET, seed=DEFAULT_SEED)
    print(f"=== {out.algorithm_name} — Problema 13 ===")
    print(
        f"Semente: {out.seed} | Avaliações: {out.n_evaluations}/{DEFAULT_BUDGET} | "
        f"Iterações: {out.n_generations} | Tempo: {out.elapsed_time:.2f}s"
    )
    print(
        f"Melhor Fitness: {out.best_fitness:.4f} | F1-CV Bruto: {out.best_f1_cv:.4f} | "
        f"Features: {out.best_n_features}/{prob.n_features} ({out.best_feature_ratio * 100:.1f}%) | "
        f"Viável: {out.is_feasible} (Taxa: {out.feasibility_rate * 100:.1f}%)"
    )
    print(f"Atributos selecionados ({out.best_n_features}): {', '.join(out.best_selected_features)}")
