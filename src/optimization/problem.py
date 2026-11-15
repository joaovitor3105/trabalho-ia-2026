"""Formulação comum e avaliador único do Problema 13 (Parte 2 — Computação Natural).

Problema Oficial (Apêndice A — Item 13):
    "13. Seleção de features em um dataset usando uma string binária para indicar atributos."
    - Objetivo: maximizar escore de validação cruzada (F1-macro) e penalizar a quantidade
      de atributos selecionados.
    - Representação comum: máscara binária x in {0, 1}^D, onde D = 30 atributos da base
      Breast Cancer Wisconsin (Diagnostic).
    - Restrição de viabilidade: g(x) = sum_{i=1}^D x_i >= 1 (ao menos um atributo ativo).
    - Função objetivo (maximização):
          f(x) = F1_{macro, CV}(X_train[:, S(x)], y_train) - alpha * (||x||_1 / D)
      com alpha = 0.05 por padrão.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Identificação oficial na lista de 50 problemas (Apêndice A)
PROBLEM_NUMBER: int = 13
PROBLEM_NAME: str = (
    "13. Seleção de features em um dataset usando uma string binária para indicar atributos."
)
DEFAULT_ALPHA: float = 0.05
DEFAULT_SEED: int = 42
DEFAULT_BUDGET: int = 1000
DEFAULT_CV_SPLITS: int = 5
DEFAULT_TEST_SIZE: float = 0.20

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH: Path = PROJECT_ROOT / "data" / "processed" / "breast_cancer_clean.csv"


class BudgetExceededError(RuntimeError):
    """Exceção lançada quando o orçamento máximo de avaliações da função objetivo é atingido."""


class EvaluationResult(dict):
    """Resultado padronizado de uma avaliação da função objetivo do Problema 13.

    Suporta acesso tanto como dicionário (`res["fitness"]`) quanto por atributo (`res.fitness`),
    facilitando o consumo por AG, PSO Binário, CLONALG e testes automatizados.
    """

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(f"'EvaluationResult' não possui o atributo '{name}'") from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value


def load_breast_cancer_dataset(
    data_path: Optional[Union[str, Path]] = None,
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Carrega a base Breast Cancer Wisconsin (Diagnostic) processada usando caminhos relativos.

    Parameters
    ----------
    data_path : str | Path, optional
        Caminho para o CSV limpo. Se omitido, utiliza `data/processed/breast_cancer_clean.csv`.

    Returns
    -------
    X : np.ndarray de shape (n_samples, 30)
        Matriz de atributos preditores numéricos contínuos.
    y : np.ndarray de shape (n_samples,)
        Vetor binário da variável-alvo (1 = Maligno, 0 = Benigno).
    feature_names : list[str]
        Lista com os nomes dos 30 atributos preditores.
    """
    path = Path(data_path) if data_path is not None else DEFAULT_DATA_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Arquivo de dados não encontrado em '{path}'. "
            "Verifique a estrutura do repositório (data/processed/breast_cancer_clean.csv)."
        )

    df = pd.read_csv(path)
    target_col = "target" if "target" in df.columns else df.columns[-1]
    feature_cols = [c for c in df.columns if c != target_col]

    X = df[feature_cols].to_numpy(dtype=np.float64)
    y = df[target_col].to_numpy(dtype=np.int64)
    return X, y, feature_cols


def decode(
    candidate: Union[Sequence[Union[int, float, bool]], np.ndarray],
    n_features: Optional[int] = None,
    threshold: float = 0.5,
) -> np.ndarray:
    """Decodifica uma solução candidata para a representação canônica de máscara binária {0, 1}^D.

    Aceita vetores binários ({0, 1}), booleanos ou reais contínuos (aplicando limiar `threshold`).

    Parameters
    ----------
    candidate : Sequence | np.ndarray
        Vetor candidato representando a seleção de atributos.
    n_features : int, optional
        Dimensão esperada D. Se informada, valida o comprimento do vetor.
    threshold : float, default=0.5
        Limiar para binarização caso a entrada contenha valores contínuos.

    Returns
    -------
    mask : np.ndarray de shape (D,) e dtype int64
        Máscara binária com valores estritamente em {0, 1}.
    """
    arr = np.asarray(candidate)
    if arr.ndim != 1:
        arr = arr.ravel()
    if arr.size == 0:
        raise ValueError("A solução candidata não pode ser vazia.")
    if n_features is not None and arr.size != n_features:
        raise ValueError(
            f"Dimensão inválida da solução candidata: esperado D={n_features}, recebido {arr.size}."
        )

    if np.issubdtype(arr.dtype, np.bool_):
        mask = arr.astype(np.int64)
    elif np.issubdtype(arr.dtype, np.integer):
        if not np.all(np.isin(arr, [0, 1])):
            raise ValueError("Solucão inteira contém valores fora do domínio binário {0, 1}.")
        mask = arr.astype(np.int64)
    else:
        # Vetor real (ex.: probabilidades ou posições contínuas): aplica limiar se em [0, 1]
        if np.all(np.isin(arr, [0.0, 1.0])):
            mask = arr.astype(np.int64)
        else:
            mask = (arr >= threshold).astype(np.int64)

    return mask.copy()


def check_feasibility(solution: Union[Sequence[int], np.ndarray]) -> Tuple[bool, int]:
    """Verifica a restrição de viabilidade g(x) = sum(x_i) >= 1.

    Returns
    -------
    is_feasible : bool
        True se ao menos um atributo foi selecionado (||x||_1 >= 1).
    n_violations : int
        Número de violações de restrição (0 se viável, 1 se vetor nulo).
    """
    mask = decode(solution)
    n_selected = int(np.sum(mask))
    is_feasible = n_selected >= 1
    n_violations = 0 if is_feasible else 1
    return is_feasible, n_violations


def repair(
    solution: Union[Sequence[int], np.ndarray],
    rng: Optional[np.random.Generator] = None,
    seed: Optional[int] = None,
) -> np.ndarray:
    """Garante a viabilidade da máscara binária (sum(x_i) >= 1).

    Caso a solução seja o vetor nulo (todos os bits iguais a 0), seleciona aleatoriamente
    um atributo k in {0, ..., D-1} usando o gerador controlado por semente e ativa x_k = 1.

    Parameters
    ----------
    solution : Sequence | np.ndarray
        Máscara binária candidata de dimensão D.
    rng : np.random.Generator, optional
        Gerador pseudoaleatório NumPy para reprodutibilidade.
    seed : int, optional
        Semente usada caso `rng` não seja fornecido.

    Returns
    -------
    repaired : np.ndarray de shape (D,)
        Máscara binária viável garantida (sum(repaired) >= 1).
    """
    mask = decode(solution)
    if int(np.sum(mask)) == 0:
        generator = rng if rng is not None else np.random.default_rng(seed)
        idx = int(generator.integers(0, mask.size))
        mask[idx] = 1
    return mask


class FeatureSelectionProblem:
    """Avaliador único para o Problema 13 (Seleção de Features com String Binária).

    Implementa o protocolo comum obrigatório da Seção 4.2 e do Apêndice B:
    - Particionamento estratificado fixo (treino/teste) sem data leakage;
    - Validação cruzada estratificada (5 folds) exclusivamente na partição de treino;
    - Pipeline interno com `SimpleImputer(strategy="median")`, `StandardScaler()` e classificador
      padronizado para todos os métodos (AG, PSO Binário e CLONALG);
    - Controle estrito do orçamento de avaliações (`max_evaluations`);
    - Relato separado de F1-CV bruto, fração/número de features, penalização, fitness e viabilidade.
    """

    def __init__(
        self,
        X_train: Optional[np.ndarray] = None,
        y_train: Optional[np.ndarray] = None,
        X_test: Optional[np.ndarray] = None,
        y_test: Optional[np.ndarray] = None,
        feature_names: Optional[Sequence[str]] = None,
        alpha: float = DEFAULT_ALPHA,
        cv_splits: int = DEFAULT_CV_SPLITS,
        seed: int = DEFAULT_SEED,
        max_evaluations: Optional[int] = DEFAULT_BUDGET,
        strict_budget: bool = False,
        estimator: Optional[BaseEstimator] = None,
        use_cache: bool = True,
        data_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.problem_number = PROBLEM_NUMBER
        self.problem_name = PROBLEM_NAME
        self.alpha = float(alpha)
        self.cv_splits = int(cv_splits)
        self.seed = int(seed)
        self.max_evaluations = max_evaluations
        self.strict_budget = bool(strict_budget)
        self.use_cache = bool(use_cache)

        if X_train is None or y_train is None:
            X_all, y_all, loaded_names = load_breast_cancer_dataset(data_path=data_path)
            X_tr, X_te, y_tr, y_te = train_test_split(
                X_all,
                y_all,
                test_size=DEFAULT_TEST_SIZE,
                stratify=y_all,
                random_state=self.seed,
            )
            self.X_train = np.asarray(X_tr, dtype=np.float64)
            self.y_train = np.asarray(y_tr, dtype=np.int64)
            self.X_test = np.asarray(X_te, dtype=np.float64)
            self.y_test = np.asarray(y_te, dtype=np.int64)
            self.feature_names = list(feature_names) if feature_names is not None else loaded_names
        else:
            self.X_train = np.asarray(X_train, dtype=np.float64)
            self.y_train = np.asarray(y_train, dtype=np.int64)
            self.X_test = np.asarray(X_test, dtype=np.float64) if X_test is not None else None
            self.y_test = np.asarray(y_test, dtype=np.int64) if y_test is not None else None
            if feature_names is not None:
                self.feature_names = list(feature_names)
            else:
                self.feature_names = [f"feature_{i}" for i in range(self.X_train.shape[1])]

        self.n_features: int = int(self.X_train.shape[1])
        if len(self.feature_names) != self.n_features:
            raise ValueError(
                f"Número de nomes de atributos ({len(self.feature_names)}) difere de D={self.n_features}."
            )

        # Classificador padrão rápido, determinístico e sensível a atributos irrelevantes/redundantes
        self.base_estimator: BaseEstimator = (
            clone(estimator)
            if estimator is not None
            else KNeighborsClassifier(n_neighbors=5, weights="uniform", metric="minkowski", p=2)
        )
        self.cv = StratifiedKFold(
            n_splits=self.cv_splits,
            shuffle=True,
            random_state=self.seed,
        )
        # Pré-computa os índices e transformações univariadas (SimpleImputer + StandardScaler)
        # ajustadas estritamente dentro de cada fold de treino (zero data leakage)
        self._cv_folds: List[Tuple[np.ndarray, np.ndarray]] = list(
            self.cv.split(self.X_train, self.y_train)
        )
        self._prepared_folds: List[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
        for tr_idx, val_idx in self._cv_folds:
            imp = SimpleImputer(strategy="median")
            scaler = StandardScaler()
            X_tr_fold = scaler.fit_transform(imp.fit_transform(self.X_train[tr_idx]))
            X_val_fold = scaler.transform(imp.transform(self.X_train[val_idx]))
            self._prepared_folds.append(
                (X_tr_fold, self.y_train[tr_idx], X_val_fold, self.y_train[val_idx])
            )

        self.n_evaluations: int = 0
        self.n_feasible_evaluations: int = 0
        self.n_infeasible_evaluations: int = 0
        self.history: List[EvaluationResult] = []
        self._f1_cache: Dict[Tuple[int, ...], float] = {}

    def reset_counter(self, clear_cache: bool = False) -> None:
        """Reinicia o contador de avaliações e o histórico de execução."""
        self.n_evaluations = 0
        self.n_feasible_evaluations = 0
        self.n_infeasible_evaluations = 0
        self.history.clear()
        if clear_cache:
            self._f1_cache.clear()

    @property
    def remaining_evaluations(self) -> Optional[int]:
        """Retorna o número restante de avaliações dentro do orçamento configurado."""
        if self.max_evaluations is None:
            return None
        return max(0, self.max_evaluations - self.n_evaluations)

    @property
    def budget_exhausted(self) -> bool:
        """Indica se o orçamento máximo de avaliações já foi atingido."""
        if self.max_evaluations is None:
            return False
        return self.n_evaluations >= self.max_evaluations

    @property
    def feasibility_rate(self) -> float:
        """Retorna a proporção (em [0, 1]) de soluções viáveis avaliadas até o momento."""
        if self.n_evaluations == 0:
            return 1.0
        return float(self.n_feasible_evaluations / self.n_evaluations)

    def decode(
        self,
        candidate: Union[Sequence[Union[int, float, bool]], np.ndarray],
        threshold: float = 0.5,
    ) -> np.ndarray:
        """Decodifica uma solução candidata para máscara binária {0, 1}^D."""
        return decode(candidate, n_features=self.n_features, threshold=threshold)

    def get_selected_indices(
        self, solution: Union[Sequence[Union[int, float, bool]], np.ndarray]
    ) -> List[int]:
        """Retorna a lista de índices S(x) = {i | x_i = 1} dos atributos selecionados."""
        mask = self.decode(solution)
        return [int(i) for i in np.flatnonzero(mask)]

    def get_selected_features(
        self, solution: Union[Sequence[Union[int, float, bool]], np.ndarray]
    ) -> List[str]:
        """Retorna os nomes dos atributos selecionados pela máscara binária."""
        indices = self.get_selected_indices(solution)
        return [self.feature_names[i] for i in indices]

    def repair(
        self,
        solution: Union[Sequence[Union[int, float, bool]], np.ndarray],
        rng: Optional[np.random.Generator] = None,
        seed: Optional[int] = None,
    ) -> np.ndarray:
        """Repara soluções inviáveis (vetor nulo) ativando 1 bit pseudoaleatório controlado."""
        mask = self.decode(solution)
        return repair(mask, rng=rng, seed=seed if seed is not None else self.seed)

    def _build_pipeline(self) -> Pipeline:
        """Constrói o Pipeline de pré-processamento e classificação sem vazamento de dados."""
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("classifier", clone(self.base_estimator)),
            ]
        )

    def _compute_cv_f1_macro(self, selected_indices: List[int], key: Tuple[int, ...]) -> float:
        """Calcula o F1-macro médio na validação cruzada estratificada sobre X_train."""
        if self.use_cache and key in self._f1_cache:
            return self._f1_cache[key]

        fold_scores: List[float] = []
        for X_tr_fold, y_tr_fold, X_val_fold, y_val_fold in self._prepared_folds:
            clf = clone(self.base_estimator)
            clf.fit(X_tr_fold[:, selected_indices], y_tr_fold)
            y_pred = clf.predict(X_val_fold[:, selected_indices])
            fold_scores.append(float(f1_score(y_val_fold, y_pred, average="macro", zero_division=0)))

        f1_cv = float(np.mean(fold_scores))

        if self.use_cache:
            self._f1_cache[key] = f1_cv
        return f1_cv

    def evaluate(
        self,
        solution: Union[Sequence[Union[int, float, bool]], np.ndarray],
    ) -> EvaluationResult:
        """Avalia uma solução candidata segundo a função objetivo comum do Problema 13.

        Fórmula (Maximização):
            f(x) = F1_{macro, CV}(X_train[:, S(x)], y_train) - alpha * (||x||_1 / D)

        Soluções inviáveis (||x||_1 == 0) recebem penalização explícita (fitness = -1.0,
        f1_cv = 0.0, is_feasible = False, n_violations = 1), sem ocultar a métrica original.
        """
        if self.strict_budget and self.budget_exhausted:
            raise BudgetExceededError(
                f"Orçamento máximo de {self.max_evaluations} avaliações da função objetivo excedido."
            )

        mask = self.decode(solution)
        selected_indices = [int(i) for i in np.flatnonzero(mask)]
        n_selected = len(selected_indices)
        feature_ratio = float(n_selected / self.n_features)
        is_feasible = n_selected >= 1
        n_violations = 0 if is_feasible else 1

        self.n_evaluations += 1
        if is_feasible:
            self.n_feasible_evaluations += 1
            key = tuple(int(v) for v in mask)
            f1_cv = self._compute_cv_f1_macro(selected_indices, key)
            penalty = float(self.alpha * feature_ratio)
            fitness = float(f1_cv - penalty)
        else:
            self.n_infeasible_evaluations += 1
            f1_cv = 0.0
            penalty = 1.0
            fitness = -1.0

        result = EvaluationResult(
            solution=mask.copy(),
            selected_indices=selected_indices,
            selected_features=[self.feature_names[i] for i in selected_indices],
            n_features=n_selected,
            total_features=self.n_features,
            feature_ratio=feature_ratio,
            f1_cv=f1_cv,
            penalty=penalty,
            fitness=fitness,
            is_feasible=is_feasible,
            n_violations=n_violations,
            evaluation_id=self.n_evaluations,
        )
        self.history.append(result)
        return result

    def evaluate_on_test(
        self,
        solution: Union[Sequence[Union[int, float, bool]], np.ndarray],
    ) -> Dict[str, Any]:
        """Avalia o subconjunto selecionado no conjunto de teste final (uso exclusivo pós-otimização).

        Não incrementa o contador de avaliações de busca (`n_evaluations`), pois o conjunto de
        teste jamais participa da escolha de soluções durante a otimização.
        """
        if self.X_test is None or self.y_test is None:
            raise RuntimeError("Conjunto de teste não disponível nesta instância do problema.")

        mask = self.decode(solution)
        selected_indices = [int(i) for i in np.flatnonzero(mask)]
        if len(selected_indices) == 0:
            raise ValueError("Não é possível avaliar no conjunto de teste uma máscara sem atributos ativos.")

        pipeline = self._build_pipeline()
        X_tr_sub = self.X_train[:, selected_indices]
        X_te_sub = self.X_test[:, selected_indices]

        pipeline.fit(X_tr_sub, self.y_train)
        y_pred = pipeline.predict(X_te_sub)

        roc_auc = float("nan")
        if hasattr(pipeline, "predict_proba"):
            y_prob = pipeline.predict_proba(X_te_sub)[:, 1]
            roc_auc = float(roc_auc_score(self.y_test, y_prob))

        return {
            "n_features": len(selected_indices),
            "feature_ratio": float(len(selected_indices) / self.n_features),
            "selected_indices": selected_indices,
            "selected_features": [self.feature_names[i] for i in selected_indices],
            "test_accuracy": float(accuracy_score(self.y_test, y_pred)),
            "test_precision_macro": float(precision_score(self.y_test, y_pred, average="macro", zero_division=0)),
            "test_recall_macro": float(recall_score(self.y_test, y_pred, average="macro", zero_division=0)),
            "test_f1_macro": float(f1_score(self.y_test, y_pred, average="macro", zero_division=0)),
            "test_roc_auc": roc_auc,
        }


def evaluate(
    solution: Union[Sequence[Union[int, float, bool]], np.ndarray],
    problem: Optional[FeatureSelectionProblem] = None,
) -> EvaluationResult:
    """Função utilitária de módulo para avaliar uma solução no Problema 13."""
    active_problem = problem if problem is not None else FeatureSelectionProblem()
    return active_problem.evaluate(solution)


def evaluate_all_features_baseline(
    problem: Optional[FeatureSelectionProblem] = None,
) -> EvaluationResult:
    """Avalia a referência (baseline determinístico) com todos os D atributos selecionados (x = 1^D)."""
    active_problem = problem if problem is not None else FeatureSelectionProblem()
    all_ones = np.ones(active_problem.n_features, dtype=np.int64)
    return active_problem.evaluate(all_ones)


def random_search_baseline(
    problem: Optional[FeatureSelectionProblem] = None,
    max_evaluations: int = DEFAULT_BUDGET,
    seed: int = DEFAULT_SEED,
) -> Dict[str, Any]:
    """Executa busca aleatória viável sob o mesmo orçamento B de avaliações da função objetivo.

    Serve como referência simples obrigatória (Seção 5 do edital) para contextualizar a
    qualidade das soluções obtidas por AG, PSO Binário e CLONALG.
    """
    active_problem = (
        problem
        if problem is not None
        else FeatureSelectionProblem(max_evaluations=max_evaluations, seed=seed)
    )
    active_problem.reset_counter()
    active_problem.max_evaluations = max_evaluations

    rng = np.random.default_rng(seed)
    start_time = time.perf_counter()

    best_result: Optional[EvaluationResult] = None
    convergence_history: List[float] = []
    f1_history: List[float] = []

    for _ in range(max_evaluations):
        candidate = rng.integers(0, 2, size=active_problem.n_features, dtype=np.int64)
        candidate = active_problem.repair(candidate, rng=rng)
        res = active_problem.evaluate(candidate)

        if best_result is None or res.fitness > best_result.fitness:
            best_result = res

        convergence_history.append(float(best_result.fitness))
        f1_history.append(float(best_result.f1_cv))

    elapsed_time = time.perf_counter() - start_time
    assert best_result is not None

    return {
        "method": "RandomSearch",
        "seed": seed,
        "best_solution": best_result.solution.copy(),
        "best_selected_indices": list(best_result.selected_indices),
        "best_selected_features": list(best_result.selected_features),
        "best_fitness": float(best_result.fitness),
        "best_f1_cv": float(best_result.f1_cv),
        "best_n_features": int(best_result.n_features),
        "best_feature_ratio": float(best_result.feature_ratio),
        "is_feasible": bool(best_result.is_feasible),
        "n_violations": int(best_result.n_violations),
        "feasibility_rate": float(active_problem.feasibility_rate),
        "n_evaluations": int(active_problem.n_evaluations),
        "elapsed_time": float(elapsed_time),
        "convergence_history": convergence_history,
        "f1_history": f1_history,
    }


if __name__ == "__main__":
    prob = FeatureSelectionProblem(seed=DEFAULT_SEED, max_evaluations=DEFAULT_BUDGET)
    base_all = evaluate_all_features_baseline(prob)
    print(f"=== {PROBLEM_NAME} ===")
    print(
        f"[Baseline 30/30 features] F1-CV = {base_all.f1_cv:.4f} | "
        f"Fitness = {base_all.fitness:.4f} | Viável = {base_all.is_feasible}"
    )
    rs = random_search_baseline(prob, max_evaluations=100, seed=DEFAULT_SEED)
    print(
        f"[Busca Aleatória (100 aval.)] Melhor F1-CV = {rs['best_f1_cv']:.4f} | "
        f"Melhor Fitness = {rs['best_fitness']:.4f} | "
        f"Features = {rs['best_n_features']}/{prob.n_features} | "
        f"Viabilidade = {rs['feasibility_rate'] * 100:.1f}%"
    )

