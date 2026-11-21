"""Avaliação padronizada da Parte 1: validação cruzada (5 folds) e conjunto de teste final.

Métricas reportadas para **todos** os classificadores (mesma definição, mesma classe
positiva ``1`` = Maligno):

- Acurácia;
- Precisão Macro, Revocação Macro e F1 Macro (média não ponderada entre as classes,
  adequada ao desbalanceamento moderado 62,7% / 37,3%);
- ROC-AUC (calculada a partir de ``decision_function`` ou ``predict_proba``);
- Matriz de Confusão no formato ``[[VN, FP], [FN, VP]]`` (linhas = classe real,
  colunas = classe prevista, ordem ``[0 = Benigno, 1 = Maligno]``).

Os resultados de **Validação Cruzada** (média ± desvio-padrão dos 5 folds, apenas sobre o
treino) e de **Teste Final** (modelo reajustado em todo o treino e avaliado uma única vez
no teste) são mantidos separados em todas as estruturas e tabelas (prefixos ``cv_`` e
``test_``). Cada fold ajusta um clone independente do ``Pipeline`` completo, de modo que
imputação e escalonamento são estimados exclusivamente no fold de treino.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.supervised.preprocess import CLASS_NAMES, POSITIVE_LABEL, CVSplits

ArrayLike = Union[pd.DataFrame, np.ndarray]
TargetLike = Union[pd.Series, np.ndarray, Sequence[int]]

LABELS: List[int] = [0, 1]
METRICS: List[str] = ["accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc"]
METRIC_LABELS: Dict[str, str] = {
    "accuracy": "Acurácia",
    "precision_macro": "Precisão Macro",
    "recall_macro": "Revocação Macro",
    "f1_macro": "F1 Macro",
    "roc_auc": "ROC-AUC",
}
# Métrica usada para escolher hiperparâmetros (somente via CV no treino).
REFIT_METRIC: str = "f1_macro"


def get_scoring() -> Dict[str, str]:
    """Dicionário de *scorers* do scikit-learn equivalente a :data:`METRICS`.

    Pode ser usado em ``GridSearchCV(scoring=get_scoring(), refit=REFIT_METRIC, cv=splits)``
    para que a busca de hiperparâmetros otimize as mesmas métricas reportadas aqui.
    """
    return {metric: metric for metric in METRICS}


# ---------------------------------------------------------------------------
# Métricas elementares
# ---------------------------------------------------------------------------
def get_positive_scores(estimator: BaseEstimator, X: ArrayLike) -> Optional[np.ndarray]:
    """Retorna escores contínuos da classe positiva (Maligno) para o cálculo da ROC-AUC.

    Prioriza ``decision_function`` (ex.: SVM sem calibração de probabilidades) e recorre a
    ``predict_proba`` (ex.: KNN, Árvore). Retorna ``None`` se nenhum dos dois existir.
    """
    classes = list(getattr(estimator, "classes_", LABELS))
    if POSITIVE_LABEL not in classes or len(classes) != 2:
        return None

    if hasattr(estimator, "decision_function"):
        scores = np.asarray(estimator.decision_function(X), dtype=np.float64)
        if scores.ndim == 1:
            # Para problemas binários o escore refere-se a classes_[1]
            return scores if classes[1] == POSITIVE_LABEL else -scores
    if hasattr(estimator, "predict_proba"):
        proba = np.asarray(estimator.predict_proba(X), dtype=np.float64)
        return proba[:, classes.index(POSITIVE_LABEL)]
    return None


def compute_metrics(
    y_true: TargetLike,
    y_pred: TargetLike,
    y_score: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Calcula as métricas obrigatórias e a matriz de confusão de um conjunto de predições.

    Parameters
    ----------
    y_true, y_pred : array-like de rótulos em {0, 1}
    y_score : array-like de escores contínuos da classe positiva, optional
        Sem escores (ou com apenas uma classe em ``y_true``) a ROC-AUC é ``NaN``.

    Returns
    -------
    dict
        ``accuracy``, ``precision_macro``, ``recall_macro``, ``f1_macro``, ``roc_auc`` e
        ``confusion_matrix`` (``np.ndarray`` 2x2 com ordem de rótulos ``[0, 1]``).
    """
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    if y_true_arr.shape != y_pred_arr.shape:
        raise ValueError(
            f"y_true e y_pred com tamanhos diferentes: {y_true_arr.shape} vs {y_pred_arr.shape}."
        )

    roc_auc = float("nan")
    if y_score is not None and np.unique(y_true_arr).size == 2:
        roc_auc = float(roc_auc_score(y_true_arr, np.asarray(y_score, dtype=np.float64)))

    return {
        "accuracy": float(accuracy_score(y_true_arr, y_pred_arr)),
        "precision_macro": float(
            precision_score(y_true_arr, y_pred_arr, labels=LABELS, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_true_arr, y_pred_arr, labels=LABELS, average="macro", zero_division=0)
        ),
        "f1_macro": float(
            f1_score(y_true_arr, y_pred_arr, labels=LABELS, average="macro", zero_division=0)
        ),
        "roc_auc": roc_auc,
        "confusion_matrix": confusion_matrix(y_true_arr, y_pred_arr, labels=LABELS),
    }


def _subset(X: Any, idx: np.ndarray) -> Any:
    """Seleciona linhas por posição em ``DataFrame``/``Series`` ou ``ndarray``."""
    if isinstance(X, (pd.DataFrame, pd.Series)):
        return X.iloc[idx]
    return np.asarray(X)[idx]


# ---------------------------------------------------------------------------
# Validação cruzada e teste final
# ---------------------------------------------------------------------------
@dataclass
class CVResult:
    """Resultado da validação cruzada estratificada (somente partição de treino)."""

    fold_metrics: pd.DataFrame
    confusion_matrix: np.ndarray
    estimators: List[BaseEstimator] = field(default_factory=list)

    @property
    def mean(self) -> pd.Series:
        """Média das métricas nos folds."""
        return self.fold_metrics[METRICS].mean()

    @property
    def std(self) -> pd.Series:
        """Desvio-padrão amostral (``ddof=1``) das métricas nos folds."""
        return self.fold_metrics[METRICS].std(ddof=1)


def cross_validate_model(
    estimator: BaseEstimator,
    X_train: ArrayLike,
    y_train: TargetLike,
    cv_splits: CVSplits,
    return_estimators: bool = False,
) -> CVResult:
    """Avalia um ``Pipeline`` nas partições fixas da validação cruzada (somente treino).

    Em cada fold, um **clone não ajustado** do estimador é treinado apenas com o fold de
    treino e avaliado no fold de validação; logo, o pré-processamento interno do
    ``Pipeline`` nunca observa as amostras de validação nem o conjunto de teste.

    Parameters
    ----------
    estimator : BaseEstimator
        Normalmente o ``Pipeline`` de :func:`src.supervised.preprocess.build_pipeline`.
    X_train, y_train
        Partição de treino (o conjunto de teste não é aceito aqui por construção).
    cv_splits : list[(idx_treino, idx_validacao)]
        Índices posicionais de :func:`src.supervised.preprocess.get_cv_splits`.
    return_estimators : bool, default=False
        Se ``True``, guarda os estimadores ajustados em cada fold (útil para auditoria).

    Returns
    -------
    CVResult
        Métricas por fold, matriz de confusão agregada (soma dos folds de validação — cada
        amostra de treino aparece exatamente uma vez) e, opcionalmente, os estimadores.
    """
    splits = list(cv_splits)
    if len(splits) < 2:
        raise ValueError("A validação cruzada requer ao menos 2 partições.")

    y_arr = np.asarray(y_train)
    rows: List[Dict[str, Any]] = []
    total_cm = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    fitted: List[BaseEstimator] = []

    for fold, (tr_idx, val_idx) in enumerate(splits, start=1):
        tr_idx = np.asarray(tr_idx)
        val_idx = np.asarray(val_idx)
        if np.intersect1d(tr_idx, val_idx).size:
            raise AssertionError(f"Fold {fold}: índices de treino e validação se sobrepõem.")

        model = clone(estimator)
        model.fit(_subset(X_train, tr_idx), y_arr[tr_idx])
        X_val = _subset(X_train, val_idx)
        y_pred = model.predict(X_val)
        metrics = compute_metrics(y_arr[val_idx], y_pred, get_positive_scores(model, X_val))

        total_cm += metrics.pop("confusion_matrix")
        rows.append({"fold": fold, **metrics})
        if return_estimators:
            fitted.append(model)

    return CVResult(fold_metrics=pd.DataFrame(rows), confusion_matrix=total_cm, estimators=fitted)


def evaluate_on_test(
    estimator: BaseEstimator,
    X_train: ArrayLike,
    y_train: TargetLike,
    X_test: ArrayLike,
    y_test: TargetLike,
) -> Dict[str, Any]:
    """Reajusta um clone do estimador em **todo o treino** e avalia uma única vez no teste.

    Deve ser chamada somente após a escolha dos hiperparâmetros por validação cruzada.

    Returns
    -------
    dict
        Métricas de :func:`compute_metrics` mais ``estimator`` (modelo final ajustado),
        ``y_pred`` e ``y_score``.
    """
    model = clone(estimator)
    model.fit(X_train, np.asarray(y_train))
    y_pred = model.predict(X_test)
    y_score = get_positive_scores(model, X_test)
    metrics = compute_metrics(y_test, y_pred, y_score)
    metrics.update({"estimator": model, "y_pred": np.asarray(y_pred), "y_score": y_score})
    return metrics


@dataclass
class ModelEvaluation:
    """Avaliação completa de um modelo: CV (treino) e Teste Final, mantidos separados."""

    name: str
    cv: CVResult
    test_metrics: Dict[str, float]
    test_confusion_matrix: np.ndarray
    final_estimator: BaseEstimator
    params: Dict[str, Any] = field(default_factory=dict)

    @property
    def cv_confusion_matrix(self) -> np.ndarray:
        """Matriz de confusão agregada dos 5 folds de validação."""
        return self.cv.confusion_matrix

    def to_row(self) -> Dict[str, Any]:
        """Linha da tabela comparativa (prefixos ``cv_`` e ``test_`` explícitos)."""
        row: Dict[str, Any] = {"modelo": self.name}
        for metric in METRICS:
            row[f"cv_{metric}_mean"] = float(self.cv.mean[metric])
            row[f"cv_{metric}_std"] = float(self.cv.std[metric])
        for metric in METRICS:
            row[f"test_{metric}"] = float(self.test_metrics[metric])
        return row


def evaluate_model(
    name: str,
    estimator: BaseEstimator,
    X_train: ArrayLike,
    y_train: TargetLike,
    X_test: ArrayLike,
    y_test: TargetLike,
    cv_splits: CVSplits,
    params: Optional[Dict[str, Any]] = None,
) -> ModelEvaluation:
    """Executa o protocolo completo de um modelo: CV de 5 folds no treino + teste final."""
    cv_result = cross_validate_model(estimator, X_train, y_train, cv_splits)
    test = evaluate_on_test(estimator, X_train, y_train, X_test, y_test)
    return ModelEvaluation(
        name=name,
        cv=cv_result,
        test_metrics={metric: float(test[metric]) for metric in METRICS},
        test_confusion_matrix=test["confusion_matrix"],
        final_estimator=test["estimator"],
        params=dict(params or {}),
    )


# ---------------------------------------------------------------------------
# Tabelas e figuras
# ---------------------------------------------------------------------------
def build_results_table(evaluations: Iterable[ModelEvaluation]) -> pd.DataFrame:
    """Tabela numérica comparativa: ``cv_<métrica>_mean``, ``cv_<métrica>_std`` e ``test_<métrica>``."""
    rows = [ev.to_row() for ev in evaluations]
    if not rows:
        raise ValueError("Nenhuma avaliação informada para compor a tabela de resultados.")
    return pd.DataFrame(rows)


def format_results_table(results: pd.DataFrame, decimals: int = 4) -> pd.DataFrame:
    """Tabela legível para o relatório: CV como ``média ± dp`` e Teste em colunas separadas."""
    formatted: Dict[str, Any] = {"Modelo": results["modelo"].tolist()}
    for metric in METRICS:
        mean = results[f"cv_{metric}_mean"]
        std = results[f"cv_{metric}_std"]
        formatted[f"CV {METRIC_LABELS[metric]}"] = [
            f"{m:.{decimals}f} ± {s:.{decimals}f}" for m, s in zip(mean, std)
        ]
    for metric in METRICS:
        formatted[f"Teste {METRIC_LABELS[metric]}"] = [
            f"{v:.{decimals}f}" for v in results[f"test_{metric}"]
        ]
    return pd.DataFrame(formatted)


def confusion_matrix_to_frame(cm: np.ndarray) -> pd.DataFrame:
    """Converte a matriz 2x2 em ``DataFrame`` rotulado (linhas = real, colunas = previsto)."""
    names = [CLASS_NAMES[label] for label in LABELS]
    return pd.DataFrame(
        np.asarray(cm),
        index=[f"Real: {n}" for n in names],
        columns=[f"Previsto: {n}" for n in names],
    )


def save_results_tables(
    evaluations: Sequence[ModelEvaluation],
    tables_dir: Union[str, Path],
    prefix: str = "p1",
) -> Dict[str, Path]:
    """Salva as tabelas de resultados (CV e Teste) e as métricas por fold em CSV/Markdown."""
    out_dir = Path(tables_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    results = build_results_table(evaluations)
    formatted = format_results_table(results)
    folds = pd.concat(
        [ev.cv.fold_metrics.assign(modelo=ev.name) for ev in evaluations], ignore_index=True
    )[["modelo", "fold"] + METRICS]

    paths = {
        "results_csv": out_dir / f"{prefix}_results.csv",
        "results_md": out_dir / f"{prefix}_results.md",
        "cv_folds_csv": out_dir / f"{prefix}_cv_fold_metrics.csv",
    }
    results.to_csv(paths["results_csv"], index=False)
    paths["results_md"].write_text(_to_markdown(formatted), encoding="utf-8")
    folds.to_csv(paths["cv_folds_csv"], index=False)
    return paths


def _to_markdown(df: pd.DataFrame) -> str:
    """Converte um ``DataFrame`` em tabela Markdown sem depender do pacote ``tabulate``."""
    header = "| " + " | ".join(str(c) for c in df.columns) + " |"
    sep = "| " + " | ".join(":---" if i == 0 else "---:" for i in range(df.shape[1])) + " |"
    body = ["| " + " | ".join(str(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join([header, sep, *body]) + "\n"


def plot_confusion_matrix(
    cm: np.ndarray,
    title: str,
    ax: Optional[Any] = None,
    normalize: bool = False,
) -> Any:
    """Desenha uma matriz de confusão 2x2 anotada com contagens (e % por linha, se ``normalize``)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots(figsize=(4.2, 3.6))

    cm_arr = np.asarray(cm, dtype=np.float64)
    row_sums = cm_arr.sum(axis=1, keepdims=True)
    shown = np.divide(cm_arr, row_sums, out=np.zeros_like(cm_arr), where=row_sums > 0) if normalize else cm_arr

    ax.imshow(shown, cmap="Blues", vmin=0.0, vmax=1.0 if normalize else max(float(shown.max()), 1.0))
    names = ["Benigno (0)", "Maligno (1)"]
    ax.set_xticks(range(len(LABELS)), labels=names)
    ax.set_yticks(range(len(LABELS)), labels=names)
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe real")
    ax.set_title(title, fontweight="bold")

    threshold = (1.0 if normalize else float(shown.max())) / 2.0
    for i in range(len(LABELS)):
        for j in range(len(LABELS)):
            text = f"{int(cm_arr[i, j])}"
            if normalize:
                text += f"\n({shown[i, j]:.1%})"
            ax.text(
                j,
                i,
                text,
                ha="center",
                va="center",
                color="white" if shown[i, j] > threshold else "black",
                fontsize=11,
            )
    return ax


def plot_confusion_matrices(
    evaluations: Sequence[ModelEvaluation],
    output_path: Optional[Union[str, Path]] = None,
    normalize: bool = True,
) -> Any:
    """Grade de matrizes de confusão: linha superior = CV agregada, inferior = Teste Final."""
    import matplotlib.pyplot as plt

    evaluations = list(evaluations)
    if not evaluations:
        raise ValueError("Nenhuma avaliação informada para plotar matrizes de confusão.")

    n = len(evaluations)
    fig, axes = plt.subplots(2, n, figsize=(4.2 * n, 7.4), squeeze=False)
    for col, ev in enumerate(evaluations):
        plot_confusion_matrix(ev.cv_confusion_matrix, f"{ev.name}\nCV (5 folds)", axes[0, col], normalize)
        plot_confusion_matrix(ev.test_confusion_matrix, f"{ev.name}\nTeste Final", axes[1, col], normalize)
    fig.tight_layout()

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=300, bbox_inches="tight")
        plt.close(fig)
    return fig
