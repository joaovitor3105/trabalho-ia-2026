"""Testes do módulo de avaliação padronizada da Parte 1 (CV de 5 folds e Teste Final)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.supervised.evaluate import (
    METRICS,
    REFIT_METRIC,
    compute_metrics,
    confusion_matrix_to_frame,
    cross_validate_model,
    evaluate_model,
    evaluate_on_test,
    format_results_table,
    build_results_table,
    get_positive_scores,
    get_scoring,
    plot_confusion_matrices,
    save_results_tables,
)
from src.supervised.preprocess import SEED, build_pipeline, prepare_data


@pytest.fixture(scope="module")
def data():
    return prepare_data()


@pytest.fixture(scope="module")
def knn_eval(data):
    return evaluate_model(
        "KNN (k=5)",
        build_pipeline(KNeighborsClassifier(n_neighbors=5)),
        data.X_train,
        data.y_train,
        data.X_test,
        data.y_test,
        data.cv_splits,
        params={"n_neighbors": 5},
    )


# ---------------------------------------------------------------------------
# Métricas elementares
# ---------------------------------------------------------------------------
def test_compute_metrics_known_example() -> None:
    y_true = [0, 0, 0, 0, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 1, 1, 0, 0]
    y_score = [0.1, 0.2, 0.3, 0.6, 0.9, 0.8, 0.4, 0.35]
    m = compute_metrics(y_true, y_pred, y_score)

    # VN=3, FP=1, FN=2, VP=2
    assert np.array_equal(m["confusion_matrix"], np.array([[3, 1], [2, 2]]))
    assert np.isclose(m["accuracy"], 5 / 8)
    prec0, prec1 = 3 / 5, 2 / 3
    rec0, rec1 = 3 / 4, 2 / 4
    assert np.isclose(m["precision_macro"], (prec0 + prec1) / 2)
    assert np.isclose(m["recall_macro"], (rec0 + rec1) / 2)
    f1_0 = 2 * prec0 * rec0 / (prec0 + rec0)
    f1_1 = 2 * prec1 * rec1 / (prec1 + rec1)
    assert np.isclose(m["f1_macro"], (f1_0 + f1_1) / 2)
    # 16 pares (pos, neg); apenas o par (0.35, 0.6) e (0.4, 0.6) estão invertidos
    assert np.isclose(m["roc_auc"], 14 / 16)


def test_compute_metrics_without_scores_has_nan_auc() -> None:
    m = compute_metrics([0, 1, 1], [0, 1, 0])
    assert np.isnan(m["roc_auc"])
    assert m["confusion_matrix"].shape == (2, 2)


def test_compute_metrics_single_class_is_safe() -> None:
    m = compute_metrics([1, 1, 1], [1, 1, 0], [0.9, 0.8, 0.1])
    assert np.isnan(m["roc_auc"])
    assert np.array_equal(m["confusion_matrix"], np.array([[0, 0], [1, 2]]))


def test_compute_metrics_shape_mismatch() -> None:
    with pytest.raises(ValueError):
        compute_metrics([0, 1], [0, 1, 1])


def test_scoring_dictionary() -> None:
    scoring = get_scoring()
    assert list(scoring) == METRICS
    assert REFIT_METRIC in scoring


def test_positive_scores_for_proba_and_decision_models(data) -> None:
    knn = build_pipeline(KNeighborsClassifier()).fit(data.X_train, data.y_train)
    svm = build_pipeline(SVC(kernel="rbf")).fit(data.X_train, data.y_train)

    s_knn = get_positive_scores(knn, data.X_test)
    s_svm = get_positive_scores(svm, data.X_test)
    assert s_knn is not None and s_svm is not None
    np.testing.assert_allclose(s_knn, knn.predict_proba(data.X_test)[:, 1])
    np.testing.assert_allclose(s_svm, svm.decision_function(data.X_test))
    # Escores positivos do SVM correspondem à predição da classe Maligno (1)
    assert np.array_equal((s_svm > 0).astype(int), svm.predict(data.X_test))


def test_positive_scores_with_negative_label_order() -> None:
    """Se classes_ estiver em ordem diferente, o escore é orientado para a classe 1."""
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([1, 1, 0, 0])
    model = SVC(kernel="linear").fit(X, y)
    model.classes_ = np.array([1, 0])  # simula ordem invertida
    scores = get_positive_scores(model, X)
    np.testing.assert_allclose(scores, -model.decision_function(X))


# ---------------------------------------------------------------------------
# Validação cruzada
# ---------------------------------------------------------------------------
def test_cross_validation_structure(data, knn_eval) -> None:
    cv = knn_eval.cv
    assert list(cv.fold_metrics["fold"]) == [1, 2, 3, 4, 5]
    assert set(METRICS) <= set(cv.fold_metrics.columns)
    for metric in METRICS:
        assert 0.85 <= cv.mean[metric] <= 1.0
        assert np.isclose(cv.mean[metric], cv.fold_metrics[metric].mean())
        assert np.isclose(cv.std[metric], cv.fold_metrics[metric].std(ddof=1))
    # Matriz agregada cobre cada amostra do treino exatamente uma vez
    assert cv.confusion_matrix.sum() == len(data.y_train)
    assert cv.confusion_matrix[1].sum() == int(data.y_train.sum())


def test_cross_validation_matches_sklearn(data) -> None:
    from sklearn.model_selection import cross_validate

    pipe = build_pipeline(KNeighborsClassifier(n_neighbors=5))
    ours = cross_validate_model(pipe, data.X_train, data.y_train, data.cv_splits)
    ref = cross_validate(pipe, data.X_train, data.y_train, cv=data.cv_splits, scoring=get_scoring())
    for metric in METRICS:
        np.testing.assert_allclose(ours.fold_metrics[metric].to_numpy(), ref[f"test_{metric}"])


def test_cross_validation_fits_preprocessing_per_fold(data) -> None:
    """Cada fold ajusta o scaler apenas com seu próprio treino (zero vazamento da validação)."""
    pipe = build_pipeline(KNeighborsClassifier())
    cv = cross_validate_model(pipe, data.X_train, data.y_train, data.cv_splits, return_estimators=True)
    assert len(cv.estimators) == 5
    for model, (tr_idx, val_idx) in zip(cv.estimators, data.cv_splits):
        scaler = model.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
        assert scaler.n_samples_seen_ == len(tr_idx)
        np.testing.assert_allclose(scaler.mean_, data.X_train.iloc[tr_idx].mean().to_numpy())
    # o estimador original permanece não ajustado
    assert not hasattr(pipe.named_steps["classifier"], "classes_")


def test_cross_validation_is_reproducible(data) -> None:
    pipe = build_pipeline(DecisionTreeClassifier(random_state=SEED))
    a = cross_validate_model(pipe, data.X_train, data.y_train, data.cv_splits)
    b = cross_validate_model(pipe, data.X_train, data.y_train, data.cv_splits)
    pd.testing.assert_frame_equal(a.fold_metrics, b.fold_metrics)


def test_cross_validation_rejects_overlapping_folds(data) -> None:
    bad = [(np.arange(0, 300), np.arange(250, 455)), (np.arange(200, 455), np.arange(0, 200))]
    with pytest.raises(AssertionError):
        cross_validate_model(build_pipeline(KNeighborsClassifier()), data.X_train, data.y_train, bad)


def test_cross_validation_accepts_numpy(data) -> None:
    cv = cross_validate_model(
        build_pipeline(KNeighborsClassifier()),
        data.X_train.to_numpy(),
        data.y_train.to_numpy(),
        data.cv_splits,
    )
    assert len(cv.fold_metrics) == 5


# ---------------------------------------------------------------------------
# Teste final e consolidação
# ---------------------------------------------------------------------------
def test_evaluate_on_test_refits_on_full_training(data) -> None:
    pipe = build_pipeline(KNeighborsClassifier())
    res = evaluate_on_test(pipe, data.X_train, data.y_train, data.X_test, data.y_test)
    scaler = res["estimator"].named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]
    assert scaler.n_samples_seen_ == len(data.y_train)
    assert res["confusion_matrix"].sum() == len(data.y_test)
    assert res["y_pred"].shape == (len(data.y_test),)
    assert 0.85 <= res["f1_macro"] <= 1.0


def test_model_evaluation_keeps_cv_and_test_separate(knn_eval) -> None:
    row = knn_eval.to_row()
    assert row["modelo"] == "KNN (k=5)"
    for metric in METRICS:
        assert f"cv_{metric}_mean" in row and f"cv_{metric}_std" in row
        assert f"test_{metric}" in row
    assert knn_eval.test_confusion_matrix.sum() == 114
    assert knn_eval.cv_confusion_matrix.sum() == 455
    assert knn_eval.params == {"n_neighbors": 5}


def test_results_tables_and_files(tmp_path, data, knn_eval) -> None:
    dummy_eval = evaluate_model(
        "Dummy",
        build_pipeline(DummyClassifier(strategy="most_frequent")),
        data.X_train,
        data.y_train,
        data.X_test,
        data.y_test,
        data.cv_splits,
    )
    evaluations = [knn_eval, dummy_eval]
    results = build_results_table(evaluations)
    assert results["modelo"].tolist() == ["KNN (k=5)", "Dummy"]
    # Classificador trivial: acurácia = proporção da classe majoritária e ROC-AUC = 0.5
    assert np.isclose(results.loc[1, "test_accuracy"], 72 / 114)
    assert np.isclose(results.loc[1, "test_roc_auc"], 0.5)

    formatted = format_results_table(results)
    assert formatted.columns[0] == "Modelo"
    assert "±" in formatted["CV F1 Macro"].iloc[0]
    assert "Teste F1 Macro" in formatted.columns

    paths = save_results_tables(evaluations, tmp_path, prefix="teste")
    for path in paths.values():
        assert path.exists()
    folds = pd.read_csv(paths["cv_folds_csv"])
    assert len(folds) == 10
    assert paths["results_md"].read_text(encoding="utf-8").startswith("| Modelo |")

    fig_path = tmp_path / "cm.png"
    plot_confusion_matrices(evaluations, output_path=fig_path)
    assert fig_path.exists() and fig_path.stat().st_size > 0


def test_confusion_matrix_frame_labels() -> None:
    frame = confusion_matrix_to_frame(np.array([[3, 1], [2, 2]]))
    assert frame.index.tolist() == ["Real: Benigno (B)", "Real: Maligno (M)"]
    assert frame.columns.tolist() == ["Previsto: Benigno (B)", "Previsto: Maligno (M)"]
    assert frame.iloc[1, 0] == 2


def test_empty_inputs_raise() -> None:
    with pytest.raises(ValueError):
        build_results_table([])
    with pytest.raises(ValueError):
        plot_confusion_matrices([])
