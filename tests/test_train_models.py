"""Testes da busca de hiperparâmetros e avaliação dos 5 classificadores da Parte 1 (issues #3 e #4)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from src.supervised.evaluate import METRICS, cross_validate_model, get_scoring
from src.supervised.preprocess import DataSplit, build_pipeline, prepare_data
from src.supervised.train_models import (
    SCALED,
    UNSCALED,
    ModelSpec,
    export_decision_tree,
    export_ensemble_analysis,
    format_params,
    get_classic_model_specs,
    get_ensemble_model_specs,
    get_model_specs,
    run_experiment,
    save_experiment,
    select_best_index,
    tune_model,
)


@pytest.fixture(scope="module")
def data() -> DataSplit:
    return prepare_data()


def small_specs() -> list:
    """Grades reduzidas (mesma estrutura das oficiais para os 5 modelos) para manter os testes rápidos."""
    return [
        ModelSpec("decision_tree", "Árvore de Decisão", DecisionTreeClassifier(random_state=42),
                  {"criterion": ["gini", "entropy"], "max_depth": [2, 4, None]}, variants=(UNSCALED,)),
        ModelSpec("knn", "KNN", KNeighborsClassifier(), {"n_neighbors": [3, 7]}, variants=(SCALED, UNSCALED)),
        ModelSpec("svm", "SVM", SVC(), {"kernel": ["linear", "rbf"], "C": [0.1, 1.0]}, variants=(SCALED,)),
        ModelSpec("random_forest", "Random Forest", RandomForestClassifier(random_state=42),
                  {"n_estimators": [10, 25], "max_depth": [3, None], "max_features": ["sqrt", "log2"]},
                  variants=(UNSCALED,)),
        ModelSpec("adaboost", "AdaBoost", AdaBoostClassifier(random_state=42),
                  {"n_estimators": [10, 25], "learning_rate": [0.1, 1.0]},
                  variants=(UNSCALED,)),
    ]


@pytest.fixture(scope="module")
def experiment(data):
    return run_experiment(data, specs=small_specs(), verbose=False)


# ---------------------------------------------------------------------------
# Especificações (critérios de aceite das issues #3 e #4)
# ---------------------------------------------------------------------------
def test_classic_specs_cover_acceptance_criteria() -> None:
    specs = {s.key: s for s in get_classic_model_specs()}
    assert set(specs) == {"decision_tree", "knn", "svm"}

    dt = specs["decision_tree"]
    assert isinstance(dt.estimator, DecisionTreeClassifier)
    assert dt.param_grid["criterion"] == ["gini", "entropy"]
    assert len(dt.param_grid["max_depth"]) >= 3 and None in dt.param_grid["max_depth"]
    assert dt.estimator.random_state == 42

    knn = specs["knn"]
    assert isinstance(knn.estimator, KNeighborsClassifier)
    assert knn.param_grid["n_neighbors"] == [3, 5, 7, 11, 15]
    assert set(knn.variants) == {SCALED, UNSCALED}

    svm = specs["svm"]
    assert isinstance(svm.estimator, SVC)
    assert svm.param_grid["kernel"] == ["linear", "rbf"]
    assert svm.param_grid["C"] == [0.1, 1.0, 10.0]
    assert set(svm.variants) == {SCALED, UNSCALED}


def test_ensemble_specs_cover_acceptance_criteria() -> None:
    specs = {s.key: s for s in get_ensemble_model_specs()}
    assert set(specs) == {"random_forest", "adaboost"}

    rf = specs["random_forest"]
    assert isinstance(rf.estimator, RandomForestClassifier)
    assert len(rf.param_grid["n_estimators"]) >= 3
    assert "max_depth" in rf.param_grid and len(rf.param_grid["max_depth"]) >= 3
    assert "max_features" in rf.param_grid and len(rf.param_grid["max_features"]) >= 2
    assert rf.estimator.random_state == 42

    ab = specs["adaboost"]
    assert isinstance(ab.estimator, AdaBoostClassifier)
    assert len(ab.param_grid["n_estimators"]) >= 3
    assert len(ab.param_grid["learning_rate"]) >= 3
    assert ab.estimator.random_state == 42

    assert [s.key for s in get_model_specs()] == [
        "decision_tree",
        "knn",
        "svm",
        "random_forest",
        "adaboost",
    ]


def test_model_spec_validation() -> None:
    with pytest.raises(ValueError):
        ModelSpec("x", "X", KNeighborsClassifier(), {"k_inexistente": [1]})
    with pytest.raises(ValueError):
        ModelSpec("x", "X", KNeighborsClassifier(), {"n_neighbors": [1]}, variants=("outra",))
    spec = ModelSpec("x", "X", SVC(), {"kernel": ["linear", "rbf"], "C": [1, 2, 3]})
    assert spec.n_configs == 6
    assert set(spec.pipeline_grid) == {"classifier__kernel", "classifier__C"}


def test_helpers() -> None:
    assert select_best_index([0.9, 0.95, 0.95, 0.94]) == 1  # empate → primeira ocorrência
    assert select_best_index([0.9, 0.9 + 1e-14]) == 0       # ruído numérico não desempata
    assert format_params({"classifier__C": 10.0, "classifier__max_depth": None}) == "C=10.0, max_depth=None"


# ---------------------------------------------------------------------------
# Busca em grade
# ---------------------------------------------------------------------------
def test_tune_model_matches_gridsearch_and_selects_by_cv_f1(data) -> None:
    spec = ModelSpec("knn", "KNN", KNeighborsClassifier(), {"n_neighbors": [3, 5, 7]}, variants=(SCALED, UNSCALED))
    tuning = tune_model(spec, data.X_train, data.y_train, data.cv_splits)

    table = tuning.cv_table
    assert len(table) == 6
    assert set(table["escalonamento"]) == {SCALED, UNSCALED}
    assert table["selecionado"].sum() == 1
    assert table.groupby("escalonamento")["melhor_da_variante"].sum().tolist() == [1, 1]

    for variant in (SCALED, UNSCALED):
        ref = GridSearchCV(
            build_pipeline(KNeighborsClassifier(), scale=variant == SCALED),
            {"classifier__n_neighbors": [3, 5, 7]},
            scoring=get_scoring(),
            refit="f1_macro",
            cv=data.cv_splits,
        ).fit(data.X_train, data.y_train)
        sub = table[table["escalonamento"] == variant]
        np.testing.assert_allclose(sub["cv_f1_macro_mean"], ref.cv_results_["mean_test_f1_macro"])
        assert tuning.best_params[variant]["n_neighbors"] == ref.best_params_["classifier__n_neighbors"]

    best_overall = table.loc[table["cv_f1_macro_mean"].idxmax()]
    selected = table[table["selecionado"]].iloc[0]
    assert np.isclose(selected["cv_f1_macro_mean"], best_overall["cv_f1_macro_mean"])
    assert tuning.best_variant == selected["escalonamento"]


def test_tuning_std_is_sample_std_consistent_with_evaluate(data) -> None:
    spec = ModelSpec("knn", "KNN", KNeighborsClassifier(), {"n_neighbors": [5]}, variants=(SCALED,))
    tuning = tune_model(spec, data.X_train, data.y_train, data.cv_splits)
    cv = cross_validate_model(build_pipeline(KNeighborsClassifier(n_neighbors=5)), data.X_train,
                              data.y_train, data.cv_splits)
    row = tuning.cv_table.iloc[0]
    for metric in METRICS:
        assert np.isclose(row[f"cv_{metric}_mean"], cv.mean[metric])
        assert np.isclose(row[f"cv_{metric}_std"], cv.std[metric])


def test_best_pipeline_is_unfitted_and_configured(data) -> None:
    spec = ModelSpec("svm", "SVM", SVC(), {"kernel": ["linear", "rbf"], "C": [1.0]}, variants=(SCALED,))
    tuning = tune_model(spec, data.X_train, data.y_train, data.cv_splits)
    pipe = tuning.best_pipeline
    assert not hasattr(pipe.named_steps["classifier"], "support_")
    assert pipe.named_steps["classifier"].kernel == tuning.best_params[SCALED]["kernel"]
    assert "scaler" in pipe.named_steps["preprocessor"].transformers[0][1].named_steps


def test_selection_never_uses_test_set(data, experiment) -> None:
    """Corromper completamente o conjunto de teste não altera nenhuma escolha de hiperparâmetros."""
    rng = np.random.default_rng(0)
    corrupted = DataSplit(
        X_train=data.X_train,
        X_test=pd.DataFrame(rng.normal(size=data.X_test.shape), columns=data.X_test.columns,
                            index=data.X_test.index),
        y_train=data.y_train,
        y_test=1 - data.y_test,
        cv_splits=data.cv_splits,
        feature_names=data.feature_names,
    )
    other = run_experiment(corrupted, specs=small_specs(), verbose=False)
    for key, tuning in experiment.tunings.items():
        assert other.tunings[key].best_params == tuning.best_params
        assert other.tunings[key].best_variant == tuning.best_variant
        pd.testing.assert_frame_equal(other.tunings[key].cv_table.drop(columns="_params"),
                                      tuning.cv_table.drop(columns="_params"))
        # As métricas de CV são idênticas; só as de teste mudam
        pd.testing.assert_frame_equal(other.evaluations[key].cv.fold_metrics,
                                      experiment.evaluations[key].cv.fold_metrics)


# ---------------------------------------------------------------------------
# Experimento e artefatos
# ---------------------------------------------------------------------------
def test_experiment_results(experiment) -> None:
    assert list(experiment.evaluations) == ["decision_tree", "knn", "svm", "random_forest", "adaboost"]
    for key, ev in experiment.evaluations.items():
        tuning = experiment.tunings[key]
        assert ev.params["escalonamento"] == tuning.best_variant
        assert ev.test_confusion_matrix.sum() == 114
        assert ev.cv_confusion_matrix.sum() == 455
        selected = tuning.cv_table[tuning.cv_table["selecionado"]].iloc[0]
        assert np.isclose(ev.cv.mean["f1_macro"], selected["cv_f1_macro_mean"])
        assert ev.cv.mean["f1_macro"] > 0.85

    # Comparação de escalonamento apenas para modelos com as duas variantes
    assert set(experiment.scaling_evaluations) == {"knn"}
    scaling = experiment.scaling_table()
    assert scaling["escalonamento"].tolist() == [SCALED, UNSCALED]
    assert scaling["selecionado"].sum() == 1

    best = experiment.best_params_table()
    assert best["modelo"].tolist() == ["Árvore de Decisão", "KNN", "SVM", "Random Forest", "AdaBoost"]
    assert best["n_configuracoes_avaliadas"].tolist() == [6, 4, 4, 8, 4]


def test_experiment_is_reproducible(data, experiment) -> None:
    again = run_experiment(data, specs=small_specs(), verbose=False)
    for key in experiment.tunings:
        pd.testing.assert_frame_equal(again.tunings[key].cv_table.drop(columns="_params"),
                                      experiment.tunings[key].cv_table.drop(columns="_params"))
        assert again.evaluations[key].test_metrics == experiment.evaluations[key].test_metrics


def test_duplicate_spec_keys_rejected(data) -> None:
    spec = small_specs()[1]
    with pytest.raises(ValueError):
        run_experiment(data, specs=[spec, spec], verbose=False)


def test_save_experiment_writes_all_artifacts(tmp_path, experiment) -> None:
    import matplotlib

    matplotlib.use("Agg")
    tables, figures = tmp_path / "tables", tmp_path / "figures"
    paths = save_experiment(experiment, tables, figures, prefix="t")

    expected = {
        tables / "t_tuning_decision_tree.csv", tables / "t_tuning_knn.csv", tables / "t_tuning_svm.csv",
        tables / "t_tuning_random_forest.csv", tables / "t_tuning_adaboost.csv",
        tables / "t_best_params.csv", tables / "t_scaling_comparison.csv", tables / "t_scaling_comparison.md",
        tables / "t_modelos_results.csv", tables / "t_modelos_results.md", tables / "t_modelos_cv_fold_metrics.csv",
        tables / "t_decision_tree_rules.txt", tables / "t_decision_tree_feature_importance.csv",
        tables / "t_ensemble_feature_importance.csv",
        figures / "t_tuning_decision_tree.png", figures / "t_tuning_knn.png", figures / "t_tuning_svm.png",
        figures / "t_tuning_random_forest.png", figures / "t_tuning_adaboost.png",
        figures / "t_confusion_matrices.png", figures / "t_model_comparison.png", figures / "t_decision_tree.png",
        figures / "t_ensemble_feature_importance.png",
    }
    assert expected <= set(paths.values())
    for path in expected:
        assert path.exists() and path.stat().st_size > 0, path

    tuning_csv = pd.read_csv(tables / "t_tuning_knn.csv")
    assert "_params" not in tuning_csv.columns
    assert {"escalonamento", "n_neighbors", "cv_f1_macro_mean", "cv_f1_macro_std", "selecionado"} <= set(tuning_csv)

    results_csv = pd.read_csv(tables / "t_modelos_results.csv")
    assert len(results_csv) == 5
    assert results_csv["modelo"].tolist() == ["Árvore de Decisão", "KNN", "SVM", "Random Forest", "AdaBoost"]

    ens_imp = pd.read_csv(tables / "t_ensemble_feature_importance.csv")
    assert len(ens_imp) == 30
    for col in ("importancia_decision_tree", "importancia_random_forest", "importancia_adaboost"):
        assert col in ens_imp.columns
        assert np.isclose(ens_imp[col].sum(), 1.0)


def test_decision_tree_export(tmp_path, experiment) -> None:
    import matplotlib

    matplotlib.use("Agg")
    ev = experiment.evaluations["decision_tree"]
    paths = export_decision_tree(ev, tmp_path, tmp_path, prefix="dt", max_plot_depth=2)
    rules = paths["rules"].read_text(encoding="utf-8")
    tree = ev.final_estimator.named_steps["classifier"]

    assert "class: 1" in rules or "class: 0" in rules
    root_feature = tree.feature_names_in_[tree.tree_.feature[0]]
    assert f"|--- {root_feature} <=" in rules  # limiar no atributo original (sem escalonamento)
    importance = pd.read_csv(paths["importance"])
    assert importance["importancia"].is_monotonic_decreasing
    assert np.isclose(importance["importancia"].sum(), 1.0)
    assert paths["plot"].exists()
