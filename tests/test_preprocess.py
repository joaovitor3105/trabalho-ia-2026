"""Testes do particionamento, dos Pipelines sem *data leakage* e do protocolo de CV (Parte 1)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.optimization.problem import FeatureSelectionProblem
from src.supervised.preprocess import (
    CV_SPLITS,
    FEATURE_NAMES,
    SEED,
    TEST_SIZE,
    build_pipeline,
    build_preprocessor,
    build_processed_dataset,
    check_no_overlap,
    get_cv,
    get_cv_splits,
    load_dataset,
    main,
    make_pipeline_variants,
    prepare_data,
    split_train_test,
    summarize_cv_folds,
    summarize_split,
)


@pytest.fixture(scope="module")
def data():
    return prepare_data()


# ---------------------------------------------------------------------------
# Carga da base
# ---------------------------------------------------------------------------
def test_protocol_constants() -> None:
    assert SEED == 42
    assert TEST_SIZE == 0.20
    assert CV_SPLITS == 5


def test_load_dataset_shapes_and_types() -> None:
    X, y = load_dataset()
    assert X.shape == (569, 30)
    assert list(X.columns) == FEATURE_NAMES
    assert all(dtype == np.float64 for dtype in X.dtypes)
    assert y.name == "target"
    assert set(np.unique(y)) == {0, 1}
    assert int(y.sum()) == 212 and int((y == 0).sum()) == 357


def test_processed_csv_matches_raw_reconstruction(tmp_path) -> None:
    """A base limpa versionada é exatamente a reconstruída a partir de wdbc.data."""
    rebuilt = build_processed_dataset(processed_path=tmp_path / "clean.csv", save=True)
    X, y = load_dataset()
    pd.testing.assert_frame_equal(rebuilt[FEATURE_NAMES], X)
    pd.testing.assert_series_equal(rebuilt["target"], y)
    X2, y2 = load_dataset(tmp_path / "clean.csv")
    pd.testing.assert_frame_equal(X2, X)
    pd.testing.assert_series_equal(y2, y)


def test_load_dataset_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        load_dataset(tmp_path / "inexistente.csv")


# ---------------------------------------------------------------------------
# Particionamento treino/teste
# ---------------------------------------------------------------------------
def test_split_is_stratified_disjoint_and_complete(data) -> None:
    assert data.X_train.shape == (455, 30)
    assert data.X_test.shape == (114, 30)
    assert len(data.y_train) == 455 and len(data.y_test) == 114

    train_idx, test_idx = set(data.X_train.index), set(data.X_test.index)
    assert not train_idx & test_idx
    assert train_idx | test_idx == set(range(569))
    assert list(data.X_train.index) == list(data.y_train.index)
    assert list(data.X_test.index) == list(data.y_test.index)

    # Proporção de malignos preservada (37,26% na base completa)
    full_rate = 212 / 569
    assert abs(data.y_train.mean() - full_rate) < 0.01
    assert abs(data.y_test.mean() - full_rate) < 0.01


def test_split_is_deterministic() -> None:
    X, y = load_dataset()
    a = split_train_test(X, y)
    b = split_train_test(X, y)
    for part_a, part_b in zip(a, b):
        assert list(part_a.index) == list(part_b.index)
    c = split_train_test(X, y, seed=7)
    assert list(c[0].index) != list(a[0].index)


def test_split_matches_part2_problem_partition(data) -> None:
    """Parte 1 e Parte 2 usam exatamente o mesmo treino/teste (teste isolado em ambas)."""
    problem = FeatureSelectionProblem(seed=SEED, max_evaluations=None)
    np.testing.assert_array_equal(problem.X_train, data.X_train.to_numpy())
    np.testing.assert_array_equal(problem.X_test, data.X_test.to_numpy())
    np.testing.assert_array_equal(problem.y_train, data.y_train.to_numpy())
    np.testing.assert_array_equal(problem.y_test, data.y_test.to_numpy())


def test_split_rejects_invalid_test_size() -> None:
    X, y = load_dataset()
    with pytest.raises(ValueError):
        split_train_test(X, y, test_size=1.5)


def test_check_no_overlap() -> None:
    check_no_overlap([0, 1, 2], [3, 4])
    with pytest.raises(AssertionError):
        check_no_overlap([0, 1, 2], [2, 3])


# ---------------------------------------------------------------------------
# Validação cruzada
# ---------------------------------------------------------------------------
def test_cv_configuration() -> None:
    cv = get_cv()
    assert cv.n_splits == 5
    assert cv.shuffle is True
    assert cv.random_state == 42


def test_cv_splits_partition_training_set(data) -> None:
    splits = data.cv_splits
    assert len(splits) == 5
    n = len(data.y_train)
    all_val = np.concatenate([val for _, val in splits])
    assert np.array_equal(np.sort(all_val), np.arange(n))  # cada amostra validada uma vez
    y = data.y_train.to_numpy()
    for tr, val in splits:
        assert np.intersect1d(tr, val).size == 0
        assert tr.size + val.size == n
        assert abs(y[val].mean() - y.mean()) < 0.02  # estratificação


def test_cv_splits_are_identical_across_calls(data) -> None:
    """Os 5 modelos recebem exatamente as mesmas partições."""
    again = get_cv_splits(data.X_train, data.y_train)
    for (tr_a, val_a), (tr_b, val_b) in zip(data.cv_splits, again):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(val_a, val_b)
    expected = list(get_cv().split(data.X_train, data.y_train))
    for (tr_a, val_a), (tr_b, val_b) in zip(data.cv_splits, expected):
        assert np.array_equal(tr_a, tr_b)
        assert np.array_equal(val_a, val_b)


def test_cv_splits_never_touch_test_set(data) -> None:
    """Os índices de CV são posicionais sobre o treino e mapeiam apenas linhas de treino."""
    test_rows = set(data.X_test.index)
    for tr, val in data.cv_splits:
        assert not set(data.X_train.index[tr]) & test_rows
        assert not set(data.X_train.index[val]) & test_rows


# ---------------------------------------------------------------------------
# Pipelines
# ---------------------------------------------------------------------------
def test_pipeline_structure_with_and_without_scaling() -> None:
    scaled = build_pipeline(KNeighborsClassifier(), scale=True)
    unscaled = build_pipeline(KNeighborsClassifier(), scale=False)

    for pipe in (scaled, unscaled):
        assert isinstance(pipe, Pipeline)
        assert list(pipe.named_steps) == ["preprocessor", "classifier"]
        assert isinstance(pipe.named_steps["preprocessor"], ColumnTransformer)

    scaled_steps = scaled.named_steps["preprocessor"].transformers[0][1].named_steps
    unscaled_steps = unscaled.named_steps["preprocessor"].transformers[0][1].named_steps
    assert list(scaled_steps) == ["imputer", "scaler"]
    assert list(unscaled_steps) == ["imputer"]
    assert scaled_steps["imputer"].strategy == "median"


def test_make_pipeline_variants_differ_only_by_scaler() -> None:
    variants = make_pipeline_variants(KNeighborsClassifier(n_neighbors=7))
    assert set(variants) == {"com_escalonamento", "sem_escalonamento"}
    for pipe in variants.values():
        assert pipe.named_steps["classifier"].n_neighbors == 7


def test_build_pipeline_clones_estimator() -> None:
    base = KNeighborsClassifier(n_neighbors=3)
    pipe = build_pipeline(base)
    assert pipe.named_steps["classifier"] is not base
    assert pipe.named_steps["classifier"].get_params() == base.get_params()


def test_preprocessor_fitted_only_on_training_data(data) -> None:
    """Média/desvio do scaler vêm exclusivamente do treino (nunca do teste ou da base inteira)."""
    pipe = build_pipeline(KNeighborsClassifier())
    pipe.fit(data.X_train, data.y_train)
    scaler: StandardScaler = pipe.named_steps["preprocessor"].named_transformers_["num"].named_steps["scaler"]

    np.testing.assert_allclose(scaler.mean_, data.X_train.mean().to_numpy())
    np.testing.assert_allclose(scaler.scale_, data.X_train.std(ddof=0).to_numpy())

    X_all = pd.concat([data.X_train, data.X_test])
    assert not np.allclose(scaler.mean_, X_all.mean().to_numpy())


def test_scaled_output_and_feature_names(data) -> None:
    pre = build_preprocessor(scale=True)
    Xt = pre.fit_transform(data.X_train)
    assert isinstance(Xt, pd.DataFrame)
    assert list(Xt.columns) == FEATURE_NAMES
    np.testing.assert_allclose(Xt.mean().to_numpy(), 0.0, atol=1e-10)
    np.testing.assert_allclose(Xt.std(ddof=0).to_numpy(), 1.0, atol=1e-10)

    pre_raw = build_preprocessor(scale=False)
    Xr = pre_raw.fit_transform(data.X_train)
    np.testing.assert_allclose(Xr.to_numpy(), data.X_train.to_numpy())


def test_classifier_sees_original_feature_names(data) -> None:
    pipe = build_pipeline(DecisionTreeClassifier(random_state=SEED, max_depth=2))
    pipe.fit(data.X_train, data.y_train)
    assert list(pipe.named_steps["classifier"].feature_names_in_) == FEATURE_NAMES


def test_imputer_uses_training_medians_only(data) -> None:
    X_train = data.X_train.copy()
    X_test = data.X_test.copy()
    col = "area_worst"
    X_train.iloc[:10, X_train.columns.get_loc(col)] = np.nan
    X_test.iloc[:, X_test.columns.get_loc(col)] = np.nan  # coluna inteira ausente no teste

    pre = build_preprocessor(scale=False)
    pre.fit(X_train)
    imputer = pre.named_transformers_["num"].named_steps["imputer"]
    expected = float(X_train[col].median())  # mediana ignora NaN e usa só o treino
    assert np.isclose(imputer.statistics_[FEATURE_NAMES.index(col)], expected)

    Xt = pre.transform(X_test)
    assert not Xt.isna().any().any()
    assert np.allclose(Xt[col].to_numpy(), expected)


def test_preprocessor_accepts_numpy_arrays(data) -> None:
    pipe = build_pipeline(KNeighborsClassifier())
    pipe.fit(data.X_train.to_numpy(), data.y_train.to_numpy())
    assert pipe.predict(data.X_test.to_numpy()).shape == (114,)


def test_preprocessor_rejects_non_numeric_columns(data) -> None:
    X_bad = data.X_train.copy()
    X_bad["texto"] = "a"
    with pytest.raises(ValueError):
        build_preprocessor().fit(X_bad)


def test_grid_search_with_shared_splits(data) -> None:
    """Integração: busca de hiperparâmetros só no treino, com as partições compartilhadas."""
    search = GridSearchCV(
        build_pipeline(KNeighborsClassifier()),
        param_grid={"classifier__n_neighbors": [3, 5]},
        scoring="f1_macro",
        cv=data.cv_splits,
    )
    search.fit(data.X_train, data.y_train)
    assert search.best_params_["classifier__n_neighbors"] in (3, 5)
    assert search.n_splits_ == 5


# ---------------------------------------------------------------------------
# Tabelas do protocolo
# ---------------------------------------------------------------------------
def test_summaries(data) -> None:
    split_df = summarize_split(data)
    assert split_df["particao"].tolist() == ["completa", "treino", "teste"]
    assert split_df["n_amostras"].tolist() == [569, 455, 114]
    assert split_df["n_maligno"].tolist() == [212, 170, 42]

    folds_df = summarize_cv_folds(data)
    assert len(folds_df) == 5
    assert (folds_df["n_treino"] + folds_df["n_validacao"] == 455).all()


def test_main_writes_tables(tmp_path, capsys) -> None:
    main(tables_dir=tmp_path)
    assert (tmp_path / "p1_split_summary.csv").exists()
    assert (tmp_path / "p1_cv_folds.csv").exists()
    assert "StratifiedKFold" in capsys.readouterr().out
