"""Pré-processamento sem *data leakage* e protocolo de validação da Parte 1.

Este módulo concentra **todas** as decisões de particionamento e pré-processamento da
Parte 1 (Aprendizado Supervisionado e Ensembles), de modo que os cinco classificadores
obrigatórios (Árvore de Decisão, KNN, SVM, Random Forest e AdaBoost) sejam avaliados sob
exatamente o mesmo protocolo:

1. **Carga da base** *Breast Cancer Wisconsin (Diagnostic)* a partir de
   ``data/processed/breast_cancer_clean.csv`` (reconstruída a partir de
   ``data/raw/wdbc.data`` caso não exista).
2. **Particionamento estratificado treino/teste (80%/20%)** com ``stratify=y`` e semente
   fixa ``SEED = 42``, executado **antes de qualquer transformação**. O conjunto de teste
   fica isolado e só é usado na avaliação final de cada modelo já escolhido.
3. **Pré-processamento encapsulado** em ``ColumnTransformer`` + ``Pipeline``
   (``SimpleImputer(strategy="median")`` → ``StandardScaler()`` → classificador). Como o
   pré-processamento faz parte do estimador, toda chamada a ``fit`` (em cada fold da
   validação cruzada, na busca de hiperparâmetros ou no ajuste final) estima mediana,
   média e desvio-padrão **somente com os dados de treino daquele ajuste**.
4. **Variantes com e sem escalonamento** (``scale=True``/``scale=False``) para a comparação
   exigida em KNN e SVM (Seção 3.4 do edital).
5. **Validação cruzada estratificada** ``StratifiedKFold(n_splits=5, shuffle=True,
   random_state=42)`` materializada em uma lista fixa de índices, compartilhada por todos
   os modelos (mesmas partições para os 5 classificadores).

O particionamento treino/teste é idêntico ao utilizado pelo avaliador da Parte 2
(``src/optimization/problem.py``), garantindo que nenhuma das partes tenha acesso ao
conjunto de teste durante a seleção de modelos ou de atributos.

Execução direta (gera as tabelas do protocolo em ``results/tables/``)::

    python -m src.supervised.preprocess
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------------
# Constantes do protocolo experimental (documentadas no README e no relatório)
# ---------------------------------------------------------------------------
SEED: int = 42
TEST_SIZE: float = 0.20
CV_SPLITS: int = 5
TARGET_COLUMN: str = "target"
POSITIVE_LABEL: int = 1  # 1 = Maligno (M), 0 = Benigno (B)
CLASS_NAMES: Dict[int, str] = {0: "Benigno (B)", 1: "Maligno (M)"}

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
RAW_DATA_PATH: Path = PROJECT_ROOT / "data" / "raw" / "wdbc.data"
PROCESSED_DATA_PATH: Path = PROJECT_ROOT / "data" / "processed" / "breast_cancer_clean.csv"
TABLES_DIR: Path = PROJECT_ROOT / "results" / "tables"
FIGURES_DIR: Path = PROJECT_ROOT / "results" / "figures"

BASE_FEATURES: List[str] = [
    "radius",
    "texture",
    "perimeter",
    "area",
    "smoothness",
    "compactness",
    "concavity",
    "concave_points",
    "symmetry",
    "fractal_dimension",
]
FEATURE_NAMES: List[str] = (
    [f"{feat}_mean" for feat in BASE_FEATURES]
    + [f"{feat}_se" for feat in BASE_FEATURES]
    + [f"{feat}_worst" for feat in BASE_FEATURES]
)

CVSplits = List[Tuple[np.ndarray, np.ndarray]]
ArrayLike = Union[pd.DataFrame, np.ndarray]


# ---------------------------------------------------------------------------
# Carga da base de dados
# ---------------------------------------------------------------------------
def build_processed_dataset(
    raw_path: Optional[Union[str, Path]] = None,
    processed_path: Optional[Union[str, Path]] = None,
    save: bool = True,
) -> pd.DataFrame:
    """Reconstrói a base limpa (30 atributos + ``target``) a partir do arquivo bruto da UCI.

    Reproduz exatamente a etapa de limpeza do notebook de EDA: descarta o identificador
    ``id`` (não preditivo) e codifica ``diagnosis`` como ``target`` (``M`` → 1, ``B`` → 0).

    Parameters
    ----------
    raw_path : str | Path, optional
        Caminho para ``wdbc.data`` (sem cabeçalho). Padrão: ``data/raw/wdbc.data``.
    processed_path : str | Path, optional
        Caminho de saída do CSV limpo. Padrão: ``data/processed/breast_cancer_clean.csv``.
    save : bool, default=True
        Se ``True``, grava o CSV limpo em ``processed_path``.

    Returns
    -------
    pd.DataFrame
        Base limpa com as 30 colunas de ``FEATURE_NAMES`` seguidas de ``target``.
    """
    raw = Path(raw_path) if raw_path is not None else RAW_DATA_PATH
    if not raw.exists():
        raise FileNotFoundError(
            f"Arquivo bruto não encontrado em '{raw}'. Baixe 'wdbc.data' do UCI Machine "
            "Learning Repository (ID 17) e salve-o em data/raw/."
        )

    df_raw = pd.read_csv(raw, header=None, names=["id", "diagnosis"] + FEATURE_NAMES)
    unknown = set(df_raw["diagnosis"].unique()) - {"M", "B"}
    if unknown:
        raise ValueError(f"Rótulos de diagnóstico inesperados no arquivo bruto: {sorted(unknown)}")

    df_clean = df_raw[FEATURE_NAMES].copy()
    df_clean[TARGET_COLUMN] = df_raw["diagnosis"].map({"M": 1, "B": 0}).astype(np.int64)

    if save:
        out = Path(processed_path) if processed_path is not None else PROCESSED_DATA_PATH
        out.parent.mkdir(parents=True, exist_ok=True)
        df_clean.to_csv(out, index=False)
    return df_clean


def load_dataset(
    data_path: Optional[Union[str, Path]] = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Carrega a base *Breast Cancer Wisconsin (Diagnostic)* como ``(X, y)``.

    Nenhuma transformação estatística é aplicada aqui (sem imputação ou escalonamento):
    essas etapas pertencem ao ``Pipeline`` e só são ajustadas nos dados de treino.

    Parameters
    ----------
    data_path : str | Path, optional
        CSV limpo. Padrão: ``data/processed/breast_cancer_clean.csv``. Se o arquivo padrão
        não existir, ele é reconstruído a partir de ``data/raw/wdbc.data``.

    Returns
    -------
    X : pd.DataFrame de shape (569, 30)
        Atributos preditores numéricos (``float64``) com os nomes originais.
    y : pd.Series de shape (569,)
        Alvo binário (``1`` = Maligno, ``0`` = Benigno), nome ``"target"``.
    """
    if data_path is not None:
        path = Path(data_path)
        if not path.exists():
            raise FileNotFoundError(f"Arquivo de dados não encontrado em '{path}'.")
        df = pd.read_csv(path)
    elif PROCESSED_DATA_PATH.exists():
        df = pd.read_csv(PROCESSED_DATA_PATH)
    else:
        df = build_processed_dataset(save=True)

    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Coluna-alvo '{TARGET_COLUMN}' ausente no arquivo de dados.")

    feature_cols = [c for c in df.columns if c != TARGET_COLUMN]
    X = df[feature_cols].astype(np.float64)
    y = df[TARGET_COLUMN].astype(np.int64).rename(TARGET_COLUMN)

    labels = set(np.unique(y))
    if not labels <= {0, 1}:
        raise ValueError(f"A variável-alvo deve ser binária em {{0, 1}}; encontrado {sorted(labels)}.")
    return X, y


# ---------------------------------------------------------------------------
# Particionamento treino/teste e validação cruzada
# ---------------------------------------------------------------------------
def split_train_test(
    X: ArrayLike,
    y: Union[pd.Series, np.ndarray],
    test_size: float = TEST_SIZE,
    seed: int = SEED,
) -> Tuple[ArrayLike, ArrayLike, Any, Any]:
    """Separa treino e teste de forma estratificada **antes de qualquer transformação**.

    Usa ``train_test_split(..., stratify=y, random_state=seed)``; com os valores padrão
    (``test_size=0.20``, ``seed=42``) produz 455 amostras de treino e 114 de teste,
    exatamente as mesmas partições usadas pelo avaliador da Parte 2.

    Returns
    -------
    X_train, X_test, y_train, y_test
        Partições no mesmo tipo da entrada (``DataFrame``/``Series`` preservam os índices
        originais das linhas, permitindo auditar a separação).
    """
    if not 0.0 < test_size < 1.0:
        raise ValueError(f"test_size deve estar em (0, 1); recebido {test_size}.")
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=seed)


def get_cv(n_splits: int = CV_SPLITS, seed: int = SEED) -> StratifiedKFold:
    """Retorna o validador ``StratifiedKFold(n_splits=5, shuffle=True, random_state=42)``."""
    return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)


def get_cv_splits(
    X_train: ArrayLike,
    y_train: Union[pd.Series, np.ndarray],
    n_splits: int = CV_SPLITS,
    seed: int = SEED,
) -> CVSplits:
    """Materializa as partições da validação cruzada estratificada em uma lista fixa.

    A lista de pares ``(idx_treino, idx_validacao)`` (índices **posicionais** sobre
    ``X_train``) pode ser passada diretamente como ``cv=`` para ``GridSearchCV``,
    ``cross_validate`` ou para :func:`src.supervised.evaluate.cross_validate_model`,
    garantindo que os 5 classificadores sejam comparados nas mesmas partições.
    """
    cv = get_cv(n_splits=n_splits, seed=seed)
    return [
        (np.asarray(tr, dtype=np.int64), np.asarray(val, dtype=np.int64))
        for tr, val in cv.split(X_train, y_train)
    ]


@dataclass
class DataSplit:
    """Pacote do protocolo da Parte 1 (treino, teste e folds) compartilhado por todos os modelos."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    cv_splits: CVSplits
    feature_names: List[str]
    seed: int = SEED
    test_size: float = TEST_SIZE
    n_splits: int = CV_SPLITS
    metadata: Dict[str, Any] = field(default_factory=dict)


def prepare_data(
    data_path: Optional[Union[str, Path]] = None,
    test_size: float = TEST_SIZE,
    seed: int = SEED,
    n_splits: int = CV_SPLITS,
) -> DataSplit:
    """Executa carga, particionamento estratificado e geração das partições de CV.

    Ponto de entrada recomendado para ``train_models.py``: todos os classificadores devem
    receber o mesmo :class:`DataSplit` para que treino, teste e folds sejam idênticos.
    """
    X, y = load_dataset(data_path)
    X_train, X_test, y_train, y_test = split_train_test(X, y, test_size=test_size, seed=seed)
    check_no_overlap(X_train.index, X_test.index)
    cv_splits = get_cv_splits(X_train, y_train, n_splits=n_splits, seed=seed)
    return DataSplit(
        X_train=X_train,
        X_test=X_test,
        y_train=y_train,
        y_test=y_test,
        cv_splits=cv_splits,
        feature_names=list(X.columns),
        seed=seed,
        test_size=test_size,
        n_splits=n_splits,
        metadata={"n_samples": int(len(y)), "n_features": int(X.shape[1])},
    )


def check_no_overlap(train_index: Sequence[Any], test_index: Sequence[Any]) -> None:
    """Garante que nenhuma amostra esteja simultaneamente no treino e no teste."""
    overlap = set(train_index) & set(test_index)
    if overlap:
        raise AssertionError(
            f"Vazamento de dados: {len(overlap)} amostra(s) presentes no treino e no teste."
        )


# ---------------------------------------------------------------------------
# Pipelines de pré-processamento (sem data leakage)
# ---------------------------------------------------------------------------
def build_preprocessor(
    numeric_features: Optional[Sequence[Union[str, int]]] = None,
    scale: bool = True,
    imputer_strategy: str = "median",
) -> ColumnTransformer:
    """Constrói o ``ColumnTransformer`` de pré-processamento dos atributos numéricos.

    Etapas por coluna numérica:
      - ``SimpleImputer(strategy="median")`` — robusto a *outliers* (vide EDA); a base atual
        não possui valores ausentes, mas a etapa protege o protocolo contra dados novos;
      - ``StandardScaler()`` — apenas quando ``scale=True`` (variante "com escalonamento").

    Parameters
    ----------
    numeric_features : sequência de nomes ou índices, optional
        Colunas numéricas a transformar. Se omitido, todas as colunas numéricas do ``X``
        recebido em ``fit`` são usadas (nomes em ``DataFrame`` ou posições em ``ndarray``).
    scale : bool, default=True
        Inclui (``True``) ou omite (``False``) o ``StandardScaler``.
    imputer_strategy : str, default="median"
        Estratégia do ``SimpleImputer``.

    Returns
    -------
    ColumnTransformer
        Transformador não ajustado com saída em ``DataFrame`` e nomes originais preservados.
    """
    steps: List[Tuple[str, Any]] = [("imputer", SimpleImputer(strategy=imputer_strategy))]
    if scale:
        steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=steps)

    columns: Any = list(numeric_features) if numeric_features is not None else select_numeric_columns
    preprocessor = ColumnTransformer(
        transformers=[("num", numeric_pipeline, columns)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor.set_output(transform="pandas")


def select_numeric_columns(X: ArrayLike) -> List[Union[str, int]]:
    """Seletor de colunas numéricas compatível com ``DataFrame`` e ``ndarray``."""
    if isinstance(X, pd.DataFrame):
        cols = list(X.select_dtypes(include=np.number).columns)
        if len(cols) != X.shape[1]:
            ignored = [c for c in X.columns if c not in cols]
            raise ValueError(f"Colunas não numéricas não suportadas pelo pré-processamento: {ignored}")
        return cols
    return list(range(np.asarray(X).shape[1]))


def build_pipeline(
    estimator: BaseEstimator,
    scale: bool = True,
    numeric_features: Optional[Sequence[Union[str, int]]] = None,
    imputer_strategy: str = "median",
) -> Pipeline:
    """Encapsula pré-processamento + classificador em um único ``Pipeline``.

    O estimador é clonado (não ajustado) para que instâncias distintas não compartilhem
    estado. Os hiperparâmetros do classificador ficam acessíveis com o prefixo
    ``classifier__`` (ex.: ``{"classifier__n_neighbors": [3, 5, 7]}`` em ``GridSearchCV``).

    Estrutura::

        Pipeline([
            ("preprocessor", ColumnTransformer([("num", [SimpleImputer, StandardScaler?], cols)])),
            ("classifier", estimator),
        ])
    """
    return Pipeline(
        steps=[
            (
                "preprocessor",
                build_preprocessor(
                    numeric_features=numeric_features,
                    scale=scale,
                    imputer_strategy=imputer_strategy,
                ),
            ),
            ("classifier", clone(estimator)),
        ]
    )


def make_pipeline_variants(
    estimator: BaseEstimator,
    numeric_features: Optional[Sequence[Union[str, int]]] = None,
) -> Dict[str, Pipeline]:
    """Retorna as variantes ``{"com_escalonamento", "sem_escalonamento"}`` do mesmo modelo.

    Usada na comparação do efeito do escalonamento em KNN e SVM (Seção 3.4): as duas
    variantes diferem **apenas** pela presença do ``StandardScaler``.
    """
    return {
        "com_escalonamento": build_pipeline(estimator, scale=True, numeric_features=numeric_features),
        "sem_escalonamento": build_pipeline(estimator, scale=False, numeric_features=numeric_features),
    }


# ---------------------------------------------------------------------------
# Tabelas de documentação do protocolo
# ---------------------------------------------------------------------------
def _class_row(name: str, y: Union[pd.Series, np.ndarray]) -> Dict[str, Any]:
    y_arr = np.asarray(y)
    n = int(y_arr.size)
    n_pos = int(np.sum(y_arr == POSITIVE_LABEL))
    return {
        "particao": name,
        "n_amostras": n,
        "n_benigno": n - n_pos,
        "n_maligno": n_pos,
        "pct_maligno": round(100.0 * n_pos / n, 2) if n else float("nan"),
    }


def summarize_split(data: DataSplit) -> pd.DataFrame:
    """Tabela com tamanho e proporção de classes da base completa, do treino e do teste."""
    y_all = pd.concat([data.y_train, data.y_test])
    return pd.DataFrame(
        [
            _class_row("completa", y_all),
            _class_row("treino", data.y_train),
            _class_row("teste", data.y_test),
        ]
    )


def summarize_cv_folds(data: DataSplit) -> pd.DataFrame:
    """Tabela com a composição de cada fold da validação cruzada (treino e validação)."""
    y = np.asarray(data.y_train)
    rows = []
    for k, (tr_idx, val_idx) in enumerate(data.cv_splits, start=1):
        tr_row = _class_row("treino_fold", y[tr_idx])
        val_row = _class_row("validacao_fold", y[val_idx])
        rows.append(
            {
                "fold": k,
                "n_treino": tr_row["n_amostras"],
                "n_validacao": val_row["n_amostras"],
                "pct_maligno_treino": tr_row["pct_maligno"],
                "pct_maligno_validacao": val_row["pct_maligno"],
            }
        )
    return pd.DataFrame(rows)


def main(tables_dir: Optional[Union[str, Path]] = None) -> DataSplit:
    """Executa o protocolo, imprime um resumo e salva as tabelas em ``results/tables/``."""
    out_dir = Path(tables_dir) if tables_dir is not None else TABLES_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    data = prepare_data()
    split_df = summarize_split(data)
    folds_df = summarize_cv_folds(data)
    split_df.to_csv(out_dir / "p1_split_summary.csv", index=False)
    folds_df.to_csv(out_dir / "p1_cv_folds.csv", index=False)

    print("=== Parte 1 — Protocolo de pré-processamento e validação ===")
    print(
        f"Semente: {data.seed} | Teste: {data.test_size:.0%} (estratificado) | "
        f"CV: StratifiedKFold(n_splits={data.n_splits}, shuffle=True, random_state={data.seed})"
    )
    print("\nParticionamento treino/teste:")
    print(split_df.to_string(index=False))
    print("\nComposição dos folds da validação cruzada (somente treino):")
    print(folds_df.to_string(index=False))
    try:
        shown_dir: Path = out_dir.resolve().relative_to(PROJECT_ROOT)
    except ValueError:
        shown_dir = out_dir
    print(f"\nTabelas salvas em: {shown_dir}/")
    return data


if __name__ == "__main__":
    main()
