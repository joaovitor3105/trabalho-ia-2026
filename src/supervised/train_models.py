"""Treinamento, ajuste de hiperparâmetros e comparação dos classificadores da Parte 1.

Modelos obrigatórios (issues #3 e #4) — Seção 3.4 do edital:

- **Árvore de Decisão** (``DecisionTreeClassifier``): profundidade máxima (``max_depth``) e
  critério de divisão (``gini`` vs. ``entropy``). Árvores são invariantes a transformações
  monotônicas por atributo, portanto o escalonamento não altera as partições; a árvore é
  treinada **sem** ``StandardScaler`` para que os limiares das regras exportadas fiquem nas
  unidades originais dos atributos.
- **KNN** (``KNeighborsClassifier``): ``k ∈ {3, 5, 7, 11, 15}`` (ímpares, evitando empates
  na votação binária), **com e sem** escalonamento.
- **SVM** (``SVC``): kernels ``linear`` e ``rbf`` × ``C ∈ {0.1, 1, 10}``, **com e sem**
  escalonamento (``gamma="scale"``, padrão do scikit-learn).
- **Random Forest** (``RandomForestClassifier`` — *bagging*): número de árvores
  ``n_estimators ∈ {25, 50, 100, 200}``, profundidade máxima ``max_depth ∈ {3, 5, 8, None}`` e
  subamostragem de atributos por divisão ``max_features ∈ {"sqrt", "log2"}``. Cada árvore é
  ajustada sobre uma amostra *bootstrap* (com reposição) do treino e avalia apenas um
  subconjunto aleatório de atributos em cada nó, descorrelacionando as árvores na presença de
  multicolinearidade e reduzindo a variância por agregação (média das probabilidades / votação).
- **AdaBoost** (``AdaBoostClassifier`` — *boosting*): número de estimadores
  ``n_estimators ∈ {25, 50, 100, 200}`` e taxa de aprendizado
  ``learning_rate ∈ {0.05, 0.1, 0.5, 1.0}``. Os aprendizes fracos (*decision stumps*, árvores
  de profundidade 1) são treinados sequencialmente: a cada rodada, exemplos classificados
  incorretamente recebem peso maior, concentrando os próximos estimadores nos casos difíceis
  próximos à fronteira de decisão e combinando-os por votação ponderada.

Protocolo (definido em :mod:`src.supervised.preprocess` e :mod:`src.supervised.evaluate`):

1. ``GridSearchCV`` sobre o ``Pipeline`` completo (pré-processamento + classificador) com as
   **mesmas 5 partições estratificadas do treino** para todos os modelos e variantes.
2. A configuração escolhida é a de maior **F1 Macro médio na validação cruzada**
   (``REFIT_METRIC``); empates são resolvidos pela ordem da grade e, entre variantes, pela
   ordem ``com_escalonamento`` → ``sem_escalonamento``. **O conjunto de teste nunca participa
   da escolha**: as funções de ajuste recebem apenas ``X_train``/``y_train``.
3. Só depois da escolha cada modelo é reajustado em todo o treino e avaliado uma única vez
   no teste (:func:`src.supervised.evaluate.evaluate_model`).

Execução (gera tabelas em ``results/tables/`` e figuras em ``results/figures/``)::

    python -m src.supervised.train_models      # ou: make part1
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text

from src.supervised.evaluate import (
    METRIC_LABELS,
    METRICS,
    REFIT_METRIC,
    ModelEvaluation,
    build_results_table,
    evaluate_model,
    format_results_table,
    get_scoring,
    plot_confusion_matrices,
    save_results_tables,
    _to_markdown,
)
from src.supervised.preprocess import (
    CLASS_NAMES,
    FIGURES_DIR,
    PROJECT_ROOT,
    SEED,
    TABLES_DIR,
    CVSplits,
    DataSplit,
    build_pipeline,
    prepare_data,
)

ArrayLike = Union[pd.DataFrame, np.ndarray]

SCALED: str = "com_escalonamento"
UNSCALED: str = "sem_escalonamento"
VARIANT_SCALE: Dict[str, bool] = {SCALED: True, UNSCALED: False}
VARIANT_LABELS: Dict[str, str] = {SCALED: "Com escalonamento", UNSCALED: "Sem escalonamento"}

DT_MAX_DEPTHS: List[Optional[int]] = [1, 2, 3, 4, 5, 6, 7, 8, 10, None]
DT_CRITERIA: List[str] = ["gini", "entropy"]
KNN_K_VALUES: List[int] = [3, 5, 7, 11, 15]
SVM_KERNELS: List[str] = ["linear", "rbf"]
SVM_C_VALUES: List[float] = [0.1, 1.0, 10.0]
RF_N_ESTIMATORS: List[int] = [25, 50, 100, 200]
RF_MAX_DEPTHS: List[Optional[int]] = [3, 5, 8, None]
RF_MAX_FEATURES: List[str] = ["sqrt", "log2"]
AB_N_ESTIMATORS: List[int] = [25, 50, 100, 200]
AB_LEARNING_RATES: List[float] = [0.05, 0.1, 0.5, 1.0]


# ---------------------------------------------------------------------------
# Especificação dos modelos
# ---------------------------------------------------------------------------
@dataclass
class ModelSpec:
    """Modelo a ser ajustado: estimador base, grade de hiperparâmetros e variantes de escala.

    ``param_grid`` usa os nomes dos hiperparâmetros **do classificador** (sem o prefixo
    ``classifier__``, que é adicionado automaticamente).
    """

    key: str
    name: str
    estimator: BaseEstimator
    param_grid: Dict[str, List[Any]]
    variants: Tuple[str, ...] = (SCALED,)
    rationale: str = ""

    def __post_init__(self) -> None:
        unknown = [v for v in self.variants if v not in VARIANT_SCALE]
        if not self.variants or unknown:
            raise ValueError(f"Variantes inválidas para '{self.key}': {self.variants}")
        valid = self.estimator.get_params()
        missing = [p for p in self.param_grid if p not in valid]
        if missing:
            raise ValueError(f"Hiperparâmetros inexistentes em {type(self.estimator).__name__}: {missing}")

    @property
    def pipeline_grid(self) -> Dict[str, List[Any]]:
        return {f"classifier__{k}": list(v) for k, v in self.param_grid.items()}

    @property
    def n_configs(self) -> int:
        return int(np.prod([len(v) for v in self.param_grid.values()])) if self.param_grid else 1


def get_classic_model_specs(seed: int = SEED) -> List[ModelSpec]:
    """Árvore de Decisão, KNN e SVM com as grades investigadas na issue #3."""
    return [
        ModelSpec(
            key="decision_tree",
            name="Árvore de Decisão",
            estimator=DecisionTreeClassifier(random_state=seed),
            param_grid={"criterion": DT_CRITERIA, "max_depth": DT_MAX_DEPTHS},
            variants=(UNSCALED,),
            rationale=(
                "Profundidade controla o compromisso viés/variância; gini e entropia medem a "
                "impureza dos nós. Árvores são invariantes ao escalonamento (limiares por atributo)."
            ),
        ),
        ModelSpec(
            key="knn",
            name="KNN",
            estimator=KNeighborsClassifier(),
            param_grid={"n_neighbors": KNN_K_VALUES},
            variants=(SCALED, UNSCALED),
            rationale=(
                "Classificador baseado em distância euclidiana: sem escalonamento, atributos de "
                "grande magnitude (ex.: area_worst ~10^3) dominam o cálculo de vizinhança."
            ),
        ),
        ModelSpec(
            key="svm",
            name="SVM",
            estimator=SVC(),
            param_grid={"kernel": SVM_KERNELS, "C": SVM_C_VALUES},
            variants=(SCALED, UNSCALED),
            rationale=(
                "Kernel linear (fronteira hiperplana) vs. RBF (fronteira não linear); C controla "
                "a regularização (margem suave). O kernel RBF depende de distâncias e a margem "
                "depende da escala dos atributos."
            ),
        ),
    ]


def get_ensemble_model_specs(seed: int = SEED) -> List[ModelSpec]:
    """Random Forest (bagging) e AdaBoost (boosting) com as grades investigadas na issue #4."""
    return [
        ModelSpec(
            key="random_forest",
            name="Random Forest",
            estimator=RandomForestClassifier(random_state=seed),
            param_grid={
                "n_estimators": RF_N_ESTIMATORS,
                "max_depth": RF_MAX_DEPTHS,
                "max_features": RF_MAX_FEATURES,
            },
            variants=(UNSCALED,),
            rationale=(
                "Ensemble por bagging: combina n_estimators árvores treinadas em amostras "
                "bootstrap independentes com subamostragem aleatória de atributos (max_features) "
                "em cada nó e controle de complexidade (max_depth), agregando predições por "
                "votação para reduzir a variância e a correlação entre árvores."
            ),
        ),
        ModelSpec(
            key="adaboost",
            name="AdaBoost",
            estimator=AdaBoostClassifier(random_state=seed),
            param_grid={
                "n_estimators": AB_N_ESTIMATORS,
                "learning_rate": AB_LEARNING_RATES,
            },
            variants=(UNSCALED,),
            rationale=(
                "Ensemble por boosting sequencial: treina aprendizes fracos (stumps de profundidade 1) "
                "em série, reponderando iterativamente as amostras com maior peso nos erros do "
                "estimador anterior e modulando a contribuição de cada rodada por learning_rate."
            ),
        ),
    ]


def get_model_specs(seed: int = SEED) -> List[ModelSpec]:
    """Registro dos 5 classificadores obrigatórios da Parte 1 executados por :func:`main`."""
    return get_classic_model_specs(seed) + get_ensemble_model_specs(seed)


# ---------------------------------------------------------------------------
# Ajuste de hiperparâmetros (somente treino)
# ---------------------------------------------------------------------------
@dataclass
class TuningResult:
    """Resultado da busca em grade de um modelo (todas as variantes de escalonamento)."""

    spec: ModelSpec
    cv_table: pd.DataFrame
    best_params: Dict[str, Dict[str, Any]]
    best_variant: str
    elapsed_seconds: float = 0.0
    variant_pipelines: Dict[str, BaseEstimator] = field(default_factory=dict)

    @property
    def best_pipeline(self) -> BaseEstimator:
        """Pipeline **não ajustado** com a configuração vencedora (variante + hiperparâmetros)."""
        return clone(self.variant_pipelines[self.best_variant])

    def best_row(self, variant: Optional[str] = None) -> pd.Series:
        """Linha da tabela de CV correspondente à melhor configuração da variante."""
        variant = variant or self.best_variant
        rows = self.cv_table[(self.cv_table["escalonamento"] == variant) & self.cv_table["melhor_da_variante"]]
        return rows.iloc[0]


def _format_value(value: Any) -> str:
    if value is None:
        return "None"
    if isinstance(value, float) and value.is_integer():
        return f"{value:.1f}"
    return str(value)


def format_params(params: Dict[str, Any]) -> str:
    """Formata hiperparâmetros (sem prefixo ``classifier__``) como ``a=1, b=x``."""
    return ", ".join(f"{k.replace('classifier__', '')}={_format_value(v)}" for k, v in params.items())


def _grid_to_frame(search: GridSearchCV, variant: str, n_splits: int) -> pd.DataFrame:
    """Converte ``cv_results_`` em tabela com média e desvio-padrão amostral (ddof=1) por métrica."""
    res = search.cv_results_
    n_configs = len(res["params"])
    rows: List[Dict[str, Any]] = []
    for i in range(n_configs):
        params = {k.replace("classifier__", ""): v for k, v in res["params"][i].items()}
        row: Dict[str, Any] = {"escalonamento": variant}
        row.update({k: _format_value(v) for k, v in params.items()})
        row["parametros"] = format_params(params)
        for metric in METRICS:
            fold_scores = np.array([res[f"split{f}_test_{metric}"][i] for f in range(n_splits)])
            row[f"cv_{metric}_mean"] = float(fold_scores.mean())
            row[f"cv_{metric}_std"] = float(fold_scores.std(ddof=1))
        row["_params"] = dict(res["params"][i])
        rows.append(row)
    return pd.DataFrame(rows)


def select_best_index(scores: Sequence[float], decimals: int = 10) -> int:
    """Índice da maior pontuação; empates (até ``decimals`` casas) ficam com o primeiro."""
    rounded = np.round(np.asarray(scores, dtype=np.float64), decimals)
    return int(np.argmax(rounded))


def tune_model(
    spec: ModelSpec,
    X_train: ArrayLike,
    y_train: Union[pd.Series, np.ndarray],
    cv_splits: CVSplits,
    n_jobs: Optional[int] = None,
) -> TuningResult:
    """Busca em grade por validação cruzada **exclusivamente no treino** para cada variante.

    Para cada variante (com/sem ``StandardScaler``) roda um ``GridSearchCV`` com as partições
    fixas ``cv_splits`` e as métricas de :func:`src.supervised.evaluate.get_scoring`. A melhor
    configuração de cada variante e a melhor global são escolhidas pelo F1 Macro médio.
    """
    start = time.perf_counter()
    n_splits = len(cv_splits)
    frames: List[pd.DataFrame] = []
    best_params: Dict[str, Dict[str, Any]] = {}
    variant_pipelines: Dict[str, BaseEstimator] = {}
    best_scores: List[float] = []

    for variant in spec.variants:
        pipeline = build_pipeline(spec.estimator, scale=VARIANT_SCALE[variant])
        search = GridSearchCV(
            pipeline,
            param_grid=spec.pipeline_grid,
            scoring=get_scoring(),
            refit=False,
            cv=list(cv_splits),
            n_jobs=n_jobs,
            error_score="raise",
        )
        search.fit(X_train, y_train)

        frame = _grid_to_frame(search, variant, n_splits)
        mean_col = f"cv_{REFIT_METRIC}_mean"
        best_idx = select_best_index(frame[mean_col].to_numpy())
        frame["rank_f1_variante"] = (
            frame[mean_col].round(10).rank(ascending=False, method="min").astype(int)
        )
        frame["melhor_da_variante"] = False
        frame.loc[best_idx, "melhor_da_variante"] = True

        params = frame.loc[best_idx, "_params"]
        best_params[variant] = {k.replace("classifier__", ""): v for k, v in params.items()}
        variant_pipelines[variant] = clone(pipeline).set_params(**params)
        best_scores.append(float(frame.loc[best_idx, mean_col]))
        frames.append(frame)

    best_variant = spec.variants[select_best_index(best_scores)]
    cv_table = pd.concat(frames, ignore_index=True)
    cv_table["selecionado"] = cv_table["melhor_da_variante"] & (cv_table["escalonamento"] == best_variant)
    cv_table.insert(0, "modelo", spec.name)

    return TuningResult(
        spec=spec,
        cv_table=cv_table,
        best_params=best_params,
        best_variant=best_variant,
        elapsed_seconds=time.perf_counter() - start,
        variant_pipelines=variant_pipelines,
    )


# ---------------------------------------------------------------------------
# Experimento completo
# ---------------------------------------------------------------------------
@dataclass
class ExperimentResult:
    """Resultados do experimento: buscas em grade, modelos finais e comparação de escala."""

    data: DataSplit
    tunings: Dict[str, TuningResult]
    evaluations: Dict[str, ModelEvaluation]
    scaling_evaluations: Dict[str, Dict[str, ModelEvaluation]]

    def best_params_table(self) -> pd.DataFrame:
        rows = []
        for key, tuning in self.tunings.items():
            best = tuning.best_row()
            ev = self.evaluations[key]
            rows.append(
                {
                    "modelo": tuning.spec.name,
                    "escalonamento": tuning.best_variant,
                    "parametros": best["parametros"],
                    "n_configuracoes_avaliadas": int(len(tuning.cv_table)),
                    f"cv_{REFIT_METRIC}_mean": float(best[f"cv_{REFIT_METRIC}_mean"]),
                    f"cv_{REFIT_METRIC}_std": float(best[f"cv_{REFIT_METRIC}_std"]),
                    f"test_{REFIT_METRIC}": float(ev.test_metrics[REFIT_METRIC]),
                }
            )
        return pd.DataFrame(rows)

    def scaling_table(self) -> pd.DataFrame:
        """Melhor configuração de cada variante (escolhida por CV) com métricas de CV e teste."""
        rows = []
        for key, by_variant in self.scaling_evaluations.items():
            tuning = self.tunings[key]
            for variant, ev in by_variant.items():
                row = {
                    "modelo": tuning.spec.name,
                    "escalonamento": variant,
                    "parametros": tuning.best_row(variant)["parametros"],
                    "selecionado": variant == tuning.best_variant,
                }
                row.update({k: v for k, v in ev.to_row().items() if k != "modelo"})
                rows.append(row)
        return pd.DataFrame(rows)


def run_experiment(
    data: Optional[DataSplit] = None,
    specs: Optional[Sequence[ModelSpec]] = None,
    n_jobs: Optional[int] = None,
    verbose: bool = True,
) -> ExperimentResult:
    """Ajusta (CV no treino) e avalia (teste) todos os modelos de ``specs``."""
    data = data if data is not None else prepare_data()
    specs = list(specs) if specs is not None else get_model_specs(data.seed)

    tunings: Dict[str, TuningResult] = {}
    evaluations: Dict[str, ModelEvaluation] = {}
    scaling: Dict[str, Dict[str, ModelEvaluation]] = {}

    for spec in specs:
        if spec.key in tunings:
            raise ValueError(f"Chave de modelo duplicada: '{spec.key}'.")
        if verbose:
            print(f"[{spec.name}] busca em grade: {spec.n_configs} configurações × "
                  f"{len(spec.variants)} variante(s) × {len(data.cv_splits)} folds ...", flush=True)
        tuning = tune_model(spec, data.X_train, data.y_train, data.cv_splits, n_jobs=n_jobs)
        tunings[spec.key] = tuning

        # Avaliação final (teste) apenas após a escolha por CV.
        per_variant: Dict[str, ModelEvaluation] = {}
        for variant in spec.variants:
            per_variant[variant] = evaluate_model(
                spec.name,
                tuning.variant_pipelines[variant],
                data.X_train,
                data.y_train,
                data.X_test,
                data.y_test,
                data.cv_splits,
                params={"escalonamento": variant, **tuning.best_params[variant]},
            )
        evaluations[spec.key] = per_variant[tuning.best_variant]
        if len(spec.variants) > 1:
            scaling[spec.key] = per_variant

        if verbose:
            best = tuning.best_row()
            print(f"    melhor: {VARIANT_LABELS[tuning.best_variant].lower()} | {best['parametros']} | "
                  f"F1 Macro CV = {best[f'cv_{REFIT_METRIC}_mean']:.4f} ± "
                  f"{best[f'cv_{REFIT_METRIC}_std']:.4f} ({tuning.elapsed_seconds:.1f}s)", flush=True)

    return ExperimentResult(data=data, tunings=tunings, evaluations=evaluations, scaling_evaluations=scaling)


# ---------------------------------------------------------------------------
# Interpretação da árvore
# ---------------------------------------------------------------------------
def export_decision_tree(
    evaluation: ModelEvaluation,
    tables_dir: Union[str, Path],
    figures_dir: Union[str, Path],
    prefix: str = "p1",
    max_plot_depth: int = 4,
) -> Dict[str, Path]:
    """Exporta regras (texto), importâncias dos atributos e visualização da árvore final."""
    import matplotlib.pyplot as plt
    from sklearn.tree import plot_tree

    tables_dir, figures_dir = Path(tables_dir), Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    tree: DecisionTreeClassifier = evaluation.final_estimator.named_steps["classifier"]
    feature_names = [str(f) for f in tree.feature_names_in_]
    class_names = [CLASS_NAMES[int(c)] for c in tree.classes_]
    params = format_params({"criterion": tree.criterion, "max_depth": tree.max_depth})
    header = (
        f"# Árvore de Decisão final ({params}) ajustada em todo o treino ({int(tree.tree_.n_node_samples[0])} amostras)\n"
        f"# Profundidade efetiva = {tree.get_depth()} | folhas = {tree.get_n_leaves()} | "
        f"limiares nas unidades originais dos atributos (sem escalonamento)\n"
        f"# class: 0 = {CLASS_NAMES[0]}, 1 = {CLASS_NAMES[1]}\n\n"
    )
    rules_path = tables_dir / f"{prefix}_decision_tree_rules.txt"
    rules_path.write_text(
        header + export_text(tree, feature_names=feature_names, show_weights=True, decimals=4),
        encoding="utf-8",
    )

    importances = (
        pd.DataFrame({"atributo": feature_names, "importancia": tree.feature_importances_})
        .query("importancia > 0")
        .sort_values("importancia", ascending=False)
        .reset_index(drop=True)
    )
    importance_path = tables_dir / f"{prefix}_decision_tree_feature_importance.csv"
    importances.to_csv(importance_path, index=False)

    depth = tree.get_depth()
    shown_depth = min(depth, max_plot_depth)
    width = max(10.0, 2.6 * 2 ** shown_depth / 1.6)
    fig, ax = plt.subplots(figsize=(min(width, 40.0), 2.4 * (shown_depth + 1) + 1.0))
    plot_tree(
        tree,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        impurity=True,
        proportion=False,
        max_depth=shown_depth,
        fontsize=8,
        ax=ax,
    )
    title = f"Árvore de Decisão final ({params})"
    if shown_depth < depth:
        title += f" — exibidos {shown_depth} de {depth} níveis (regras completas em {rules_path.name})"
    ax.set_title(title, fontweight="bold")
    plot_path = figures_dir / f"{prefix}_decision_tree.png"
    fig.savefig(plot_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return {"rules": rules_path, "importance": importance_path, "plot": plot_path}


def export_ensemble_analysis(
    evaluations: Dict[str, ModelEvaluation],
    tables_dir: Union[str, Path],
    figures_dir: Union[str, Path],
    prefix: str = "p1",
    top_n: int = 12,
) -> Dict[str, Path]:
    """Compara importância de atributos e desempenho entre Árvore Única, Random Forest e AdaBoost."""
    import matplotlib.pyplot as plt

    tree_keys = [k for k in ("decision_tree", "random_forest", "adaboost") if k in evaluations]
    if not tree_keys:
        return {}

    tables_dir, figures_dir = Path(tables_dir), Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    first_clf = evaluations[tree_keys[0]].final_estimator.named_steps["classifier"]
    feature_names = [str(f) for f in first_clf.feature_names_in_]
    imp_df = pd.DataFrame({"atributo": feature_names})
    col_map: Dict[str, str] = {}

    for key in tree_keys:
        ev = evaluations[key]
        clf = ev.final_estimator.named_steps["classifier"]
        col = f"importancia_{key}"
        imp_df[col] = np.asarray(clf.feature_importances_, dtype=np.float64)
        col_map[key] = col

    imp_cols = list(col_map.values())
    imp_df["importancia_media"] = imp_df[imp_cols].mean(axis=1)
    sort_col = col_map.get("random_forest", "importancia_media")
    imp_df = imp_df.sort_values([sort_col, "importancia_media"], ascending=False).reset_index(drop=True)

    imp_csv = tables_dir / f"{prefix}_ensemble_feature_importance.csv"
    imp_df.to_csv(imp_csv, index=False)
    paths["ensemble_importance_csv"] = imp_csv

    # Gráfico comparativo dos top_n atributos mais relevantes entre Árvore, RF e AdaBoost
    top_df = imp_df.head(min(top_n, len(imp_df))).iloc[::-1]
    y = np.arange(len(top_df), dtype=float)
    height = 0.8 / len(tree_keys)
    palette = {"decision_tree": "#2b5c8f", "random_forest": "#3a8f5c", "adaboost": "#c94a4a"}

    fig, ax = plt.subplots(figsize=(8.8, max(4.2, 0.38 * len(top_df) + 1.2)))
    for i, key in enumerate(tree_keys):
        ev = evaluations[key]
        pos = y - 0.4 + height * (i + 0.5)
        ax.barh(
            pos,
            top_df[col_map[key]],
            height=height * 0.92,
            color=palette.get(key, "#5f6b7a"),
            alpha=0.88,
            label=ev.name,
        )
    ax.set_yticks(y, labels=top_df["atributo"].tolist())
    ax.set_xlabel("Importância relativa do atributo (soma = 1,0 por modelo)")
    ax.set_title(
        f"Top {len(top_df)} atributos mais importantes: Árvore Única vs. Ensembles (Bagging e Boosting)",
        fontweight="bold",
    )
    ax.grid(axis="x", alpha=0.3)
    fig.tight_layout()
    _legend_below(fig, [ax], ncol=len(tree_keys))
    paths["fig_ensemble_importance"] = _save(fig, figures_dir / f"{prefix}_ensemble_feature_importance.png")
    return paths


# ---------------------------------------------------------------------------
# Figuras de ajuste de hiperparâmetros
# ---------------------------------------------------------------------------
_VARIANT_STYLE = {SCALED: {"color": "#2b5c8f", "marker": "o"}, UNSCALED: {"color": "#c94a4a", "marker": "s"}}
_METRIC = f"cv_{REFIT_METRIC}"
_Y_LABEL = "F1 Macro — CV 5 folds (média ± dp)"


def _variants_in(cv_table: pd.DataFrame) -> List[str]:
    present = set(cv_table["escalonamento"])
    return [v for v in (SCALED, UNSCALED) if v in present]


def _mark_selected(ax: Any, x: float, y: float, label: str) -> None:
    ax.scatter([x], [y], s=190, facecolors="none", edgecolors="black", linewidths=1.6, zorder=6,
               label=f"selecionado ({label})")


def _legend_below(fig: Any, axes: Sequence[Any], ncol: int = 3) -> None:
    """Legenda única abaixo dos eixos (não cobre os dados), sem rótulos duplicados."""
    handles, labels = [], []
    for ax in axes:
        for h, l in zip(*ax.get_legend_handles_labels()):
            if l not in labels:
                handles.append(h)
                labels.append(l)
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=ncol, frameon=False)


def plot_decision_tree_tuning(cv_table: pd.DataFrame, output_path: Union[str, Path]) -> Path:
    """F1 Macro (CV) em função de ``max_depth`` para os critérios gini e entropy."""
    import matplotlib.pyplot as plt

    depths = list(dict.fromkeys(cv_table["max_depth"]))
    x = np.arange(len(depths), dtype=float)
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    styles = {"gini": ("#2b5c8f", "o", -0.08), "entropy": ("#d08a2c", "s", 0.08)}
    for criterion, (color, marker, shift) in styles.items():
        sub = cv_table[cv_table["criterion"] == criterion].set_index("max_depth").loc[depths]
        ax.errorbar(x + shift, sub[f"{_METRIC}_mean"], yerr=sub[f"{_METRIC}_std"], label=f"criterion = {criterion}",
                    color=color, marker=marker, capsize=3, linewidth=1.5)
    sel = cv_table[cv_table["selecionado"]].iloc[0]
    _mark_selected(ax, depths.index(sel["max_depth"]) + styles[sel["criterion"]][2],
                   sel[f"{_METRIC}_mean"], sel["parametros"])
    ax.set_xticks(x, labels=[str(d) for d in depths])
    ax.set_xlabel("max_depth (None = sem limite)")
    ax.set_ylabel(_Y_LABEL)
    ax.set_title("Árvore de Decisão: profundidade máxima × critério de divisão", fontweight="bold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _legend_below(fig, [ax])
    return _save(fig, output_path)


def plot_knn_tuning(cv_table: pd.DataFrame, output_path: Union[str, Path]) -> Path:
    """F1 Macro (CV) em função de ``k``, com e sem escalonamento."""
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    shifts = {SCALED: -0.12, UNSCALED: 0.12}
    for variant in _variants_in(cv_table):
        sub = cv_table[cv_table["escalonamento"] == variant]
        k = sub["n_neighbors"].astype(int) + shifts[variant]
        ax.errorbar(k, sub[f"{_METRIC}_mean"], yerr=sub[f"{_METRIC}_std"], label=VARIANT_LABELS[variant],
                    capsize=3, linewidth=1.5, **_VARIANT_STYLE[variant])
    sel = cv_table[cv_table["selecionado"]].iloc[0]
    _mark_selected(ax, int(sel["n_neighbors"]) + shifts[sel["escalonamento"]], sel[f"{_METRIC}_mean"],
                   f"{VARIANT_LABELS[sel['escalonamento']].lower()}, k={sel['n_neighbors']}")
    ax.set_xticks(sorted(cv_table["n_neighbors"].astype(int).unique()))
    ax.set_xlabel("Número de vizinhos (k)")
    ax.set_ylabel(_Y_LABEL)
    ax.set_title("KNN: efeito de k e do escalonamento (StandardScaler)", fontweight="bold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _legend_below(fig, [ax])
    return _save(fig, output_path)


def plot_svm_tuning(cv_table: pd.DataFrame, output_path: Union[str, Path]) -> Path:
    """F1 Macro (CV) em função de ``C`` por kernel, com e sem escalonamento."""
    import matplotlib.pyplot as plt

    kernels = list(dict.fromkeys(cv_table["kernel"]))
    fig, axes = plt.subplots(1, len(kernels), figsize=(5.4 * len(kernels), 4.4), sharey=True, squeeze=False)
    sel = cv_table[cv_table["selecionado"]].iloc[0]
    factors = {SCALED: 10 ** -0.025, UNSCALED: 10 ** 0.025}  # deslocamento visual em escala log
    c_values = sorted(cv_table["C"].astype(float).unique())
    for ax, kernel in zip(axes[0], kernels):
        for variant in _variants_in(cv_table):
            sub = cv_table[(cv_table["kernel"] == kernel) & (cv_table["escalonamento"] == variant)]
            c = sub["C"].astype(float) * factors[variant]
            ax.errorbar(c, sub[f"{_METRIC}_mean"], yerr=sub[f"{_METRIC}_std"], label=VARIANT_LABELS[variant],
                        capsize=3, linewidth=1.5, **_VARIANT_STYLE[variant])
        if sel["kernel"] == kernel:
            _mark_selected(ax, float(sel["C"]) * factors[sel["escalonamento"]], sel[f"{_METRIC}_mean"],
                           f"{VARIANT_LABELS[sel['escalonamento']].lower()}, {sel['parametros']}")
        ax.set_xscale("log")
        ax.set_xticks(c_values, labels=[f"{v:g}" for v in c_values])
        ax.minorticks_off()
        ax.set_xlabel("Regularização C (escala log)")
        ax.set_title(f"kernel = {kernel}", fontweight="bold")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel(_Y_LABEL)
    fig.suptitle("SVM: kernel × C e efeito do escalonamento", fontweight="bold")
    fig.tight_layout()
    _legend_below(fig, list(axes[0]))
    return _save(fig, output_path)


def plot_random_forest_tuning(cv_table: pd.DataFrame, output_path: Union[str, Path]) -> Path:
    """F1 Macro (CV) em função de ``n_estimators`` por ``max_depth`` e ``max_features``."""
    import matplotlib.pyplot as plt

    max_features_vals = list(dict.fromkeys(cv_table["max_features"]))
    depths = list(dict.fromkeys(cv_table["max_depth"]))
    n_ests = sorted(cv_table["n_estimators"].astype(int).unique())
    x = np.arange(len(n_ests), dtype=float)

    fig, axes = plt.subplots(
        1, len(max_features_vals), figsize=(5.4 * len(max_features_vals), 4.4), sharey=True, squeeze=False
    )
    palette = ["#2b5c8f", "#d08a2c", "#3a8f5c", "#8a4fa3", "#c94a4a"]
    markers = ["o", "s", "^", "D", "v"]
    shifts = np.linspace(-0.10, 0.10, len(depths)) if len(depths) > 1 else np.array([0.0])
    sel = cv_table[cv_table["selecionado"]].iloc[0]

    for ax, mf in zip(axes[0], max_features_vals):
        for i, depth in enumerate(depths):
            sub = (
                cv_table[(cv_table["max_features"] == mf) & (cv_table["max_depth"] == depth)]
                .assign(_n=lambda d: d["n_estimators"].astype(int))
                .set_index("_n")
                .loc[n_ests]
            )
            ax.errorbar(
                x + shifts[i],
                sub[f"{_METRIC}_mean"],
                yerr=sub[f"{_METRIC}_std"],
                label=f"max_depth = {depth}",
                color=palette[i % len(palette)],
                marker=markers[i % len(markers)],
                capsize=3,
                linewidth=1.5,
            )
        if str(sel["max_features"]) == str(mf):
            d_idx = depths.index(sel["max_depth"])
            n_idx = n_ests.index(int(sel["n_estimators"]))
            _mark_selected(ax, x[n_idx] + shifts[d_idx], sel[f"{_METRIC}_mean"], sel["parametros"])
        ax.set_xticks(x, labels=[str(n) for n in n_ests])
        ax.set_xlabel("Número de árvores (n_estimators)")
        ax.set_title(f"max_features = {mf}", fontweight="bold")
        ax.grid(alpha=0.3)

    axes[0][0].set_ylabel(_Y_LABEL)
    fig.suptitle("Random Forest (Bagging): n_estimators × max_depth × max_features", fontweight="bold")
    fig.tight_layout()
    _legend_below(fig, list(axes[0]), ncol=min(len(depths) + 1, 3))
    return _save(fig, output_path)


def plot_adaboost_tuning(cv_table: pd.DataFrame, output_path: Union[str, Path]) -> Path:
    """F1 Macro (CV) em função de ``n_estimators`` para cada ``learning_rate``."""
    import matplotlib.pyplot as plt

    rates = list(dict.fromkeys(cv_table["learning_rate"]))
    n_ests = sorted(cv_table["n_estimators"].astype(int).unique())
    x = np.arange(len(n_ests), dtype=float)

    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    palette = ["#2b5c8f", "#d08a2c", "#3a8f5c", "#c94a4a", "#8a4fa3"]
    markers = ["o", "s", "^", "D", "v"]
    shifts = np.linspace(-0.10, 0.10, len(rates)) if len(rates) > 1 else np.array([0.0])

    for i, lr in enumerate(rates):
        sub = (
            cv_table[cv_table["learning_rate"] == lr]
            .assign(_n=lambda d: d["n_estimators"].astype(int))
            .set_index("_n")
            .loc[n_ests]
        )
        ax.errorbar(
            x + shifts[i],
            sub[f"{_METRIC}_mean"],
            yerr=sub[f"{_METRIC}_std"],
            label=f"learning_rate = {lr}",
            color=palette[i % len(palette)],
            marker=markers[i % len(markers)],
            capsize=3,
            linewidth=1.5,
        )
    sel = cv_table[cv_table["selecionado"]].iloc[0]
    lr_idx = rates.index(sel["learning_rate"])
    n_idx = n_ests.index(int(sel["n_estimators"]))
    _mark_selected(ax, x[n_idx] + shifts[lr_idx], sel[f"{_METRIC}_mean"], sel["parametros"])

    ax.set_xticks(x, labels=[str(n) for n in n_ests])
    ax.set_xlabel("Número de estimadores (n_estimators)")
    ax.set_ylabel(_Y_LABEL)
    ax.set_title("AdaBoost (Boosting): n_estimators × taxa de aprendizado (learning_rate)", fontweight="bold")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _legend_below(fig, [ax], ncol=min(len(rates) + 1, 3))
    return _save(fig, output_path)


def plot_model_comparison(evaluations: Sequence[ModelEvaluation], output_path: Union[str, Path]) -> Path:
    """Barras de Acurácia, F1 Macro e ROC-AUC (CV média ± dp) com o valor no teste (◆)."""
    import matplotlib.pyplot as plt

    evaluations = list(evaluations)
    metrics = ["accuracy", "f1_macro", "roc_auc"]
    x = np.arange(len(metrics))
    width = 0.8 / len(evaluations)
    colors = ["#2b5c8f", "#d08a2c", "#3a8f5c", "#8a4fa3", "#c94a4a", "#5f6b7a"]

    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for i, ev in enumerate(evaluations):
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, [ev.cv.mean[m] for m in metrics], width * 0.92, yerr=[ev.cv.std[m] for m in metrics],
               capsize=3, color=colors[i % len(colors)], alpha=0.85, label=f"{ev.name} (CV)",
               error_kw={"ecolor": "#555555", "elinewidth": 1.0})
        ax.scatter(pos, [ev.test_metrics[m] for m in metrics], marker="D", color="black", edgecolors="white",
                   linewidths=0.8, s=40, zorder=5, label="Teste Final" if i == 0 else None)
    ax.set_xticks(x, labels=[METRIC_LABELS[m] for m in metrics])
    lows = [min(ev.cv.mean[m] - ev.cv.std[m], ev.test_metrics[m]) for ev in evaluations for m in metrics]
    highs = [max(ev.cv.mean[m] + ev.cv.std[m], ev.test_metrics[m]) for ev in evaluations for m in metrics]
    ax.set_ylim(max(0.0, min(lows) - 0.03), min(1.02, max(highs) + 0.01))
    ax.axhline(1.0, color="gray", linewidth=0.8, linestyle=":")
    ax.set_ylabel("Escore")
    ax.set_title("Comparação dos modelos — CV 5 folds (barras ± dp) e Teste Final (◆)", fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _legend_below(fig, [ax], ncol=min(len(evaluations) + 1, 3))
    return _save(fig, output_path)


def _save(fig: Any, output_path: Union[str, Path]) -> Path:
    import matplotlib.pyplot as plt

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out


_TUNING_PLOTS = {
    "decision_tree": plot_decision_tree_tuning,
    "knn": plot_knn_tuning,
    "svm": plot_svm_tuning,
    "random_forest": plot_random_forest_tuning,
    "adaboost": plot_adaboost_tuning,
}


# ---------------------------------------------------------------------------
# Persistência dos resultados
# ---------------------------------------------------------------------------
def _scaling_markdown(table: pd.DataFrame, decimals: int = 4) -> str:
    rows = []
    for _, r in table.iterrows():
        row = {
            "Modelo": r["modelo"],
            "Escalonamento": VARIANT_LABELS[r["escalonamento"]] + (" ✔" if r["selecionado"] else ""),
            "Melhor configuração (CV)": r["parametros"],
        }
        for m in METRICS:
            row[f"CV {METRIC_LABELS[m]}"] = f"{r[f'cv_{m}_mean']:.{decimals}f} ± {r[f'cv_{m}_std']:.{decimals}f}"
        for m in METRICS:
            row[f"Teste {METRIC_LABELS[m]}"] = f"{r[f'test_{m}']:.{decimals}f}"
        rows.append(row)
    return _to_markdown(pd.DataFrame(rows))


def save_experiment(
    result: ExperimentResult,
    tables_dir: Union[str, Path] = TABLES_DIR,
    figures_dir: Union[str, Path] = FIGURES_DIR,
    prefix: str = "p1",
) -> Dict[str, Path]:
    """Salva tabelas (CSV/Markdown/TXT) e figuras do experimento."""
    tables_dir, figures_dir = Path(tables_dir), Path(figures_dir)
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    paths: Dict[str, Path] = {}

    for key, tuning in result.tunings.items():
        table = tuning.cv_table.drop(columns=["_params"])
        path = tables_dir / f"{prefix}_tuning_{key}.csv"
        table.to_csv(path, index=False)
        paths[f"tuning_{key}"] = path
        if key in _TUNING_PLOTS:
            paths[f"fig_tuning_{key}"] = _TUNING_PLOTS[key](tuning.cv_table, figures_dir / f"{prefix}_tuning_{key}.png")

    best = result.best_params_table()
    paths["best_params"] = tables_dir / f"{prefix}_best_params.csv"
    best.to_csv(paths["best_params"], index=False)

    if result.scaling_evaluations:
        scaling = result.scaling_table()
        paths["scaling_csv"] = tables_dir / f"{prefix}_scaling_comparison.csv"
        paths["scaling_md"] = tables_dir / f"{prefix}_scaling_comparison.md"
        scaling.to_csv(paths["scaling_csv"], index=False)
        paths["scaling_md"].write_text(_scaling_markdown(scaling), encoding="utf-8")

    evaluations = list(result.evaluations.values())
    for name, path in save_results_tables(evaluations, tables_dir, prefix=f"{prefix}_modelos").items():
        paths[name] = path
    paths["fig_confusion"] = figures_dir / f"{prefix}_confusion_matrices.png"
    plot_confusion_matrices(evaluations, output_path=paths["fig_confusion"])
    paths["fig_comparison"] = plot_model_comparison(evaluations, figures_dir / f"{prefix}_model_comparison.png")

    if "decision_tree" in result.evaluations:
        tree_paths = export_decision_tree(result.evaluations["decision_tree"], tables_dir, figures_dir, prefix)
        paths.update({f"tree_{k}": v for k, v in tree_paths.items()})
    if "random_forest" in result.evaluations or "adaboost" in result.evaluations:
        paths.update(export_ensemble_analysis(result.evaluations, tables_dir, figures_dir, prefix))
    return paths


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def main(
    tables_dir: Union[str, Path] = TABLES_DIR,
    figures_dir: Union[str, Path] = FIGURES_DIR,
    n_jobs: Optional[int] = -1,
) -> ExperimentResult:
    """Executa a Parte 1: ajuste por CV no treino, avaliação no teste, tabelas e figuras."""
    import matplotlib

    matplotlib.use("Agg")  # geração de figuras sem interface gráfica (reprodutível em servidores)

    data = prepare_data()
    print("=== Parte 1 — Aprendizado Supervisionado ===")
    print(f"Treino: {len(data.y_train)} | Teste: {len(data.y_test)} | CV: {data.n_splits} folds "
          f"estratificados (seed={data.seed}) | Seleção por: {METRIC_LABELS[REFIT_METRIC]} (CV)\n")
    result = run_experiment(data, n_jobs=n_jobs)

    paths = save_experiment(result, tables_dir, figures_dir)
    print("\nComparação final (CV no treino × Teste Final):")
    print(format_results_table(build_results_table(result.evaluations.values())).to_string(index=False))
    if result.scaling_evaluations:
        print("\nEfeito do escalonamento (melhor configuração de cada variante, F1 Macro):")
        for _, r in result.scaling_table().iterrows():
            print(f"  {r['modelo']:<5} {VARIANT_LABELS[r['escalonamento']]:<18} {r['parametros']:<28} "
                  f"CV = {r['cv_f1_macro_mean']:.4f} ± {r['cv_f1_macro_std']:.4f} | Teste = {r['test_f1_macro']:.4f}")
    print("\nArquivos gerados:")
    for path in paths.values():
        print(f"  - {_relative(path)}")
    return result


if __name__ == "__main__":
    main()
