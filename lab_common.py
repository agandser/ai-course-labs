"""Данные, фиксированные разбиения, препроцессинг и общий протокол оценки."""

from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, f1_score, mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / ".lab_cache"
SEED = 42
SOURCES = {
    "anuran.zip": "https://archive.ics.uci.edu/static/public/406/anuran+calls+mfccs.zip",
    "deliveries.csv": "https://tidymodels.r-universe.dev/modeldata/data/deliveries/csv",
}


def download(filename):
    path = CACHE / filename
    if path.exists():
        return path.read_bytes()
    with urlopen(SOURCES[filename], timeout=45) as response:
        content = response.read()
    CACHE.mkdir(exist_ok=True)
    # Готовый файл появляется целиком, в том числе при параллельном запуске работ.
    with NamedTemporaryFile(dir=CACHE, delete=False) as temporary:
        temporary.write(content)
    Path(temporary.name).replace(path)
    return content


@dataclass(frozen=True)
class Dataset:
    task: str
    x: pd.DataFrame
    y: np.ndarray
    train: np.ndarray
    test: np.ndarray
    folds: tuple
    groups: np.ndarray | None = None

    @property
    def classification(self):
        return self.task == "classification"


def anuran_folds(labels, groups, rows, seed):
    rng = np.random.default_rng(seed)
    species_labels, recordings = labels[rows], groups[rows]
    first_groups = []
    for species in np.unique(species_labels):
        ids = np.unique(recordings[species_labels == species])
        first_groups.extend(rng.permutation(ids)[: (len(ids) + 1) // 2])
    in_first_fold = np.isin(recordings, first_groups)
    first, second = rows[in_first_fold], rows[~in_first_fold]
    return (second, first), (first, second)


def load_anuran():
    with ZipFile(BytesIO(download("anuran.zip"))) as archive:
        csv_name = next(
            name for name in archive.namelist()
            if name.endswith("Frogs_MFCCs.csv") and not name.startswith("__MACOSX")
        )
        with archive.open(csv_name) as source:
            frame = pd.read_csv(source)

    features = frame.filter(regex=r"^MFCCs_")
    groups = frame["RecordID"].to_numpy()
    y = frame["Species"].to_numpy(dtype=str)
    if features.shape[1] != 22 or features.isna().any().any():
        raise ValueError("Unexpected MFCC input schema")
    records = frame[["Species", "RecordID"]].drop_duplicates()
    if records["RecordID"].duplicated().any():
        raise ValueError("A recording must belong to exactly one species")

    test_rng = np.random.default_rng(SEED)
    test_groups = []
    for _, per_species in records.groupby("Species")["RecordID"]:
        ids = np.sort(per_species)
        if len(ids) < 3:
            raise ValueError("Two grouped CV folds and a held-out recording require three recordings per species")
        test_groups.append(test_rng.choice(ids))
    test = np.flatnonzero(np.isin(groups, test_groups))
    train = np.flatnonzero(~np.isin(groups, test_groups))
    folds = anuran_folds(y, groups, train, SEED + 1)
    return Dataset("classification", features, y, train, test, folds, groups)


def load_deliveries():
    frame = pd.read_csv(BytesIO(download("deliveries.csv")))
    target = frame.pop("time_to_delivery").to_numpy(dtype=float)
    if frame.shape[1] != 30 or frame.isna().any().any() or not np.isfinite(target).all():
        raise ValueError("Unexpected delivery input schema")
    train, test = train_test_split(np.arange(len(frame)), test_size=0.2, random_state=SEED)
    splitter = KFold(n_splits=3, shuffle=True, random_state=SEED)
    folds = tuple((train[fit], train[val]) for fit, val in splitter.split(train))
    return Dataset("regression", frame, target, train, test, folds)


def delivery_numbers(frame, feature_set):
    numeric = frame.drop(columns="day")
    if feature_set in {"compact", "basket"}:
        items = frame.filter(regex=r"^item_")
        if feature_set == "compact":
            numeric = numeric.drop(columns=items.columns)
        numeric = numeric.assign(
            basket_size=items.sum(axis=1),
            basket_variety=items.gt(0).sum(axis=1),
        )
    return numeric


def anuran_distances(train, evaluation, labels, groups):
    scaler = StandardScaler()
    train = scaler.fit_transform(train)
    evaluation = scaler.transform(evaluation)
    if groups is None:
        centers = [train[labels == species].mean(axis=0) for species in np.unique(labels)]
    else:
        # Усредняем фрагменты каждой записи, затем даём записям одного вида равный вес.
        recordings, first = np.unique(groups, return_index=True)
        averages = np.array([train[groups == record].mean(axis=0) for record in recordings])
        record_labels = labels[first]
        centers = [averages[record_labels == species].mean(axis=0) for species in np.unique(labels)]
    prototypes = np.array(centers)
    return (
        np.linalg.norm(train[:, None, :] - prototypes, axis=2),
        np.linalg.norm(evaluation[:, None, :] - prototypes, axis=2),
    )


def feature_pair(dataset, train_rows, eval_rows, feature_set):
    train, evaluation = dataset.x.iloc[train_rows], dataset.x.iloc[eval_rows]
    if dataset.classification:
        if feature_set in {"class_prototypes", "record_prototypes"}:
            groups = dataset.groups[train_rows] if feature_set == "record_prototypes" else None
            return anuran_distances(train, evaluation, dataset.y[train_rows], groups)
        if feature_set == "quadratic":
            polynomial = PolynomialFeatures(degree=2, include_bias=False)
            train, evaluation = polynomial.fit_transform(train), polynomial.transform(evaluation)
        if feature_set in {"scaled", "quadratic"}:
            scaler = StandardScaler()
            return scaler.fit_transform(train), scaler.transform(evaluation)
        return train.to_numpy(), evaluation.to_numpy()

    # Кодировщик и масштабирование обучаем на текущей обучающей части.
    encoder = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    day_train = encoder.fit_transform(train[["day"]])
    day_eval = encoder.transform(evaluation[["day"]])
    num_train = delivery_numbers(train, feature_set)
    num_eval = delivery_numbers(evaluation, feature_set)
    if feature_set in {"scaled", "compact"}:
        scaler = StandardScaler()
        num_train, num_eval = scaler.fit_transform(num_train), scaler.transform(num_eval)

    def combine(frame, numbers, days):
        columns = [numbers, days]
        if feature_set == "interactions":
            hour = frame["hour"].to_numpy()[:, None] - 17
            columns.extend([hour ** 2, hour * days, hour ** 2 * days])
        return np.column_stack(columns)

    return combine(train, num_train, day_train), combine(evaluation, num_eval, day_eval)


@dataclass(frozen=True)
class Spec:
    name: str
    features: str = "raw"
    params: dict = field(default_factory=dict)


def scores(dataset, actual, predicted):
    if dataset.classification:
        return {
            "Macro-F1": f1_score(actual, predicted, average="macro", zero_division=0),
            "Balanced accuracy": balanced_accuracy_score(actual, predicted),
        }
    return {
        "MAE, мин": mean_absolute_error(actual, predicted),
        "RMSE, мин": root_mean_squared_error(actual, predicted),
    }


def predict_split(dataset, factory, spec, train, evaluation):
    x_train, x_eval = feature_pair(dataset, train, evaluation, spec.features)
    model = factory(**spec.params).fit(x_train, dataset.y[train])
    return model.predict(x_eval)


def evaluate(dataset, sklearn_model, own_model, baseline, candidates):
    """Выбирает настройки по CV, затем считает тестовые метрики четырёх вариантов."""
    primary = "Macro-F1" if dataset.classification else "MAE, мин"
    specs = [baseline, *candidates]
    validation = []
    rows = []

    with threadpool_limits(limits=2):
        for spec in specs:
            fold_scores = [
                scores(
                    dataset, dataset.y[val], predict_split(dataset, sklearn_model, spec, train, val),
                )[primary]
                for train, val in dataset.folds
            ]
            validation.append({
                "Гипотеза": spec.name, "Признаки": spec.features,
                "Параметры": str(spec.params),
                **{f"Фолд {i}": value for i, value in enumerate(fold_scores, 1)},
                "Среднее CV": float(np.mean(fold_scores)),
            })
        cv = pd.DataFrame(validation)
        best_index = cv["Среднее CV"].idxmax() if dataset.classification else cv["Среднее CV"].idxmin()
        best = specs[best_index]
        for implementation, factory in [("sklearn", sklearn_model), ("Своя", own_model)]:
            baseline_prediction = predict_split(dataset, factory, baseline, dataset.train, dataset.test)
            for variant, spec in [("Базовый", baseline), ("После CV", best)]:
                predicted = baseline_prediction
                if spec is not baseline:
                    predicted = predict_split(dataset, factory, spec, dataset.train, dataset.test)
                rows.append({
                    "Реализация": implementation, "Вариант": variant, "Настройки": spec.name,
                    **scores(dataset, dataset.y[dataset.test], predicted),
                })
    return cv, pd.DataFrame(rows)


def explain(task, results, cv):
    primary = "Macro-F1" if task == "classification" else "MAE, мин"
    indexed = results.set_index(["Реализация", "Вариант"])
    baseline = indexed.loc[("sklearn", "Базовый"), primary]
    tuned = indexed.loc[("sklearn", "После CV"), primary]
    own = indexed.loc[("Своя", "Базовый"), primary]
    own_tuned = indexed.loc[("Своя", "После CV"), primary]
    selected = indexed.loc[("sklearn", "После CV"), "Настройки"]
    cv_baseline = cv["Среднее CV"].iloc[0]
    cv_best = cv.loc[cv["Гипотеза"] == selected, "Среднее CV"].iloc[0]
    print(f"{primary} · CV выбрала «{selected}»: {cv_baseline:.4f} → {cv_best:.4f}.")
    print(f"Тест · sklearn: {baseline:.4f} → {tuned:.4f} ({tuned - baseline:+.4f}).")
    print(f"Тест · своя модель: {own:.4f} → {own_tuned:.4f} ({own_tuned - own:+.4f}).")
    print(f"Своя минус sklearn · базовый вариант: {own - baseline:+.4f}, после CV: {own_tuned - tuned:+.4f}.")


def save_results(lab, algorithm, classification, regression):
    destination = CACHE / "results"
    destination.mkdir(parents=True, exist_ok=True)
    rows = pd.concat(
        [classification.assign(Задача="Классификация"), regression.assign(Задача="Регрессия")],
        ignore_index=True,
    ).assign(Лабораторная=lab, Алгоритм=algorithm)
    rows.to_csv(destination / f"lab_{lab:02}.csv", index=False)
