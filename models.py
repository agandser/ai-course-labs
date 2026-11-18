"""Реализации моделей для лабораторных 1–5 без вызовов моделей sklearn."""

from dataclasses import dataclass
from math import sqrt

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax


class KNearestNeighbors:
    def __init__(self, *, classification, n_neighbors=5, weights="uniform", p=2):
        if p not in (1, 2) or weights not in {"uniform", "distance"}:
            raise ValueError("KNN supports p=1 or p=2 with uniform or distance weights")
        self.classification = classification
        self.n_neighbors = n_neighbors
        self.weights = weights
        self.p = p

    def fit(self, x, y):
        self.x_ = np.asarray(x, dtype=float)
        self.y_ = np.asarray(y)
        if not 1 <= self.n_neighbors <= len(self.y_):
            raise ValueError("n_neighbors must be between 1 and the training size")
        if self.classification:
            self.classes_, indices = np.unique(y, return_inverse=True)
            self.votes_ = np.eye(len(self.classes_))[indices]
        return self

    def predict(self, x):
        predictions = []
        for batch in np.array_split(np.asarray(x), max(1, (len(x) + 127) // 128)):
            if self.p == 2:
                # ||a-b||² = ||a||² + ||b||² - 2a·b. Считаем матрицу по блокам.
                squared = (
                    (batch ** 2).sum(axis=1)[:, None]
                    + (self.x_ ** 2).sum(axis=1)
                    - 2 * batch @ self.x_.T
                )
                distance = np.sqrt(np.maximum(squared, 0))
            else:
                distance = np.zeros((len(batch), len(self.x_)))
                for feature in range(self.x_.shape[1]):
                    distance += np.abs(batch[:, feature, None] - self.x_[:, feature])
            neighbors = np.argpartition(distance, self.n_neighbors - 1, axis=1)
            neighbors = neighbors[:, :self.n_neighbors]
            weights = np.ones(neighbors.shape)
            if self.weights == "distance":
                closest = np.take_along_axis(distance, neighbors, axis=1)
                if self.p == 2:
                    # Прямой расчёт на выбранных соседях устраняет округление около нуля.
                    closest = np.linalg.norm(batch[:, None, :] - self.x_[neighbors], axis=2)
                exact = closest == 0
                inverse = np.divide(1, closest, out=np.zeros_like(closest), where=~exact)
                weights = np.where(exact.any(axis=1, keepdims=True), exact, inverse)
            if self.classification:
                score = (self.votes_[neighbors] * weights[:, :, None]).sum(axis=1)
                predictions.append(self.classes_[score.argmax(axis=1)])
            else:
                predictions.append(np.average(self.y_[neighbors], weights=weights, axis=1))
        return np.concatenate(predictions)


class LeastSquares:
    def fit(self, x, y):
        # Решаем задачу МНК для X с добавленной единицей под свободный член.
        design = np.column_stack((np.ones(len(x)), x))
        solution, *_ = np.linalg.lstsq(design, y, rcond=None)
        self.intercept_, self.coef_ = solution[0], solution[1:]
        return self

    def predict(self, x):
        return x @ self.coef_ + self.intercept_


class SoftmaxRegression:
    def __init__(self, *, C=1.0, max_iter=1000):
        self.C = C
        self.max_iter = max_iter

    def fit(self, x, y):
        self.classes_, labels = np.unique(y, return_inverse=True)
        design = np.column_stack((np.ones(len(x)), x))
        expected = np.eye(len(self.classes_))[labels]
        shape = (design.shape[1], len(self.classes_))
        penalty = 1 / (self.C * len(x))

        def objective(flat_weights):
            weights = flat_weights.reshape(shape)
            logits = design @ weights
            # Средняя кросс-энтропия и L2-штраф без свободного члена.
            loss = np.mean(logsumexp(logits, axis=1) - logits[np.arange(len(x)), labels])
            loss += 0.5 * penalty * np.square(weights[1:]).sum()
            gradient = design.T @ (softmax(logits, axis=1) - expected) / len(x)
            gradient[1:] += penalty * weights[1:]
            return loss, gradient.ravel()

        result = minimize(
            objective, np.zeros(np.prod(shape)), method="L-BFGS-B", jac=True,
            options={"maxiter": self.max_iter, "gtol": 1e-5},
        )
        if not result.success:
            raise RuntimeError(f"Softmax optimization failed: {result.message}")
        self.weights_ = result.x.reshape(shape)
        return self

    def predict(self, x):
        logits = self.weights_[0] + x @ self.weights_[1:]
        return self.classes_[logits.argmax(axis=1)]


@dataclass
class Node:
    value: float | np.ndarray
    feature: int | None = None
    threshold: float = 0.0
    left: int | None = None
    right: int | None = None


class DecisionTree:
    def __init__(
        self, *, classification, max_depth=None, min_samples_leaf=1,
        max_features=None, random_state=42,
    ):
        self.classification = classification
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.random_state = random_state

    def fit(self, x, y):
        self.nodes_ = []
        rng = np.random.default_rng(self.random_state)
        feature_count = x.shape[1]
        if self.max_features == "sqrt":
            feature_count = max(1, int(sqrt(feature_count)))
        elif isinstance(self.max_features, float):
            feature_count = max(1, int(self.max_features * feature_count))

        if self.classification:
            self.classes_, labels = np.unique(y, return_inverse=True)
            targets = np.eye(len(self.classes_))[labels]
        else:
            targets = np.asarray(y, dtype=float)[:, None]

        def build(indices, depth):
            sample = targets[indices]
            mean = sample.mean(axis=0)
            value = mean if self.classification else float(mean[0])
            node = Node(value)
            index = len(self.nodes_)
            self.nodes_.append(node)
            if (
                len(indices) < 2 * self.min_samples_leaf
                or (self.max_depth is not None and depth >= self.max_depth)
                or np.all(sample == sample[0])
            ):
                return index

            # Центрирование сохраняет порядок кандидатов и уменьшает ошибку округления.
            centered = sample - mean
            features = rng.permutation(x.shape[1])
            best_gain, best = 0.0, None
            for feature_number, feature in enumerate(features):
                if feature_number >= feature_count and best is not None:
                    break
                column = x[indices, feature]
                sort_order = column.argsort(kind="stable")
                ordered = column[sort_order]
                cuts = np.flatnonzero(ordered[:-1] < ordered[1:]) + 1
                cuts = cuts[
                    (cuts >= self.min_samples_leaf)
                    & (cuts <= len(indices) - self.min_samples_leaf)
                ]
                if len(cuts) == 0:
                    continue

                # Уменьшение взвешенной Gini или суммы квадратов через суммы слева.
                cumulative = np.cumsum(centered[sort_order], axis=0)
                left_sum = cumulative[cuts - 1]
                gain = np.square(left_sum).sum(axis=1) * (
                    1 / cuts + 1 / (len(indices) - cuts)
                )
                best_position = gain.argmax()
                if best is None or gain[best_position] > best_gain + 1e-12:
                    cut = cuts[best_position]
                    best_gain = gain[best_position]
                    best = feature, (ordered[cut - 1] + ordered[cut]) / 2, sort_order, cut

            if best is not None:
                node.feature, node.threshold, order, cut = best
                node.left = build(indices[order[:cut]], depth + 1)
                node.right = build(indices[order[cut:]], depth + 1)
            return index

        build(np.arange(len(y)), 0)
        return self

    def apply(self, x):
        leaves = np.empty(len(x), dtype=np.intp)
        stack = [(0, np.arange(len(x)))]
        while stack:
            index, rows = stack.pop()
            if len(rows) == 0:
                continue
            node = self.nodes_[index]
            if node.feature is None:
                leaves[rows] = index
            else:
                left = x[rows, node.feature] <= node.threshold
                stack.extend(((node.left, rows[left]), (node.right, rows[~left])))
        return leaves

    def leaf_values(self, x):
        values = np.asarray([node.value for node in self.nodes_])
        return values[self.apply(x)]

    def predict(self, x):
        values = self.leaf_values(x)
        if self.classification:
            return self.classes_[values.argmax(axis=1)]
        return values


class RandomForest:
    def __init__(
        self, *, classification, n_estimators=30, max_depth=8,
        min_samples_leaf=1, max_features="sqrt", random_state=42,
    ):
        self.classification = classification
        self.n_estimators = n_estimators
        self.tree_params = dict(
            max_depth=max_depth, min_samples_leaf=min_samples_leaf, max_features=max_features,
        )
        self.random_state = random_state

    def fit(self, x, y):
        self.trees_ = []
        self.classes_ = np.unique(y) if self.classification else None
        rng = np.random.default_rng(self.random_state)
        for _ in range(self.n_estimators):
            # Бутстреп по строкам обучающего набора и случайные признаки в каждом узле.
            sample = rng.integers(len(y), size=len(y))
            tree = DecisionTree(
                classification=self.classification,
                random_state=int(rng.integers(2 ** 32)), **self.tree_params,
            )
            self.trees_.append(tree.fit(x[sample], y[sample]))
        return self

    def predict(self, x):
        if not self.classification:
            return np.mean([tree.predict(x) for tree in self.trees_], axis=0)
        probabilities = np.zeros((len(x), len(self.classes_)))
        for tree in self.trees_:
            columns = np.searchsorted(self.classes_, tree.classes_)
            probabilities[:, columns] += tree.leaf_values(x)
        return self.classes_[probabilities.argmax(axis=1)]


class GradientBoosting:
    def __init__(
        self, *, classification, n_estimators=30, learning_rate=0.1,
        max_depth=2, min_samples_leaf=5, max_features=None, random_state=42,
    ):
        self.classification = classification
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.tree_params = dict(
            max_depth=max_depth, min_samples_leaf=min_samples_leaf, max_features=max_features,
        )
        self.random_state = random_state

    def _new_tree(self, rng):
        return DecisionTree(
            classification=False, random_state=int(rng.integers(2 ** 32)), **self.tree_params,
        )

    def fit(self, x, y):
        self.stages_ = []
        rng = np.random.default_rng(self.random_state)
        if not self.classification:
            self.initial_ = float(np.mean(y))
            prediction = np.full(len(y), self.initial_)
            for _ in range(self.n_estimators):
                tree = self._new_tree(rng).fit(x, y - prediction)
                prediction += self.learning_rate * tree.predict(x)
                self.stages_.append((tree,))
            return self

        self.classes_, labels = np.unique(y, return_inverse=True)
        n_classes = len(self.classes_)
        expected = np.eye(n_classes)[labels]
        self.initial_ = np.log(expected.mean(axis=0))
        logits = np.tile(self.initial_, (len(y), 1))
        for _ in range(self.n_estimators):
            probabilities = softmax(logits, axis=1)
            residual = expected - probabilities
            stage = []
            for label in range(n_classes):
                tree = self._new_tree(rng).fit(x, residual[:, label])
                leaf = tree.apply(x)
                size = len(tree.nodes_)
                numerator = np.bincount(leaf, weights=residual[:, label], minlength=size)
                p = probabilities[:, label]
                denominator = np.bincount(leaf, weights=p * (1 - p), minlength=size)
                # Обновление Ньютона в листе для многоклассовой log-loss.
                values = np.divide(
                    (1 - 1 / n_classes) * numerator, denominator,
                    out=np.zeros(size), where=denominator > 1e-12,
                )
                for index in np.unique(leaf):
                    tree.nodes_[index].value = values[index]
                logits[:, label] += self.learning_rate * values[leaf]
                stage.append(tree)
            self.stages_.append(stage)
        return self

    def predict(self, x):
        if not self.classification:
            value = np.full(len(x), self.initial_)
            for (tree,) in self.stages_:
                value += self.learning_rate * tree.predict(x)
            return value
        logits = np.tile(self.initial_, (len(x), 1))
        for stage in self.stages_:
            for label, tree in enumerate(stage):
                logits[:, label] += self.learning_rate * tree.predict(x)
        return self.classes_[logits.argmax(axis=1)]
