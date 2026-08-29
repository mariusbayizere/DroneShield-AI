"""Hand-rolled multinomial logistic regression, for trivial baselines.

sklearn is not on the approved dependency list (project rule 8), so this is
numpy, the same reason `src/common/metrics.py` is hand-rolled.

It exists to answer one recurring question: **how much of a model's headline
number could a trivial method get?** Phase 2 learned this the hard way -- the
acoustic CNN's 0.9812 only became interpretable next to a 4-feature logistic
regression scoring 0.9325 on the same split. Having the baseline in the
codebase means later phases can ask that question before training, not after.

Plain batch gradient descent on the softmax cross-entropy. No regularization
beyond optional weight decay, no early stopping, no tuning: a baseline that
needed tuning to be fair would not be a baseline.
"""

from __future__ import annotations

import numpy as np


def standardize(features: np.ndarray, mean: np.ndarray | None = None,
                std: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Zero-mean unit-variance columns. Fit on train, apply to test."""
    features = np.asarray(features, dtype=np.float64)
    if mean is None:
        mean = features.mean(axis=0)
    if std is None:
        std = features.std(axis=0)
    std = np.where(std < 1e-12, 1.0, std)  # a constant column contributes nothing
    return (features - mean) / std, mean, std


class SoftmaxRegression:
    """Multinomial logistic regression trained by batch gradient descent."""

    def __init__(self, n_classes: int, lr: float = 0.5, epochs: int = 2000,
                 weight_decay: float = 0.0, seed: int = 0):
        self.n_classes = n_classes
        self.lr = lr
        self.epochs = epochs
        self.weight_decay = weight_decay
        self.seed = seed
        self.weights: np.ndarray | None = None
        self.bias: np.ndarray | None = None

    @staticmethod
    def _softmax(logits: np.ndarray) -> np.ndarray:
        # Subtract the row max before exponentiating, or large logits overflow.
        shifted = logits - logits.max(axis=1, keepdims=True)
        exponentiated = np.exp(shifted)
        return exponentiated / exponentiated.sum(axis=1, keepdims=True)

    def fit(self, features: np.ndarray, labels: np.ndarray) -> "SoftmaxRegression":
        features = np.asarray(features, dtype=np.float64)
        labels = np.asarray(labels, dtype=np.int64)
        n_samples, n_features = features.shape
        rng = np.random.default_rng(self.seed)
        self.weights = rng.normal(0.0, 0.01, size=(n_features, self.n_classes))
        self.bias = np.zeros(self.n_classes)

        onehot = np.zeros((n_samples, self.n_classes))
        onehot[np.arange(n_samples), labels] = 1.0

        for _ in range(self.epochs):
            probabilities = self._softmax(features @ self.weights + self.bias)
            error = (probabilities - onehot) / n_samples
            gradient_w = features.T @ error + self.weight_decay * self.weights
            self.weights -= self.lr * gradient_w
            self.bias -= self.lr * error.sum(axis=0)
        return self

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        if self.weights is None:
            raise RuntimeError("fit() must be called before predict")
        return self._softmax(np.asarray(features, dtype=np.float64) @ self.weights
                             + self.bias)

    def predict(self, features: np.ndarray) -> np.ndarray:
        return self.predict_proba(features).argmax(axis=1)


def stratified_split(labels: np.ndarray, test_fraction: float = 0.3,
                     seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Class-balanced train/test indices.

    Stratified so a baseline is never handed an unbalanced test set that makes
    its accuracy look better or worse than the model's on the same data.
    """
    labels = np.asarray(labels)
    rng = np.random.default_rng(seed)
    train, test = [], []
    for label in np.unique(labels):
        indices = np.flatnonzero(labels == label)
        rng.shuffle(indices)
        cut = int(round(len(indices) * (1.0 - test_fraction)))
        train.extend(indices[:cut].tolist())
        test.extend(indices[cut:].tolist())
    return np.array(sorted(train)), np.array(sorted(test))
