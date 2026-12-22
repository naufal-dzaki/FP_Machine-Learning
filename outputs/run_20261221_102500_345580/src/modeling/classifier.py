import numpy as np
from joblib import Memory
from scipy.special import logsumexp
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import QuantileTransformer
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils.validation import check_is_fitted


# Cache the expensive fitted tree and transform, not labels from held-out folds.
# Cache key includes the actual training X/y and all relevant parameters.
def prepare(
    X: np.ndarray,
    y: np.ndarray,
    k: int,
    depth: int,
    leaf: int,
    criterion: str,
    class_weight: dict | str | None,
    n_quantiles: int,
    subsample: int,
    seed: int,
):
    """Melakukan imputasi, seleksi fitur berbasis Decision Tree, dan transformasi kuantil."""
    imputer = SimpleImputer(strategy="median")
    z = imputer.fit_transform(X)

    tree = DecisionTreeClassifier(
        max_depth=depth,
        min_samples_leaf=leaf,
        criterion=criterion,
        class_weight=class_weight,
        random_state=seed,
    )
    tree.fit(z, y)

    importance = tree.feature_importances_
    order = np.argsort(-importance, kind="stable")
    idx = order[importance[order] > 1e-12][:k]
    if not len(idx):
        idx = order[:1]  # documented deterministic fallback for unsplit tree
    idx = np.sort(idx)

    qt = QuantileTransformer(
        n_quantiles=min(n_quantiles, len(y)),
        subsample=min(subsample, len(y)),
        output_distribution="normal",
        random_state=seed,
    )
    zz = qt.fit_transform(z[:, idx])

    counts = np.array([(y == c).sum() for c in (0, 1)])
    means = np.array([zz[y == c].mean(axis=0) for c in (0, 1)])
    variances = np.array([zz[y == c].var(axis=0) for c in (0, 1)])
    max_var = zz.var(axis=0).max()

    return imputer, tree, idx, qt, counts, means, variances, max_var


class TreeWeightedQGNB(ClassifierMixin, BaseEstimator):
    """Gaussian Naive Bayes dengan seleksi fitur Decision Tree, Quantile Transform, dan bobot fitur."""

    def __init__(
        self,
        k: int = 5,
        depth: int = 6,
        leaf: int = 20,
        criterion: str = "entropy",
        class_weight: dict | str | None = None,
        n_quantiles: int = 500,
        subsample: int = 10000,
        smoothing: float = 10.0,
        gamma: float = 0.0,
        beta: float = 0.0,
        pool: str = "sample",
        seed: int = 42,
        cache_dir: str | None = None,
    ):
        self.k = k
        self.depth = depth
        self.leaf = leaf
        self.criterion = criterion
        self.class_weight = class_weight
        self.n_quantiles = n_quantiles
        self.subsample = subsample
        self.smoothing = smoothing
        self.gamma = gamma
        self.beta = beta
        self.pool = pool
        self.seed = seed
        self.cache_dir = cache_dir

    def fit(self, X, y):
        """Melatih model pada data X dan target biner y."""
        X_arr = np.asarray(X, dtype=float)
        y_arr = np.asarray(y, dtype=int)

        self.feature_names_in_ = np.asarray(
            getattr(X, "columns", np.arange(X_arr.shape[1]))
        )

        if set(np.unique(y_arr)) != {0, 1}:
            raise ValueError("Both classes required")
        if self.gamma < 0 or not 0 <= self.beta <= 1 or self.smoothing < 0:
            raise ValueError("Invalid hyperparameters")

        prepare_fn = (
            Memory(self.cache_dir, verbose=0).cache(prepare)
            if self.cache_dir
            else prepare
        )
        (
            self.imputer_,
            self.tree_,
            self.indices_,
            self.quantile_,
            counts,
            self.theta_,
            raw_var,
            max_var,
        ) = prepare_fn(
            X_arr,
            y_arr,
            self.k,
            self.depth,
            self.leaf,
            self.criterion,
            self.class_weight,
            self.n_quantiles,
            self.subsample,
            self.seed,
        )

        self.classes_ = np.array([0, 1])
        self.n_features_in_ = X_arr.shape[1]
        self.class_prior_ = counts / counts.sum()

        # Pooled within-class variance, sample-weighted or class-balanced sensitivity
        pool_weights = counts if self.pool == "sample" else None
        pooled_var = np.average(raw_var, axis=0, weights=pool_weights)

        self.epsilon_ = max(self.smoothing * max_var, 1e-12)
        self.var_ = (1 - self.beta) * raw_var + self.beta * pooled_var + self.epsilon_

        raw_weights = (self.tree_.feature_importances_[self.indices_] + 1e-12) ** self.gamma
        self.weights_ = len(raw_weights) * raw_weights / raw_weights.sum()
        self.selected_features_ = self.feature_names_in_[self.indices_]

        return self

    def predict_log_proba(self, X) -> np.ndarray:
        """Menghitung log-probabilitas terkalibrasi untuk setiap kelas."""
        check_is_fitted(self, "weights_")

        X_arr = np.asarray(X, dtype=float)
        imputed = self.imputer_.transform(X_arr)[:, self.indices_]
        z = self.quantile_.transform(imputed)

        log_likelihood = -0.5 * (
            np.log(2 * np.pi * self.var_)[None, :, :]
            + (z[:, None, :] - self.theta_[None, :, :]) ** 2 / self.var_[None, :, :]
        )
        joint_log_prob = (
            np.log(self.class_prior_)[None, :]
            + (log_likelihood * self.weights_[None, None, :]).sum(axis=2)
        )
        return joint_log_prob - logsumexp(joint_log_prob, axis=1, keepdims=True)

    def predict_proba(self, X) -> np.ndarray:
        """Menghitung probabilitas prediksi untuk setiap kelas."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X) -> np.ndarray:
        """Memprediksi label kelas biner (0 atau 1)."""
        return self.classes_[np.argmax(self.predict_log_proba(X), axis=1)]
