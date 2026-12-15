from functools import partial

import numpy as np
import xgboost
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_selection import (
    SelectFromModel,
    SelectKBest,
    f_classif,
    mutual_info_classif,
)
from sklearn.impute import SimpleImputer
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import QuantileTransformer, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from config import SEED
from src.modeling.classifier import TreeWeightedQGNB


# ==============================================================================
# Pipeline & Classifier Helpers
# ==============================================================================


def qt(subsample: int = 10000) -> QuantileTransformer:
    """Membuat transformer kuantil dengan distribusi output normal."""
    return QuantileTransformer(
        n_quantiles=500,
        subsample=subsample,
        output_distribution="normal",
        random_state=SEED,
    )


def standard_pipe(clf) -> Pipeline:
    """Pipeline standar dengan imputasi median dan penskalaan Z-score."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", clf),
        ]
    )


def qpipe(smoothing: float = 1.0, selector=None) -> Pipeline:
    """Pipeline Quantile-Gaussian Naive Bayes dengan seleksi fitur opsional."""
    return Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("quantile", qt()),
            ("select", selector if selector is not None else "passthrough"),
            ("clf", GaussianNB(var_smoothing=smoothing)),
        ]
    )


class FoldWeightedXGB(ClassifierMixin, BaseEstimator):
    """Wrapper XGBoost yang menghitung scale_pos_weight secara dinamis per fold."""

    def fit(self, X, y):
        y_arr = np.asarray(y)
        pos_weight = float((y_arr == 0).sum() / (y_arr == 1).sum())

        xgb_clf = xgboost.XGBClassifier(
            n_estimators=400,
            max_depth=5,
            learning_rate=0.1,
            subsample=1.0,
            colsample_bytree=1.0,
            scale_pos_weight=pos_weight,
            eval_metric="logloss",
            random_state=SEED,
            n_jobs=1,
        )
        self.model_ = standard_pipe(xgb_clf).fit(X, y_arr)
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X) -> np.ndarray:
        return self.model_.predict_proba(X)

    def predict(self, X) -> np.ndarray:
        return self.model_.predict(X)


# ==============================================================================
# Konfigurasi Model & Kontrol Numerik
# ==============================================================================

DT_PARAMS = {
    "max_depth": 6,
    "min_samples_split": 50,
    "min_samples_leaf": 50,
    "criterion": "entropy",
    "ccp_alpha": 0.0,
    "random_state": SEED,
}

FINAL_PARAMS = {
    "k": 4,
    "depth": 6,
    "leaf": 20,
    "criterion": "entropy",
    "class_weight": None,
    "n_quantiles": 500,
    "subsample": 50000,
    "smoothing": 3.0,
    "gamma": 0.0,
    "beta": 0.0,
}

base33 = {
    "DT_S1": standard_pipe(DecisionTreeClassifier(**DT_PARAMS)),
    "DT_S2": standard_pipe(
        DecisionTreeClassifier(**DT_PARAMS, class_weight="balanced")
    ),
    "GNB_S1": standard_pipe(GaussianNB(var_smoothing=1.0)),
    "QGNB_S1": qpipe(),
    "M8_QGNB_FS": qpipe(5.0, SelectKBest(f_classif, k=10)),
    "M15_ANOVA": qpipe(7.5, SelectKBest(f_classif, k=10)),
    "M16_MI": qpipe(
        5.0,
        SelectKBest(
            partial(mutual_info_classif, random_state=SEED, n_neighbors=3),
            k=12,
        ),
    ),
    "M17_DT_FS": Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "select",
                SelectFromModel(
                    DecisionTreeClassifier(
                        max_depth=6,
                        min_samples_leaf=20,
                        criterion="entropy",
                        random_state=SEED,
                    ),
                    threshold=1e-12,
                    max_features=5,
                ),
            ),
            ("quantile", qt()),
            ("clf", GaussianNB(var_smoothing=10.0)),
        ]
    ),
    "XGB_S2": FoldWeightedXGB(),
    "M20": TreeWeightedQGNB(**FINAL_PARAMS),
}


def numerical_control() -> None:
    """Memverifikasi kesetaraan numerik TreeWeightedQGNB terhadap GaussianNB standar."""
    rng = np.random.default_rng(SEED)
    X_syn = rng.normal(size=(500, 8))
    y_syn = (X_syn[:, 0] + X_syn[:, 1] > 0.7).astype(int)

    model = TreeWeightedQGNB(k=5, smoothing=2.0).fit(X_syn, y_syn)
    z_syn = model.quantile_.transform(
        model.imputer_.transform(X_syn)[:, model.indices_]
    )
    ref_probs = GaussianNB(var_smoothing=2.0).fit(z_syn, y_syn).predict_proba(z_syn)

    np.testing.assert_allclose(
        model.predict_proba(X_syn),
        ref_probs,
        rtol=1e-10,
        atol=1e-10,
    )
    print("Numerical control passed:", FINAL_PARAMS)
