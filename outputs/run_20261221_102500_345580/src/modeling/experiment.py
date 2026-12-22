import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from config import INNER_FOLDS, N_JOBS, OUTER_FOLDS, SEED
from src.common import display
from src.evaluation import evaluate, met33, score33, threshold33, thresholds
from src.modeling.models import TreeWeightedQGNB, base33


# ==============================================================================
# Training
# ==============================================================================


def train(out_dir: Path, X_train, y_train, X_val, y_val):
    """Melatih seluruh model baseline pada data train dan menentukan threshold optimal pada validation."""
    out_dir = Path(out_dir)
    models = {}
    training_logs = []

    for name, estimator in base33.items():
        start_time = time.perf_counter()
        models[name] = clone(estimator).fit(X_train, y_train)
        elapsed = time.perf_counter() - start_time

        training_logs.append({"model": name, "training_s": elapsed})
        print(f"{name}: {elapsed:.4f}s", flush=True)

    pd.DataFrame(training_logs).to_csv(out_dir / "training_time.csv", index=False)
    print("Fitur M20:", models["M20"].selected_features_)

    val_scores = {name: score33(model, X_val) for name, model in models.items()}
    val_thresholds = {name: thresholds(y_val, probs) for name, probs in val_scores.items()}

    val_rows = [
        {
            "model": name,
            "setting": setting,
            "threshold": thr,
            **evaluate(y_val, probs, thr),
        }
        for name, probs in val_scores.items()
        for setting, thr in val_thresholds[name].items()
        if thr is not None
    ]
    val_df = pd.DataFrame(val_rows)
    val_df.to_csv(out_dir / "validation.csv", index=False)
    (out_dir / "thresholds.json").write_text(
        json.dumps(val_thresholds, indent=2),
        encoding="utf-8",
    )

    display(val_df.query('model == "M20"'))
    display(val_df.query('setting == "f1"').sort_values("f1", ascending=False))

    return models, val_scores, val_thresholds


# ==============================================================================
# Nested Cross-Validation
# ==============================================================================


def nested_cv(
    out_dir: Path,
    cache_dir: str,
    X,
    y,
    num_cols: list[str],
    run_staged: bool,
):
    """Menjalankan nested stratified cross-validation dengan opsional stagewise hyperparameter search."""
    out_dir = Path(out_dir)

    def get_oof_scores(estimator, X_fold, y_fold, cv):
        return cross_val_predict(
            clone(estimator),
            X_fold,
            y_fold,
            cv=cv,
            method="predict_proba",
            n_jobs=N_JOBS,
        )[:, 1]

    def search_configs(label: str, configs: list[dict], X_fold, y_fold, cv):
        rows = []
        best = None
        for params in configs:
            estimator = TreeWeightedQGNB(**params, cache_dir=cache_dir)
            oof_probs = get_oof_scores(estimator, X_fold, y_fold, cv)
            ap = average_precision_score(y_fold, oof_probs)
            opt_thr = threshold33(y_fold, oof_probs)
            cost = met33(y_fold, oof_probs, opt_thr)["cost"]

            rows.append(
                {
                    "model": label,
                    "params": json.dumps(params),
                    "oof_ap": ap,
                    "oof_cost": cost,
                }
            )
            # AP primary for tuning, cost secondary; threshold is tuned separately.
            score_key = (ap, -cost)
            if best is None or score_key > best[0]:
                best = (score_key, params, oof_probs)

        return best[1], best[2], rows

    # Stagewise search, repeated wholly within each outer training fold.
    # Cache avoids repeated fitting of the same tree/quantile when only NB parameters change.
    base_params = {
        "k": 5,
        "depth": 6,
        "leaf": 20,
        "criterion": "entropy",
        "class_weight": None,
        "n_quantiles": 500,
        "subsample": 10000,
        "smoothing": 10.0,
        "gamma": 0.0,
        "beta": 0.0,
    }

    def run_staged_search(X_fold, y_fold, cv):
        search_logs = []
        winners = {}
        oof_scores = {}

        def evaluate_stage(label: str, configs: list[dict]):
            best_params, best_oof, logs = search_configs(label, configs, X_fold, y_fold, cv)
            search_logs.extend(logs)
            return best_params, best_oof

        # Tahap 1: Jumlah fitur (k) & smoothing
        k_smoothing_grid = [
            dict(base_params, k=k, smoothing=val)
            for k in [2, 3, 4, 5, 6, 8]
            for val in [3.0, 10.0, 30.0, 100.0]
        ]
        best_p, best_s = evaluate_stage("M20_k_smoothing", k_smoothing_grid)

        # Tahap 2: Small one-factor neighborhood untuk struktur Decision Tree (termasuk incumbent)
        tree_deltas = [
            {"depth": 4},
            {"depth": 8},
            {"leaf": 10},
            {"leaf": 50},
            {"criterion": "gini"},
            {"class_weight": "balanced"},
        ]
        tree_grid = [best_p] + [dict(best_p, **delta) for delta in tree_deltas]
        best_p, best_s = evaluate_stage("M20_tree", tree_grid)

        # Tahap 3: Parameter QuantileTransformer
        quantile_grid = [
            best_p,
            dict(best_p, n_quantiles=250),
            dict(best_p, n_quantiles=1000),
            dict(best_p, subsample=50000),
        ]
        best_p, best_s = evaluate_stage("M20_quantile", quantile_grid)
        winners["M20"] = best_p
        oof_scores["M20"] = best_s

        # Tahap 4: Ekstensi pembobotan fitur (M21) & variance pooling (M22)
        gamma_grid = [dict(best_p, gamma=g) for g in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5]]
        p1, s1 = evaluate_stage("M21", gamma_grid)

        beta_pool_pairs = [
            (0.0, "sample"),
            (0.25, "sample"),
            (0.5, "sample"),
            (0.75, "sample"),
            (1.0, "sample"),
            (0.5, "balanced"),
            (1.0, "balanced"),
        ]
        beta_grid = [dict(best_p, beta=b, pool=pool_mode) for b, pool_mode in beta_pool_pairs]
        p2, s2 = evaluate_stage("M22", beta_grid)

        winners.update(M21=p1, M22=p2)
        oof_scores.update(M21=s1, M22=s2)

        # Combined only when both extensions win with nonzero strength on inner AP.
        if p1["gamma"] > 0 and p2["beta"] > 0:
            combined_grid = [
                dict(best_p, gamma=p1["gamma"], beta=p2["beta"], pool=p2["pool"]),
                p1,
                p2,
                best_p,
            ]
            p3, s3 = evaluate_stage("M23", combined_grid)
            winners["M23"] = p3
            oof_scores["M23"] = s3

        return winners, oof_scores, search_logs

    nested_rows = []
    nested_predictions = []
    nested_search = []
    feature_folds = []

    outer_cv = StratifiedKFold(n_splits=OUTER_FOLDS, shuffle=True, random_state=SEED + 101)

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X, y), start=1):
        start_time = time.perf_counter()
        X_tr, y_tr = X.iloc[train_idx], y[train_idx]
        X_te, y_te = X.iloc[test_idx], y[test_idx]

        inner_cv = StratifiedKFold(n_splits=INNER_FOLDS, shuffle=True, random_state=SEED + fold)

        candidates = {
            name: clone(model)
            for name, model in base33.items()
            if name not in ["M15_ANOVA", "M16_MI"]
        }
        oof_predictions = {
            name: get_oof_scores(model, X_tr, y_tr, inner_cv)
            for name, model in candidates.items()
        }

        winner = None
        if run_staged:
            tuned_params, tuned_oof, logs = run_staged_search(X_tr, y_tr, inner_cv)
            nested_search.extend({"fold": fold, **row} for row in logs)

            for name, params in tuned_params.items():
                tuned_name = f"{name}_TUNED"
                candidates[tuned_name] = TreeWeightedQGNB(**params, cache_dir=cache_dir)
                oof_predictions[tuned_name] = tuned_oof[name]

            selection_pool = ["M17_DT_FS"] + [f"{name}_TUNED" for name in tuned_params]
            winner = min(
                selection_pool,
                key=lambda k: (
                    met33(y_tr, oof_predictions[k], threshold33(y_tr, oof_predictions[k]))["cost"],
                    -average_precision_score(y_tr, oof_predictions[k]),
                ),
            )

        for name, model in candidates.items():
            fold_thresholds = thresholds(y_tr, oof_predictions[name])
            model.fit(X_tr, y_tr)
            test_probs = score33(model, X_te)

            report_names = [name] + (
                ["DT_GUIDED_SELECTION_PROCEDURE"] if name == winner else []
            )
            for report_name in report_names:
                for setting, thr in fold_thresholds.items():
                    if thr is None:
                        continue
                    nested_rows.append(
                        {
                            "fold": fold,
                            "model": report_name,
                            "chosen": name,
                            "setting": setting,
                            "threshold": thr,
                            **evaluate(y_te, test_probs, thr),
                        }
                    )
                    if setting in ["cost", "f1"]:
                        nested_predictions.append(
                            pd.DataFrame(
                                {
                                    "fold": fold,
                                    "row_id": test_idx,
                                    "model": report_name,
                                    "setting": setting,
                                    "y_true": y_te,
                                    "score": test_probs,
                                    "pred": (test_probs >= thr).astype("int8"),
                                }
                            )
                        )

            if isinstance(model, TreeWeightedQGNB):
                feature_folds.extend(
                    {"fold": fold, "model": name, "feature": feat, "weight": weight}
                    for feat, weight in zip(model.selected_features_, model.weights_)
                )
            elif name == "M17_DT_FS":
                selected_mask = model.named_steps["select"].get_support()
                selected_feats = np.asarray(num_cols)[selected_mask]
                feature_folds.extend(
                    {"fold": fold, "model": name, "feature": feat, "weight": 1.0}
                    for feat in selected_feats
                )

        # Checkpoint hasil per fold
        pd.DataFrame(nested_rows).to_csv(out_dir / "nested_folds.csv", index=False)
        pd.DataFrame(nested_search).to_csv(out_dir / "nested_search.csv", index=False)
        pd.DataFrame(feature_folds).to_csv(out_dir / "nested_features.csv", index=False)

        elapsed_min = (time.perf_counter() - start_time) / 60
        print(f"Fold {fold} | winner: {winner} | {elapsed_min:.2f} minutes", flush=True)

    nested_df = pd.DataFrame(nested_rows)
    nested_pred_df = pd.concat(nested_predictions, ignore_index=True)
    nested_pred_df.to_csv(
        out_dir / "nested_predictions.csv.gz",
        index=False,
        compression="gzip",
    )

    nested_summary_df = (
        nested_df.groupby(["model", "setting"])
        .agg(
            folds=("fold", "nunique"),
            ap_mean=("ap", "mean"),
            ap_std=("ap", "std"),
            f1_mean=("f1", "mean"),
            f1_std=("f1", "std"),
            recall_mean=("recall", "mean"),
            precision_mean=("precision", "mean"),
            cost_per_1000_mean=("cost_per_1000", "mean"),
            cost_per_1000_std=("cost_per_1000", "std"),
        )
        .reset_index()
    )
    nested_summary_df.to_csv(out_dir / "nested_summary.csv", index=False)
    display(nested_summary_df.query('setting == "f1"').sort_values("f1_mean", ascending=False))

    return nested_df, nested_pred_df, nested_summary_df, feature_folds
