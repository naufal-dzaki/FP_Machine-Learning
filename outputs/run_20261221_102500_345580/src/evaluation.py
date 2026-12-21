import time
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    roc_auc_score,
)

from config import COST_RATIOS
from src.common import display
from src.modeling.models import FINAL_PARAMS, TreeWeightedQGNB


# ==============================================================================
# Metrics
# ==============================================================================


def score33(model, X) -> np.ndarray:
    """Menghitung probabilitas prediksi kelas positif dan memvalidasi nilainya."""
    probs = np.asarray(model.predict_proba(X)[:, 1], dtype=float)
    if not np.isfinite(probs).all():
        raise ValueError("Non-finite scores")
    return probs


def threshold33(y, p, ratio: float = 10, objective: str = "cost") -> float:
    """Mencari threshold optimal berdasarkan biaya (cost) atau skor F1."""
    y = np.asarray(y)
    p = np.asarray(p)

    sort_idx = np.argsort(-p, kind="stable")
    scores_sorted = p[sort_idx]
    labels_sorted = y[sort_idx]

    ends = np.r_[np.flatnonzero(np.diff(scores_sorted) != 0), len(scores_sorted) - 1]
    tp = np.r_[0, np.cumsum(labels_sorted == 1)[ends]]
    fp = np.r_[0, np.cumsum(labels_sorted == 0)[ends]]
    fn = y.sum() - tp

    thresholds_arr = np.r_[np.nextafter(1.0, np.inf), scores_sorted[ends]]
    cost = ratio * fn + fp
    f1 = 2 * tp / np.maximum(2 * tp + fp + fn, 1)

    if objective == "cost":
        order = np.lexsort((-thresholds_arr, -f1, cost))
    else:
        order = np.lexsort((-thresholds_arr, cost, -f1))

    return float(thresholds_arr[order[0]])


def met33(y, p, threshold: float, ratio: float = 10) -> dict:
    """Menghitung metrik klasifikasi dan total cost pada threshold tertentu."""
    tn, fp, fn, tp = confusion_matrix(y, p >= threshold, labels=[0, 1]).ravel()
    total_cost = ratio * fn + fp

    return {
        "ap": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "cost": total_cost,
        "cost_per_1000": 1000 * total_cost / len(y),
    }


def threshold_table(y, p, ratio: float = 10) -> pd.DataFrame:
    """Membuat tabel evaluasi metrik di seluruh kandidat threshold unik."""
    y = np.asarray(y)
    p = np.asarray(p)

    sort_idx = np.argsort(-p, kind="stable")
    scores_sorted = p[sort_idx]
    labels_sorted = y[sort_idx]

    ends = np.r_[np.flatnonzero(np.diff(scores_sorted) != 0), len(scores_sorted) - 1]
    tp = np.r_[0, np.cumsum(labels_sorted == 1)[ends]]
    fp = np.r_[0, np.cumsum(labels_sorted == 0)[ends]]
    fn = y.sum() - tp

    return pd.DataFrame(
        {
            "threshold": np.r_[np.nextafter(1.0, np.inf), scores_sorted[ends]],
            "precision": tp / np.maximum(tp + fp, 1),
            "recall": tp / max(y.sum(), 1),
            "f1": 2 * tp / np.maximum(2 * tp + fp + fn, 1),
            "f2": 5 * tp / np.maximum(5 * tp + fp + 4 * fn, 1),
            "cost": ratio * fn + fp,
        }
    )


def thresholds(y, p) -> dict:
    """Menentukan berbagai kandidat threshold berdasarkan skenario evaluasi."""
    df_thr = threshold_table(y, p)
    out = {}

    for key, col in [("cost", "cost"), ("f1", "f1"), ("f2", "f2")]:
        if key == "f2":
            best_row = df_thr.sort_values([col, "threshold"], ascending=[False, False]).iloc[0]
            out[key] = float(best_row.threshold)
        else:
            out[key] = threshold33(y, p, objective=key)

    target_configs = [
        ("precision80", df_thr["precision"] >= 0.8, "recall"),
        ("recall80", df_thr["recall"] >= 0.8, "precision"),
    ]
    for key, mask, sort_col in target_configs:
        subset = df_thr[mask]
        if subset.empty:
            out[key] = None
        else:
            best_row = subset.sort_values(
                [sort_col, "cost", "threshold"], ascending=[False, True, False]
            ).iloc[0]
            out[key] = float(best_row.threshold)

    return out


def evaluate(y, p, threshold: float, ratio: float = 10) -> dict:
    """Menghitung metrik lengkap termasuk akurasi."""
    metrics = met33(y, p, threshold, ratio)
    metrics["accuracy"] = (metrics["TP"] + metrics["TN"]) / len(y)
    return metrics


# ==============================================================================
# Evaluation
# ==============================================================================


def evaluate_test(out_dir: Path, models33, X_test, y_test, thr33, nested33):
    """Mengevaluasi seluruh model pada data uji dan menyimpan hasil ke CSV."""
    out_dir = Path(out_dir)
    test_scores = {name: score33(model, X_test) for name, model in models33.items()}

    eval_rows = [
        {"model": model_name, "setting": setting, "threshold": thr, **evaluate(y_test, test_scores[model_name], thr)}
        for model_name, model_thrs in thr33.items()
        for setting, thr in model_thrs.items()
        if thr is not None
    ]
    test_results = pd.DataFrame(eval_rows)
    test_results.to_csv(out_dir / "test_results.csv", index=False)

    pd.DataFrame({"y_true": y_test, **test_scores}).to_csv(out_dir / "test_scores.csv", index=False)

    display(test_results.query('setting == "cost"').sort_values("cost"))
    display(test_results.query('setting == "f1"').sort_values("f1", ascending=False))

    agg_confusion = (
        nested33.query('setting in ["cost", "f1"]')
        .groupby(["model", "setting"])[["TP", "FP", "FN", "TN", "cost"]]
        .sum()
    )
    agg_confusion.to_csv(out_dir / "aggregate_confusion.csv")
    display(agg_confusion)

    return test_scores, test_results, agg_confusion


# ==============================================================================
# Analysis
# ==============================================================================


def analyze(
    out_dir: Path,
    models33,
    num_cols,
    feature_folds,
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    tscore33,
    vscore33,
):
    """Menjalankan analisis feature importance, stabilitas fitur, ablasi, sensitivitas biaya, dan latensi."""
    out_dir = Path(out_dir)

    # 1. Feature Importance & Selected Features (Model M20)
    m20 = models33["M20"]
    selected_df = pd.DataFrame(
        {
            "feature": num_cols,
            "importance": m20.tree_.feature_importances_,
            "selected": np.isin(num_cols, m20.selected_features_),
        }
    ).sort_values("importance", ascending=False)

    display(selected_df)
    selected_df.to_csv(out_dir / "selected_features.csv", index=False)

    # 2. Stabilitas Fitur Lintas Fold
    folds_df = pd.DataFrame(feature_folds)
    stability_df = (
        folds_df.groupby(["model", "feature"])
        .agg(folds_selected=("fold", "nunique"), mean_weight=("weight", "mean"))
        .reset_index()
    )
    total_folds_per_model = folds_df.groupby("model")["fold"].nunique()
    stability_df["frequency"] = stability_df["folds_selected"] / stability_df["model"].map(total_folds_per_model)

    stability_df.to_csv(out_dir / "feature_stability.csv", index=False)
    m20_stability = stability_df.query('model == "M20"')
    display(m20_stability)

    ax = m20_stability.plot.barh(x="feature", y="frequency", legend=False, xlim=(0, 1.05))
    ax.figure.tight_layout()
    ax.figure.savefig(out_dir / "feature_stability.png", dpi=180)
    plt.show()

    # 3. Studi Ablasi (Parameter gamma & beta)
    ablation_configs = {
        "A00": FINAL_PARAMS,
        "A10": dict(FINAL_PARAMS, gamma=0.25),
        "A01": dict(FINAL_PARAMS, beta=0.5),
        "A11": dict(FINAL_PARAMS, gamma=0.25, beta=0.5),
    }
    ablation_rows = []
    for name, params in ablation_configs.items():
        model = TreeWeightedQGNB(**params).fit(X_train, y_train)
        val_probs = score33(model, X_val)
        opt_thr = threshold33(y_val, val_probs)
        test_probs = score33(model, X_test)

        ablation_rows.append(
            {
                "model": name,
                "gamma": params["gamma"],
                "beta": params["beta"],
                "threshold": opt_thr,
                **evaluate(y_test, test_probs, opt_thr),
            }
        )

    ablation_df = pd.DataFrame(ablation_rows)
    ablation_df.to_csv(out_dir / "ablation.csv", index=False)
    display(ablation_df)

    # 4. Analisis Sensitivitas Cost Ratio
    sensitivity_rows = [
        {
            "model": name,
            "ratio": ratio,
            "threshold": thr,
            **evaluate(y_test, tscore33[name], thr, ratio),
        }
        for name in models33
        for ratio in COST_RATIOS
        for thr in [threshold33(y_val, vscore33[name], ratio)]
    ]
    sensitivity_df = pd.DataFrame(sensitivity_rows)
    sensitivity_df.to_csv(out_dir / "cost_sensitivity.csv", index=False)

    # 5. Benchmark Latensi Inferensi & Ukuran Model
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    latency_rows = []
    for name, model in models33.items():
        score33(model, X_test.iloc[:100])  # Warm-up
        times = []
        for _ in range(3):
            start_time = time.perf_counter()
            score33(model, X_test)
            times.append(time.perf_counter() - start_time)

        model_path = models_dir / f"{name}.joblib"
        joblib.dump(model, model_path, compress=3)

        latency_rows.append(
            {
                "model": name,
                "median_batch_s": np.median(times),
                "batch_size": len(X_test),
                "bytes": model_path.stat().st_size,
            }
        )

    latency_df = pd.DataFrame(latency_rows)
    latency_df.to_csv(out_dir / "inference.csv", index=False)
    display(latency_df.sort_values("median_batch_s"))
