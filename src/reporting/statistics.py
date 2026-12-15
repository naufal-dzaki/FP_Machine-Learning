import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from config import BOOTSTRAP_N
from src.common import display


def run(
    report_dir: Path,
    read_report,
    save_table,
    save_fig,
    meta_report: dict,
    cost_ratio: float,
    folds_report,
    green,
    orange,
    blue,
    gray,
    red,
    model_color,
    split_report,
    counts_report: np.ndarray,
    source_report_dir: Path,
    folds_df: pd.DataFrame,
    test_df: pd.DataFrame,
    full_df: pd.DataFrame,
):
    """Menjalankan audit prediksi out-of-fold, selisih berpasangan per fold, dan uji bootstrap."""
    source_report_dir = Path(source_report_dir)

    # 1. Muat skor test, threshold, dan daftar model pembanding
    scores_df = read_report("test_scores.csv")
    thresholds_map = json.loads(
        (source_report_dir / "thresholds.json").read_text(encoding="utf-8")
    )
    y_true = scores_df["y_true"].to_numpy(dtype=int)
    assert set(y_true) == {0, 1}

    baselines = [
        "DT_S1",
        "DT_S2",
        "GNB_S1",
        "QGNB_S1",
        "M8_QGNB_FS",
        "M17_DT_FS",
        "XGB_S2",
    ]
    all_models = ["M20"] + baselines

    # 2. Audit prediksi tersimpan secara bertahap (chunked) tanpa memuat seluruh CSV ke memori
    audit_parts = []
    seen_masks = {}
    total_samples = int(counts_report.sum())
    reference_y = np.full(total_samples, -1, dtype=np.int8)
    threshold_lookup = folds_df.set_index(["model", "setting", "fold"])["threshold"]

    pred_chunks = pd.read_csv(
        source_report_dir / "nested_predictions.csv.gz",
        chunksize=250_000,
        float_precision="round_trip",
    )
    for chunk in pred_chunks:
        for (model_name, setting, fold), group_df in chunk.groupby(
            ["model", "setting", "fold"]
        ):
            row_ids = group_df["row_id"].to_numpy(dtype=int)
            yy = group_df["y_true"].to_numpy(dtype=int)
            pp = group_df["pred"].to_numpy(dtype=int)

            assert ((row_ids >= 0) & (row_ids < total_samples)).all()
            assert len(np.unique(row_ids)) == len(row_ids)

            mask = seen_masks.setdefault(
                (model_name, setting),
                np.zeros(total_samples, dtype=bool),
            )
            assert not mask[row_ids].any()
            mask[row_ids] = True

            assert ((reference_y[row_ids] == -1) | (reference_y[row_ids] == yy)).all()
            reference_y[row_ids] = yy

            expected_pred = (
                group_df["score"].to_numpy()
                >= threshold_lookup.loc[(model_name, setting, fold)]
            ).astype(int)
            assert np.array_equal(pp, expected_pred)

            audit_parts.append(
                {
                    "model": model_name,
                    "setting": setting,
                    "fold": fold,
                    "TP": int(((yy == 1) & (pp == 1)).sum()),
                    "FP": int(((yy == 0) & (pp == 1)).sum()),
                    "FN": int(((yy == 1) & (pp == 0)).sum()),
                    "TN": int(((yy == 0) & (pp == 0)).sum()),
                }
            )

    audit_df = (
        pd.DataFrame(audit_parts)
        .groupby(["model", "setting", "fold"])[["TP", "FP", "FN", "TN"]]
        .sum()
        .sort_index()
    )
    expected_df = (
        folds_df.query('setting in ["cost", "f1"]')
        .set_index(["model", "setting", "fold"])[["TP", "FP", "FN", "TN"]]
        .sort_index()
    )
    pd.testing.assert_frame_equal(audit_df, expected_df, check_dtype=False)

    for model_name, setting in full_df.query('setting in ["cost", "f1"]')[
        ["model", "setting"]
    ].itertuples(index=False, name=None):
        assert seen_masks[(model_name, setting)].all()

    save_table(audit_df.reset_index(), "outer_prediction_audit.csv", "statistics")
    del seen_masks, audit_parts

    # 3. Selisih metrik berpasangan per fold (deskriptif; fold training saling tumpang tindih)
    paired_rows = []
    for setting in ["cost", "f1"]:
        for metric in ["ap", "f1", "cost_per_1000"]:
            pivoted = folds_df.query("setting == @setting").pivot(
                index="fold", columns="model", values=metric
            )
            for baseline in baselines:
                deltas = (pivoted["M20"] - pivoted[baseline]).dropna()
                paired_rows.append(
                    {
                        "setting": setting,
                        "baseline": baseline,
                        "metric": metric,
                        "mean_delta": deltas.mean(),
                        "sd_delta": deltas.std(),
                        "folds": len(deltas),
                    }
                )

    save_table(
        pd.DataFrame(paired_rows),
        "outer_paired_descriptive.csv",
        "statistics",
    )

    # 4. Pra-komputasi grup skor untuk perhitungan AP eksak yang cepat saat bootstrap
    score_groups = {}
    binary_decisions = {}

    for model_name in all_models:
        scores = scores_df[model_name].to_numpy()
        assert np.isfinite(scores).all()

        unique_scores, inverse_idx = np.unique(scores, return_inverse=True)
        score_groups[model_name] = (
            len(unique_scores) - 1 - inverse_idx,
            len(unique_scores),
        )

        for setting in ["cost", "f1"]:
            thr = thresholds_map[model_name][setting]
            assert thr is not None

            pred_mask = scores >= thr
            binary_decisions[(model_name, setting)] = pred_mask

            ref_row = test_df.query(
                "model == @model_name and setting == @setting"
            ).iloc[0]
            assert int((pred_mask & (y_true == 1)).sum()) == ref_row["TP"]
            assert int((pred_mask & (y_true == 0)).sum()) == ref_row["FP"]

    pos_indices = np.flatnonzero(y_true == 1)
    neg_indices = np.flatnonzero(y_true == 0)

    def compute_weighted_metrics(weights: np.ndarray) -> dict:
        out = {}
        weighted_pos = weights * y_true
        weighted_neg = weights * (1 - y_true)
        total_pos = weighted_pos.sum()

        for model_name in all_models:
            group_ids, num_groups = score_groups[model_name]
            tp_bins = np.bincount(group_ids, weights=weighted_pos, minlength=num_groups)
            fp_bins = np.bincount(group_ids, weights=weighted_neg, minlength=num_groups)

            cum_tp = tp_bins.cumsum()
            cum_fp = fp_bins.cumsum()
            denom = cum_tp + cum_fp
            precision = np.divide(
                cum_tp,
                denom,
                out=np.zeros(num_groups),
                where=denom > 0,
            )
            ap = float(np.sum(tp_bins * precision) / total_pos)

            for setting in ["cost", "f1"]:
                pred_mask = binary_decisions[(model_name, setting)]
                tp = weighted_pos[pred_mask].sum()
                fp = weighted_neg[pred_mask].sum()
                fn = total_pos - tp
                f1 = 2 * tp / (2 * tp + fp + fn)
                cost = cost_ratio * fn + fp
                out[(model_name, setting)] = np.array([ap, f1, cost])

        return out

    actual_metrics = compute_weighted_metrics(np.ones(len(y_true)))
    for model_name in all_models:
        assert np.isclose(
            actual_metrics[(model_name, "cost")][0],
            average_precision_score(y_true, scores_df[model_name]),
        )

    # 5. Stratified paired bootstrap resampling
    boot_n = BOOTSTRAP_N
    rng = np.random.default_rng(meta_report["seed"])
    draws = np.empty((boot_n, len(baselines), 2, 3))

    for i in range(boot_n):
        sampled_idx = np.r_[
            rng.choice(pos_indices, len(pos_indices), replace=True),
            rng.choice(neg_indices, len(neg_indices), replace=True),
        ]
        sample_weights = np.bincount(sampled_idx, minlength=len(y_true))
        boot_metrics = compute_weighted_metrics(sample_weights)

        for j, baseline in enumerate(baselines):
            for h, setting in enumerate(["cost", "f1"]):
                draws[i, j, h] = (
                    boot_metrics[("M20", setting)] - boot_metrics[(baseline, setting)]
                )

    boot_rows = []
    for j, baseline in enumerate(baselines):
        for h, setting in enumerate(["cost", "f1"]):
            for k, metric in enumerate(["ap", "f1", "cost"]):
                ci_low, ci_high = np.percentile(draws[:, j, h, k], [2.5, 97.5])
                delta_actual = (
                    actual_metrics[("M20", setting)]
                    - actual_metrics[(baseline, setting)]
                )[k]
                boot_rows.append(
                    {
                        "setting": setting,
                        "baseline": baseline,
                        "metric": metric,
                        "delta": delta_actual,
                        "ci_low": ci_low,
                        "ci_high": ci_high,
                    }
                )

    boot_df = pd.DataFrame(boot_rows)
    for setting in ["cost", "f1"]:
        save_table(
            boot_df.query("setting == @setting"),
            f"paired_bootstrap_{setting}.csv",
            "statistics",
        )

    display(boot_df.query('setting == "f1" and metric == "f1"'))
    return scores_df, y_true, boot_df, boot_n
