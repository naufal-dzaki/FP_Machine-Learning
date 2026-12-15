from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from src.common import display


# ==============================================================================
# Report Details
# ==============================================================================


def details(
    report_dir: Path,
    read_report,
    save_table,
    save_fig,
    meta_report: dict,
    cost_ratio: float,
    outer_folds: int,
    green: str,
    orange: str,
    blue: str,
    gray: str,
    red: str,
    model_color,
    split_report: pd.DataFrame,
    counts_report: np.ndarray,
) -> pd.DataFrame:
    """Membuat tabel dan grafik detail fitur, studi ablasi, sensitivitas biaya, dan efisiensi."""
    # 1. Feature Importance & Stabilitas Fitur M20
    importance_report = read_report("selected_features.csv")
    stability_report = read_report("feature_stability.csv")
    save_table(importance_report, "selected_features.csv")
    save_table(stability_report, "feature_stability.csv")

    top_imp = importance_report.sort_values("importance").tail(12)
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(
        top_imp["feature"],
        top_imp["importance"],
        color=[green if selected else gray for selected in top_imp["selected"]],
    )
    ax.bar_label(bars, fmt="%.3f", padding=3)
    ax.set(
        xlabel="Impurity-based importance",
        title="Decision Tree feature importance — M20",
        xlim=(0, max(top_imp["importance"]) * 1.2),
    )
    save_fig(fig, "08_feature_importance")

    m20_stab = stability_report.query('model == "M20"').sort_values("frequency")
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.barh(m20_stab["feature"], m20_stab["frequency"] * 100, color=green)
    ax.bar_label(
        bars,
        labels=[
            f"{int(k)}/{outer_folds} ({v:.0%})"
            for k, v in zip(m20_stab["folds_selected"], m20_stab["frequency"])
        ],
        padding=4,
    )
    ax.set(
        xlim=(0, 125),
        xlabel="Frekuensi seleksi (%)",
        title="Stabilitas fitur M20 — outer CV",
    )
    save_fig(fig, "09_feature_stability")

    # Jumlah fitur konfigurasi holdout historis; M20 diverifikasi dari metadata.
    feature_counts = pd.DataFrame(
        {
            "model": [
                "GNB_S1",
                "QGNB_S1",
                "M8_QGNB_FS",
                "M15_ANOVA",
                "M16_MI",
                "M17_DT_FS",
                "M20",
            ],
            "features": [
                34,
                34,
                10,
                10,
                12,
                5,
                len(meta_report["selected_features"]),
            ],
        }
    )
    total_features = len(meta_report["feature_columns"])
    feature_counts["reduction_pct"] = 100 * (1 - feature_counts["features"] / total_features)
    save_table(feature_counts, "feature_reduction.csv")
    display(feature_counts)

    # 2. Studi Ablasi & Sensitivitas Rasio Biaya
    ablation_report = read_report("ablation.csv")
    sensitivity_report = read_report("cost_sensitivity.csv")

    base_cost = ablation_report.query('model == "A00"')["cost"].iloc[0]
    ablation_report["delta_cost_vs_A00"] = ablation_report["cost"] - base_cost
    save_table(ablation_report, "ablation.csv")
    save_table(sensitivity_report, "cost_sensitivity.csv")
    display(ablation_report)

    fig, ax = plt.subplots(figsize=(7, 4))
    x_pos = np.arange(len(ablation_report))
    ax.bar(x_pos - 0.18, ablation_report["ap"], 0.36, label="AP", color=blue)
    ax.bar(x_pos + 0.18, ablation_report["f1"], 0.36, label="F1", color=green)
    ax.set(
        xticks=x_pos,
        xticklabels=ablation_report["model"],
        ylim=(0, 1),
        ylabel="Skor",
        title="Controlled ablation — test eksploratif (cost-tuned)",
    )
    ax.legend()
    save_fig(fig, "12_ablation")

    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name in ["M20", "DT_S1", "M8_QGNB_FS", "XGB_S2"]:
        sub = sensitivity_report.query("model == @model_name").sort_values("ratio")
        ax.plot(
            sub["ratio"],
            sub["cost"],
            marker="o",
            label=model_name,
            color=model_color(model_name),
        )
    ax.set(
        xlabel="Rasio biaya FN:FP (FP = 1)",
        ylabel="Total cost test (unit simulasi)",
        title="Sensitivitas biaya — threshold dituning di validation",
    )
    ax.legend()
    save_fig(fig, "13_cost_sensitivity", appendix=True)

    # 3. Efisiensi Inferensi & Ukuran Model
    eff_report = read_report("inference.csv")
    eff_report["transactions_per_second"] = (
        eff_report["batch_size"] / eff_report["median_batch_s"]
    )
    eff_report["microseconds_per_transaction"] = (
        1e6 * eff_report["median_batch_s"] / eff_report["batch_size"]
    )
    eff_report["size_kb"] = eff_report["bytes"] / 1000

    m20_eff = eff_report.query('model == "M20"').iloc[0]
    eff_report["speedup_M20_vs_model"] = (
        eff_report["median_batch_s"] / m20_eff["median_batch_s"]
    )
    eff_report["size_reduction_M20_pct"] = 100 * (
        1 - m20_eff["bytes"] / eff_report["bytes"]
    )
    save_table(eff_report, "inference_extended.csv")
    display(eff_report.sort_values("median_batch_s"))

    eff_plot_specs = [
        (
            "median_batch_s",
            "Waktu inferensi batch",
            "Detik (42.559 transaksi)",
            "10_inference",
            False,
        ),
        (
            "size_kb",
            "Ukuran file model terkompresi",
            "KB (1000 byte)",
            "11_model_size",
            True,
        ),
    ]
    for metric, title, xlabel, filename, is_appendix in eff_plot_specs:
        sorted_eff = eff_report.sort_values(metric, ascending=False)
        fig, ax = plt.subplots(figsize=(8, 5))
        bars = ax.barh(
            sorted_eff["model"],
            sorted_eff[metric],
            color=[model_color(k) for k in sorted_eff["model"]],
        )
        ax.bar_label(bars, fmt="%.3f", padding=3)
        ax.set(
            xlabel=xlabel,
            title=title,
            xlim=(0, sorted_eff[metric].max() * 1.2),
        )
        save_fig(fig, filename, appendix=is_appendix)

    return eff_report


# ==============================================================================
# Visualization
# ==============================================================================


def run(
    report_dir: Path,
    read_report,
    save_table,
    save_fig,
    meta_report: dict,
    cost_ratio: float,
    outer_folds: int,
    green: str,
    orange: str,
    blue: str,
    gray: str,
    red: str,
    model_color,
    split_report: pd.DataFrame,
    counts_report: np.ndarray,
    full_df: pd.DataFrame,
    threshold_report: pd.DataFrame,
    agg_report: pd.DataFrame,
    test_extra: pd.DataFrame,
    scores_report: pd.DataFrame,
    y_report: np.ndarray,
    boot_report: pd.DataFrame,
    folds_report: pd.DataFrame,
    eff_report: pd.DataFrame,
) -> None:
    """Menghasilkan seluruh grafik utama dan lampiran untuk laporan akhir."""
    main_models = [
        "GNB_S1",
        "QGNB_S1",
        "DT_S1",
        "DT_S2",
        "M8_QGNB_FS",
        "M17_DT_FS",
        "M20",
        "M20_TUNED",
        "XGB_S2",
    ]

    def format_model_label(model_name: str) -> str:
        return {"M20": "M20 (fixed)", "M20_TUNED": "M20 (tuned)"}.get(
            model_name, model_name
        )

    def plot_mean_with_sd(
        setting: str,
        metric: str,
        err_col: str,
        title: str,
        filename: str,
        show_target: bool = False,
        appendix: bool = False,
    ) -> None:
        subset = full_df.loc[
            (full_df["setting"] == setting) & full_df["model"].isin(main_models)
        ].sort_values(metric)

        fig, ax = plt.subplots(figsize=(10, 5.5))
        y_pos = np.arange(len(subset))
        means = subset[metric].to_numpy()
        stds = subset[err_col].to_numpy()

        ax.barh(
            y_pos,
            means,
            xerr=stds,
            capsize=3,
            color=[model_color(k) for k in subset["model"]],
        )
        ax.set_yticks(y_pos, [format_model_label(k) for k in subset["model"]])

        span = max(means + stds)
        ax.set_xlim(0, span * 1.32)
        for i, (mean_val, std_val) in enumerate(zip(means, stds)):
            ax.text(
                mean_val + std_val + span * 0.018,
                i,
                f"{mean_val:.4f} ± {std_val:.4f}",
                va="center",
                fontsize=9,
            )

        if show_target:
            ax.axvline(0.8, ls="--", color=red, label="Target 0,80")
            ax.legend(loc="lower right")

        ax.set(title=title, xlabel="Mean ± 1 SD (5 outer fold)")
        save_fig(fig, filename, appendix=appendix)

    # 1. Perbandingan Mean ± SD Outer CV
    plot_mean_with_sd(
        "cost",
        "ap_mean",
        "ap_std",
        "Average Precision — Outer Cross-Validation",
        "02_ap",
    )
    plot_mean_with_sd(
        "f1",
        "f1_mean",
        "f1_std",
        "F1-score — F1-optimized threshold",
        "03_f1",
        show_target=True,
    )
    plot_mean_with_sd(
        "cost",
        "cost_per_1000_mean",
        "cost_per_1000_std",
        "Cost per 1.000 transaksi — cost-optimized",
        "04_cost",
    )
    plot_mean_with_sd(
        "cost",
        "f1_mean",
        "f1_std",
        "F1-score — cost-optimized threshold",
        "appendix_f1_cost",
        appendix=True,
    )
    plot_mean_with_sd(
        "f1",
        "cost_per_1000_mean",
        "cost_per_1000_std",
        "Cost per 1.000 transaksi — F1-optimized",
        "appendix_cost_f1",
        appendix=True,
    )

    # 2. Perbandingan Objektif Threshold M20
    thr_ordered = threshold_report.set_index("setting").reindex(
        ["cost", "f1", "f2", "precision80", "recall80"]
    )
    fig, ax = plt.subplots(figsize=(9, 4.5))
    thr_ordered[["precision_mean", "recall_mean", "f1_mean"]].plot.bar(
        ax=ax, color=[blue, orange, green]
    )
    ax.set(
        ylim=(0, 1),
        ylabel="Mean outer CV",
        title="M20 — perbandingan objektif threshold",
    )
    ax.tick_params(axis="x", rotation=0)
    save_fig(fig, "05_threshold")

    # 3. Confusion Matrix M20 (Outer CV Agregat & Test Eksploratif)
    for protocol, data_df in [("outer", agg_report), ("test", test_extra)]:
        for setting in ["cost", "f1"]:
            row = data_df.query('model == "M20" and setting == @setting').iloc[0]
            cm = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]], dtype=int)
            norm = cm / cm.sum(axis=1, keepdims=True)

            fig, ax = plt.subplots(figsize=(5, 4))
            ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
            for i in range(2):
                for j in range(2):
                    ax.text(
                        j,
                        i,
                        f"{cm[i, j]:,}\n{norm[i, j]:.2%}",
                        ha="center",
                        va="center",
                        color="white" if norm[i, j] > 0.55 else "black",
                    )
            ax.set(
                xticks=[0, 1],
                yticks=[0, 1],
                xticklabels=["Normal", "Fraud"],
                yticklabels=["Normal", "Fraud"],
                xlabel="Prediksi",
                ylabel="Aktual",
                title=f"M20 — {protocol} ({setting})",
            )
            save_fig(fig, f"06_cm_{protocol}_{setting}", appendix=(protocol == "test"))

    # 4. Kurva Precision-Recall (Test Eksploratif)
    pr_models = ["DT_S1", "GNB_S1", "M8_QGNB_FS", "M17_DT_FS", "M20", "XGB_S2"]
    highlighted_models = {"M20", "DT_S1", "XGB_S2"}

    fig, ax = plt.subplots(figsize=(8, 5))
    for model_name in pr_models:
        prec, rec, _ = precision_recall_curve(y_report, scores_report[model_name])
        ap_val = average_precision_score(y_report, scores_report[model_name])
        ax.step(
            rec,
            prec,
            where="post",
            label=f"{model_name} (AP={ap_val:.3f})",
            color=model_color(model_name) if model_name in highlighted_models else None,
        )
    ax.axhline(y_report.mean(), ls=":", color="black", label="Prevalensi fraud")
    ax.set(
        xlabel="Recall",
        ylabel="Precision",
        title="Precision–Recall — test eksploratif",
        xlim=(0, 1),
        ylim=(0, 1.03),
    )
    ax.legend(fontsize=8, loc="lower left")
    save_fig(fig, "07_pr_curve")

    # 5. Paired Bootstrap Interval Kepercayaan
    for setting in ["cost", "f1"]:
        boot_sub = boot_report.query(
            'setting == @setting and metric == "f1"'
        ).reset_index(drop=True)
        y_idx = np.arange(len(boot_sub))

        fig, ax = plt.subplots(figsize=(8, 4.5))
        ax.hlines(y_idx, boot_sub["ci_low"], boot_sub["ci_high"], color=blue)
        ax.scatter(boot_sub["delta"], y_idx, color=green)
        ax.axvline(0, ls="--", color="black")
        ax.set(
            yticks=y_idx,
            yticklabels=boot_sub["baseline"],
            xlabel="Delta F1 (M20 − baseline), percentile CI 95%",
            title=f"Paired bootstrap — test eksploratif ({setting})",
        )
        save_fig(fig, f"14_bootstrap_{setting}", appendix=(setting == "cost"))

    # 6. F1 Per Fold & Trade-off Performa vs Efisiensi
    m20_folds = folds_report.query('model == "M20" and setting == "f1"').sort_values("fold")
    fig, ax = plt.subplots(figsize=(7, 4))
    bars = ax.bar(m20_folds["fold"], m20_folds["f1"], color=green)
    ax.bar_label(bars, fmt="%.3f")
    ax.axhline(0.8, ls="--", color=red)
    ax.set(
        xticks=m20_folds["fold"],
        ylim=(0, 1),
        xlabel="Outer fold",
        ylabel="F1",
        title="M20 — F1 setiap fold",
    )
    save_fig(fig, "15_fold_f1", appendix=True)

    tradeoff_df = eff_report.merge(
        full_df.query('setting == "f1"')[["model", "f1_mean"]],
        on="model",
    )
    fig, ax = plt.subplots(figsize=(8, 5))
    for row in tradeoff_df.itertuples():
        ax.scatter(
            row.median_batch_s,
            row.f1_mean,
            color=model_color(row.model),
        )
        ax.annotate(
            row.model,
            (row.median_batch_s, row.f1_mean),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=8,
        )
    ax.set(
        xlabel="Median batch inference (s), model holdout",
        ylabel="Mean outer CV F1",
        title="Trade-off performa dan efisiensi (deskriptif)",
    )
    save_fig(fig, "16_tradeoff")
