import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import display


# ==============================================================================
# Report Setup
# ==============================================================================


def setup(source_report_dir: Path, report_dir: Path):
    """Menyiapkan direktori laporan, fungsi helper I/O, palet warna, dan plot distribusi kelas."""
    source_dir = Path(source_report_dir)
    out_dir = Path(report_dir)

    subfolders = ["tables", "statistics", "figures/main_report", "figures/appendix"]
    for folder in subfolders:
        (out_dir / folder).mkdir(parents=True, exist_ok=True)

    def read_report(filename: str) -> pd.DataFrame:
        return pd.read_csv(source_dir / filename, float_precision="round_trip")

    def save_table(frame: pd.DataFrame, filename: str, folder: str = "tables") -> None:
        frame.to_csv(out_dir / folder / filename, index=False)

    def save_fig(fig, filename: str, appendix: bool = False) -> None:
        target_folder = out_dir / "figures" / ("appendix" if appendix else "main_report")
        fig.tight_layout()
        for ext in ["png", "pdf"]:
            fig.savefig(
                target_folder / f"{filename}.{ext}",
                dpi=300,
                bbox_inches="tight",
            )
        plt.close(fig)

    # Muat metadata eksperimen & palet warna
    meta_report = json.loads(
        (source_dir / "final_metadata.json").read_text(encoding="utf-8")
    )
    assert meta_report["selected"] == "M20"

    cost_ratio = meta_report["cost_ratio"]
    outer_folds = meta_report["outer_folds"]

    green = "#238267"
    orange = "#D97706"
    blue = "#3976BD"
    gray = "#8395A7"
    red = "#B94C4C"

    def model_color(model_name: str) -> str:
        if model_name == "M20":
            return green
        if model_name == "XGB_S2":
            return orange
        if model_name.startswith("DT_S"):
            return blue
        return gray

    # Hitung distribusi kelas & simpan gambar pertama laporan
    split_report = read_report("dataset_split.csv")
    counts_report = split_report[["non_fraud", "fraud"]].sum().to_numpy()
    assert tuple(counts_report) == (283253, 473)

    share = counts_report / counts_report.sum()
    eda_report = pd.DataFrame(
        {
            "class": ["Non-fraud", "Fraud"],
            "count": counts_report,
            "percentage": share * 100,
        }
    )
    save_table(eda_report, "class_distribution.csv")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(eda_report["class"], counts_report, color=[blue, red])
    ax.set(
        yscale="log",
        ylabel="Jumlah transaksi (skala log)",
        title="Distribusi kelas setelah deduplikasi",
        ylim=(100, 1e6),
    )
    ax.bar_label(
        bars,
        labels=[f"{v:,}\n({p:.4%})" for v, p in zip(counts_report, share)],
        padding=4,
    )
    imbalance_ratio = counts_report[0] / counts_report[1]
    ax.text(
        0.5,
        -0.18,
        f"Imbalance {imbalance_ratio:.2f}:1 | Majority accuracy {share[0]:.4%}",
        transform=ax.transAxes,
        ha="center",
    )

    save_fig(fig, "01_class_distribution")
    display(eda_report)
    print(f"Sumber: {source_dir} | Output: {out_dir}")

    return (
        out_dir,
        read_report,
        save_table,
        save_fig,
        meta_report,
        cost_ratio,
        outer_folds,
        green,
        orange,
        blue,
        gray,
        red,
        model_color,
        split_report,
        counts_report,
    )


# ==============================================================================
# Report Metrics
# ==============================================================================


def summarize(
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
):
    """Menyusun ringkasan metrik CV, agregat confusion matrix, dan perbandingan protokol M20."""
    summary_report = read_report("nested_summary.csv")
    folds_report = read_report("nested_folds.csv")
    test_report = read_report("test_results.csv")
    val_report = read_report("validation.csv")

    def compute_extra_metrics(df: pd.DataFrame) -> pd.DataFrame:
        out = df.copy()
        total = out[["TP", "FP", "FN", "TN"]].sum(axis=1)
        tp_fp = out["TP"] + out["FP"]

        out["specificity"] = out["TN"] / (out["TN"] + out["FP"])
        out["recall"] = out["TP"] / (out["TP"] + out["FN"])
        out["precision"] = np.divide(
            out["TP"],
            tp_fp,
            out=np.zeros(len(out)),
            where=tp_fp > 0,
        )
        out["f1"] = 2 * out["TP"] / (2 * out["TP"] + out["FP"] + out["FN"])
        out["balanced_accuracy"] = (out["recall"] + out["specificity"]) / 2
        out["accuracy"] = (out["TP"] + out["TN"]) / total
        out["majority_accuracy"] = (out["TN"] + out["FP"]) / total
        out["cost"] = cost_ratio * out["FN"] + out["FP"]
        out["cost_per_1000"] = 1000 * out["cost"] / total
        return out

    # 1. Validasi & perluasan metrik per fold
    folds_extra = compute_extra_metrics(folds_report)
    assert np.allclose(folds_extra["f1"], folds_report["f1"])

    full_df = summary_report.query("folds == @outer_folds").copy()
    assert not folds_report.duplicated(["model", "setting", "fold"]).any()

    # 2. Agregat confusion matrix lintas fold & metrik test set
    grouped_cm = folds_report.groupby(["model", "setting"], as_index=False)[
        ["TP", "FP", "FN", "TN"]
    ].sum()
    agg_report = compute_extra_metrics(
        grouped_cm.merge(full_df[["model", "setting"]], on=["model", "setting"])
    )
    assert (agg_report[["TP", "FP", "FN", "TN"]].sum(axis=1) == counts_report.sum()).all()

    test_extra = compute_extra_metrics(test_report)
    extra_cols = ["specificity", "balanced_accuracy", "accuracy", "majority_accuracy"]
    means_extra = folds_extra.groupby(["model", "setting"], as_index=False)[extra_cols].mean()
    full_df = full_df.merge(means_extra, on=["model", "setting"])

    # 3. Simpan seluruh tabel ringkasan
    for setting in ["cost", "f1"]:
        save_table(
            full_df.query("setting == @setting"),
            f"main_results_{setting}.csv",
        )

    save_table(agg_report, "aggregate_confusion_metrics.csv")
    save_table(test_extra, "test_results_extended.csv")
    save_table(val_report, "validation_original.csv")
    save_table(split_report, "dataset_split.csv")

    # 4. Perbandingan protokol Outer CV vs Exploratory Test untuk model M20
    metric_cols = [
        "ap",
        "precision",
        "recall",
        "f1",
        "cost_per_1000",
        "accuracy",
        "balanced_accuracy",
        "specificity",
        "majority_accuracy",
    ]
    comparison_rows = []
    for setting in ["cost", "f1"]:
        cv_row = full_df.query('model == "M20" and setting == @setting').iloc[0]
        test_row = test_extra.query('model == "M20" and setting == @setting').iloc[0]

        comparison_rows.extend(
            [
                {
                    "protocol": "Outer CV mean",
                    "setting": setting,
                    **{
                        col: cv_row[f"{col}_mean"] if f"{col}_mean" in cv_row.index else cv_row[col]
                        for col in metric_cols
                    },
                },
                {
                    "protocol": "Exploratory test",
                    "setting": setting,
                    **{col: test_row[col] for col in metric_cols},
                },
            ]
        )

    comparison_report = pd.DataFrame(comparison_rows)
    save_table(comparison_report, "m20_protocol_comparison.csv")
    display(comparison_report)

    threshold_report = full_df.query('model == "M20"').copy()
    save_table(threshold_report, "threshold_comparison.csv")
    display(threshold_report)

    return (
        summary_report,
        folds_report,
        test_report,
        full_df,
        agg_report,
        test_extra,
        threshold_report,
    )
