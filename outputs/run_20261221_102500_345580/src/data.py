from pathlib import Path

import kagglehub
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from config import SEED
from src.common import display


def run(out_dir: Path, csv_path: str | Path | None = None):
    """Memuat dataset credit card fraud, melakukan feature engineering, EDA, dan split data."""
    out_dir = Path(out_dir)

    # 1. Memuat dataset
    if csv_path:
        data_path = Path(csv_path)
    else:
        dataset_dir = Path(kagglehub.dataset_download("mlg-ulb/creditcardfraud"))
        data_path = dataset_dir / "creditcard.csv"

    assert data_path.is_file(), f"File tidak ditemukan: {data_path}"

    raw_df = pd.read_csv(data_path)
    file_size_mb = round(data_path.stat().st_size / (1024**2), 2)
    print(f"Path: {data_path} | Shape: {raw_df.shape} | Size: {file_size_mb} MB")
    display(raw_df.head())

    missing_count = raw_df.isna().sum().sum()
    duplicate_count = raw_df.duplicated().sum()
    print(f"Data awal: {raw_df.shape} | Missing: {missing_count} | Duplikat: {duplicate_count}")

    # 2. Pembersihan & Feature Engineering
    df = raw_df.drop_duplicates().reset_index(drop=True).copy()
    pca_cols = [f"V{i}" for i in range(1, 29)]

    df["amount_log"] = np.log1p(df["Amount"].clip(lower=0))
    df["hour_of_day"] = (df["Time"] // 3600) % 24
    df["hour_sin"] = np.sin(2 * np.pi * df["hour_of_day"] / 24)
    df["hour_cos"] = np.cos(2 * np.pi * df["hour_of_day"] / 24)
    df["pca_norm"] = np.sqrt((df[pca_cols] ** 2).sum(axis=1))

    num_cols = pca_cols + [
        "Amount",
        "amount_log",
        "hour_of_day",
        "hour_sin",
        "hour_cos",
        "pca_norm",
    ]
    X = df[num_cols]
    y = df["Class"].to_numpy(dtype=int)

    assert (len(df), int(y.sum()), X.shape[1]) == (283726, 473, 34), (
        "Dataset berbeda dari versi historis; periksa sebelum melanjutkan."
    )

    # 3. Ringkasan Distribusi Kelas & Visualisasi EDA
    counts = np.bincount(y)
    fraud_rate = counts[1] / counts.sum()
    imbalance_ratio = counts[0] / counts[1]
    majority_acc = counts[0] / counts.sum()

    print(f"Shape X: {X.shape} | Distribusi kelas: {counts}")
    print(
        f"Fraud rate: {fraud_rate:.6f} | "
        f"Imbalance: {imbalance_ratio:.2f} | "
        f"Majority accuracy: {majority_acc:.6f}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax in axes:
        bars = ax.bar(["Non-fraud", "Fraud"], counts)
        ax.bar_label(bars)

    axes[1].set_yscale("log")
    axes[1].set_title("Skala log")
    fig.tight_layout()
    fig.savefig(out_dir / "eda.png", dpi=180)
    plt.show()

    # 4. Pembagian Data (Train / Validation / Test)
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.15, stratify=y, random_state=SEED
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.1765, stratify=y_temp, random_state=SEED
    )

    X_train, X_val, X_test = [
        part.reset_index(drop=True) for part in (X_train, X_val, X_test)
    ]

    split_summary = pd.DataFrame(
        [
            (name, len(x_part), int(y_part.sum()), int((y_part == 0).sum()))
            for name, x_part, y_part in [
                ("Train", X_train, y_train),
                ("Validation", X_val, y_val),
                ("Test", X_test, y_test),
            ]
        ],
        columns=["split", "samples", "fraud", "non_fraud"],
    )

    assert list(zip(split_summary["samples"], split_summary["fraud"])) == [
        (198601, 331),
        (42566, 71),
        (42559, 71),
    ]

    display(split_summary)
    split_summary.to_csv(out_dir / "dataset_split.csv", index=False)

    return data_path, X, y, num_cols, X_train, X_val, X_test, y_train, y_val, y_test
