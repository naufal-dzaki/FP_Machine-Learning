import argparse
from datetime import datetime
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from config import RUN_STAGED_NESTED


def parse_args() -> argparse.Namespace:
    """Mengurai argumen baris perintah untuk menjalankan pipeline."""
    parser = argparse.ArgumentParser(description="V3 Final DT-FS-QGNB (local)")
    parser.add_argument(
        "--csv",
        help="Path CSV lokal; default mengunduh dari KaggleHub",
    )
    parser.add_argument(
        "--output",
        default="outputs",
        help="Direktori induk penyimpanan hasil run (default: outputs)",
    )
    parser.add_argument(
        "--report-only",
        metavar="DIR",
        help="Folder hasil raw yang sudah lengkap (tanpa training)",
    )
    parser.add_argument(
        "--fixed-only",
        action="store_true",
        help="Lewati tuning bertahap inner CV; bukan eksperimen penuh",
    )
    return parser.parse_args()


def main() -> None:
    """Entrypoint utama untuk training, evaluasi, ekspor hasil, dan pelaporan."""
    args = parse_args()

    from src import reporting as report

    if args.report_only:
        source_dir = Path(args.report_only).resolve()
        report_dir = source_dir.parent / f"{source_dir.name}_report"
        report.run(source_dir, report_dir)
        return

    from src import data, evaluation
    from src.export import export_raw
    from src.modeling import experiment
    from src.modeling.models import numerical_control

    # 1. Inisialisasi direktori output & kontrol numerik
    timestamp = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    out_dir = Path(args.output).resolve() / timestamp
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    cache_dir = str(out_dir / "cache")

    numerical_control()

    # 2. Memuat data & pembagian dataset
    data_path, X, y, num_cols, X_train, X_val, X_test, y_train, y_val, y_test = data.run(
        out_dir, args.csv
    )

    # 3. Training model & nested cross-validation
    run_staged = RUN_STAGED_NESTED and not args.fixed_only
    models, val_scores, thresholds = experiment.train(
        out_dir, X_train, y_train, X_val, y_val
    )
    nested_results, predictions, nested_summary, feature_folds = experiment.nested_cv(
        out_dir, cache_dir, X, y, num_cols, run_staged
    )
    del predictions

    # 4. Evaluasi pada data uji & analisis model
    test_scores, _, _ = evaluation.evaluate_test(
        out_dir, models, X_test, y_test, thresholds, nested_results
    )
    evaluation.analyze(
        out_dir,
        models,
        num_cols,
        feature_folds,
        X_train,
        y_train,
        X_val,
        y_val,
        X_test,
        y_test,
        test_scores,
        val_scores,
    )

    # 5. Ekspor artefak mentah & laporan akhir
    export_raw(
        out_dir,
        cache_dir,
        data_path,
        num_cols,
        models,
        thresholds,
        nested_summary,
        run_staged,
    )
    report_dir = out_dir.parent / f"{out_dir.name}_report"
    report.run(out_dir, report_dir)


if __name__ == "__main__":
    main()
