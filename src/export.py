import hashlib
import importlib.metadata as im
import json
import os
import platform
import shutil
import sys
import textwrap
from pathlib import Path

import joblib
import sklearn
import xgboost

from config import INNER_FOLDS, OUTER_FOLDS, SEED
from src.common import display
from src.modeling.models import FINAL_PARAMS


# ==============================================================================
# Export Results
# ==============================================================================


def export_raw(
    out_dir: Path,
    cache_dir: Path,
    data_path: Path,
    num_cols: list[str],
    models33: dict,
    thr33: dict,
    nested_summary33,
    run_staged: bool,
) -> str:
    """Mengekspor kode sumber, metadata eksperimen, bundle model terbaik, dan arsip ZIP."""
    out_dir = Path(out_dir)
    cache_dir = Path(cache_dir)
    data_path = Path(data_path)
    project_root = Path(__file__).resolve().parents[1]

    # 1. Salin kode sumber & konfigurasi proyek
    shutil.copytree(
        project_root / "src",
        out_dir / "src",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__"),
    )
    for filename in ["config.py", "requirements.txt"]:
        shutil.copy2(project_root / filename, out_dir / filename)

    # 2. Simpan metadata eksperimen & catatan keterbatasan
    target_packages = [
        "numpy",
        "pandas",
        "scipy",
        "joblib",
        "matplotlib",
        "scikit-learn",
        "xgboost",
    ]
    metadata = {
        "selected": "M20",
        "params": FINAL_PARAMS,
        "feature_columns": num_cols,
        "selected_features": models33["M20"].selected_features_.tolist(),
        "thresholds": thr33["M20"],
        "seed": SEED,
        "sklearn": sklearn.__version__,
        "xgboost": xgboost.__version__,
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "staged_nested": run_staged,
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "test_status": "exploratory reused holdout",
        "cost_ratio": 10,
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "logical_cpus": os.cpu_count(),
            "packages": {pkg: im.version(pkg) for pkg in target_packages},
        },
    }
    (out_dir / "final_metadata.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    limitations_text = (
        "Historical model selection on previously explored ULB data. "
        "Fixed configuration CV uses inner OOF thresholds; staged procedure separately tunes in inner CV. "
        "No independent external validation. FN:FP cost assumption 10:1. "
        "No algorithmic novelty claim. XGB version and fold-specific weights may differ from historical runs."
    )
    (out_dir / "limitations.txt").write_text(limitations_text, encoding="utf-8")

    # 3. Simpan bundle model M20
    models_dir = out_dir / "models"
    models_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": models33["M20"],
        "thresholds": thr33["M20"],
        "feature_columns": num_cols,
    }
    joblib.dump(bundle, models_dir / "M20_bundle.joblib", compress=3)

    # 4. Bersihkan cache dan buat arsip ZIP
    if cache_dir.exists():
        shutil.rmtree(cache_dir)

    archive_path = shutil.make_archive(
        str(out_dir.parent / f"{out_dir.name}_raw"),
        "zip",
        root_dir=out_dir,
    )
    display(nested_summary33.query('model == "M20"'))
    print(archive_path)

    return archive_path


# ==============================================================================
# Report Export
# ==============================================================================


def export_report(
    source_report_dir: Path,
    report_dir: Path,
    meta_report: dict,
    boot_report: int,
) -> str:
    """Mengemas metadata laporan, checksum artefak sumber, README, dan arsip ZIP laporan."""
    source_report_dir = Path(source_report_dir)
    report_dir = Path(report_dir)

    # 1. Salin metadata dan artefak pendukung dari laporan sumber
    shutil.copy2(
        source_report_dir / "final_metadata.json",
        report_dir / "original_training_metadata.json",
    )
    optional_files = ["training_time.csv", "thresholds.json", "limitations.txt"]
    for filename in optional_files:
        src_file = source_report_dir / filename
        if src_file.exists():
            shutil.copy2(src_file, report_dir / filename)

    # 2. Kumpulkan versi library dan hash SHA-256 artefak sumber
    versions = {}
    for pkg in ["numpy", "pandas", "matplotlib", "scikit-learn", "scipy", "joblib"]:
        try:
            versions[pkg] = im.version(pkg)
        except im.PackageNotFoundError:
            pass

    tracked_artifacts = [
        "nested_summary.csv",
        "nested_folds.csv",
        "nested_predictions.csv.gz",
        "test_scores.csv",
        "thresholds.json",
    ]
    source_hashes = {}
    for filename in tracked_artifacts:
        with open(source_report_dir / filename, "rb") as f:
            source_hashes[filename] = hashlib.file_digest(f, "sha256").hexdigest()

    report_metadata = {
        "original_training": meta_report,
        "report_environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": versions,
        },
        "bootstrap_n": boot_report,
        "source_files": source_hashes,
    }
    (report_dir / "report_metadata.json").write_text(
        json.dumps(report_metadata, indent=2),
        encoding="utf-8",
    )

    # 3. Tulis README.md tanpa indentasi berlebih
    readme_content = textwrap.dedent(
        """\
        # Final report refinement
        Tidak ada training ulang atau pemilihan model/threshold baru. Gunakan bersama ZIP asli V3 Final Standalone.
        M20 fixed adalah metode usulan; M20_TUNED adalah prosedur tuning ulang di inner CV. Mean fold berbeda dari metrik agregat. Error bar grafik = SD, bukan CI. Bootstrap stratified memakai prediksi test lama dan threshold tetap; CI tidak mencakup ketidakpastian training dan tidak dikoreksi untuk banyak perbandingan. Dataset telah dieksplorasi sebelumnya; validasi eksternal belum dilakukan. Rasio FN:FP 10:1 adalah asumsi unit biaya. PCA anonim tidak memiliki interpretasi bisnis langsung. Waktu inferensi berasal dari runtime training yang tercatat, bukan latency online. Ukuran model adalah ukuran file terkompresi. Novelty perlu literature review. Metadata perangkat training yang tidak direkam tidak dapat direkonstruksi dari perangkat finalisasi. Model asli tidak diubah; XGB joblib membutuhkan modul src.modeling.models untuk run lokal atau definisi kelas asli untuk run Colab, M20 membutuhkan src.modeling.classifier untuk run lokal. Jangan load joblib tak tepercaya.
        """
    )
    (report_dir / "README.md").write_text(readme_content, encoding="utf-8")

    # 4. Buat arsip ZIP laporan akhir
    archive_report_path = shutil.make_archive(
        str(report_dir.parent / f"{report_dir.name}_refined"),
        "zip",
        root_dir=report_dir,
    )
    print("ZIP laporan:", archive_report_path)

    return archive_report_path
