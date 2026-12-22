from pathlib import Path

from src.export import export_report

from . import statistics, summary as summaries, visualization


def run(source: str | Path, destination: str | Path) -> str:
    """Menjalankan alur pelaporan: ringkasan metrik, uji statistik, visualisasi, dan ekspor ZIP."""
    source_dir = Path(source)
    destination_dir = Path(destination)

    # 1. Inisialisasi konteks laporan & ringkasan hasil
    shared = summaries.setup(source_dir, destination_dir)
    _, folds, test, full, agg, extra, thresholds = summaries.summarize(*shared)

    # 2. Analisis statistik & bootstrap interval kepercayaan
    scores, y_true, bootstrap, boot_n = statistics.run(
        *shared, source_dir, folds, test, full
    )

    # 3. Pembuatan grafik efisiensi & visualisasi utama
    efficiency = visualization.details(*shared)
    visualization.run(
        *shared,
        full,
        thresholds,
        agg,
        extra,
        scores,
        y_true,
        bootstrap,
        folds,
        efficiency,
    )

    # 4. Pengemasan laporan akhir ke arsip ZIP
    report_dir, _, _, _, meta_report = shared[:5]
    return export_report(source_dir, report_dir, meta_report, boot_n)
