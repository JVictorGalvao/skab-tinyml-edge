"""Offline verification tests for Stage 7 final benchmark artifacts and deliverables."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchmark.run_final_benchmark import parse_paired_hardware_log

BENCH = ROOT / "benchmark"
DOCS = ROOT / "docs"
FIGS = DOCS / "figures"


def test_paired_hardware_log_has_20_successful_samples() -> None:
    parsed = parse_paired_hardware_log(BENCH / "paired_edge_vs_cloud_log.txt")
    assert parsed["n_samples"] == 20
    assert parsed["cloud_ok_count"] == 20
    assert parsed["agreement_count"] == 19
    assert all(r["cloud_ok"] == 1 for r in parsed["rows"])
    assert parsed["edge_tot_ms_stats"]["mean"] < 10.0
    assert parsed["cloud_rtt_ms_stats"]["mean"] > 1000.0


def test_cloud_host_benchmark_has_50_valid_samples() -> None:
    data = json.loads((BENCH / "cloud_host_benchmark.json").read_text(encoding="utf-8"))
    assert data["n_samples"] == 50
    assert data["n_normal"] == 25
    assert data["n_anomaly"] == 25
    assert len(data["samples"]) == 50
    assert data["max_abs_diff"] < 1e-3
    assert data["agreement_vs_saved"] == 1.0
    for s in data["samples"]:
        assert math.isfinite(s["rtt_ms"]) and s["rtt_ms"] > 0.0
        assert math.isfinite(s["inference_ms"]) and s["inference_ms"] > 0.0
        assert math.isfinite(s["mse"])


def test_final_summary_and_csv_consistency() -> None:
    summary = json.loads((BENCH / "final_benchmark_summary.json").read_text(encoding="utf-8"))
    ratios = summary["headline_ratios"]
    assert ratios["latency_speedup_bitdoglab_x"] > 500.0
    assert ratios["tx_traffic_reduction_paired_x"] > 80.0
    assert ratios["model_size_compression_x"] > 380.0
    assert summary["energy_model_estimated"]["estimated_from_datasheet"] is True
    assert summary["energy_model_estimated"]["edge_meets_1hz_deadline"] is True
    assert summary["energy_model_estimated"]["cloud_meets_1hz_deadline"] is False

    csv_path = BENCH / "final_comparison_table.csv"
    assert csv_path.exists()
    with csv_path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) >= 15


def test_final_figures_and_deliverables_exist() -> None:
    expected_figs = [
        "03_latency_breakdown.png",
        "03_edge_vs_cloud_paired.png",
        "03_resources_and_traffic.png",
        "03_confusion_matrices_edge_vs_cloud.png",
        "03_gains_summary.png",
    ]
    for name in expected_figs:
        p = FIGS / name
        assert p.exists(), f"Missing figure {p}"
        assert p.stat().st_size > 20_000
        assert p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    for doc in [
        ROOT / "notebooks" / "03_benchmark_edge_vs_cloud.ipynb",
        ROOT / "README.md",
    ]:
        assert doc.exists(), f"Missing deliverable {doc}"
        assert doc.stat().st_size > 1_000
