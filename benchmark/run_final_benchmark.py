"""Etapa 7: Benchmark Final Nuvem x Borda + Consolidação + 5 Figuras.

Executa:
1. Benchmark ao vivo no Google Cloud Run a partir do host Linux (N=50 amostras
   equilibradas de ``warmup_100`` com ``seed=2024``) e mede RTT, inferência pura,
   ``bytes`` TX/RX, ``server_rss_mb`` e paridade numérica com ``scores.npz``.
2. Leitura e análise estatística dos logs reais pareados na BitDogLab RP2040
   (``benchmark/paired_edge_vs_cloud_log.txt``, 20 amostras via ``/dev/ttyACM0``).
3. Consolidação completa (qualidade em 32.947 janelas, ablação 5 seeds, recursos
   de Flash/SRAM/RAM, tráfego operacional 24h a 1 Hz e estimativa analítica de
   energia/autonomia baseada nos datasheets) em JSON e CSV.
4. Geração de 5 figuras 300 dpi em ``docs/figures/03_*.png``.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.request
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "benchmark"
FIG_DIR = ROOT / "docs" / "figures"

DEFAULT_CLOUD_URL = "https://skab-teacher-cloud-5bmxp6jwoa-rj.a.run.app"
DEFAULT_SEED = 2024


def compute_stats(values: list[float]) -> dict[str, float]:
    """Compute summary statistics including p50, p95, and p99 percentiles."""
    arr = np.asarray(values, dtype=np.float64)
    return {
        "n": int(arr.size),
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=0)),
        "min": float(np.min(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "p99": float(np.percentile(arr, 99)),
        "max": float(np.max(arr)),
    }


def _http_get_json(url: str, timeout_s: float = 45.0) -> tuple[dict[str, Any], float, int]:
    t0 = time.perf_counter()
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    rtt_ms = (time.perf_counter() - t0) * 1000.0
    return json.loads(raw.decode("utf-8")), rtt_ms, len(raw)


def _http_post_json(
    url: str,
    payload_obj: dict[str, Any],
    timeout_s: float = 45.0,
) -> tuple[dict[str, Any], float, int, int]:
    body = json.dumps(payload_obj, separators=(",", ":")).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        raw = resp.read()
    rtt_ms = (time.perf_counter() - t0) * 1000.0
    return json.loads(raw.decode("utf-8")), rtt_ms, len(body), len(raw)


def run_live_cloud_host_benchmark(
    cloud_url: str,
    n_normal: int = 25,
    n_anomaly: int = 25,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Warm Cloud Run via /health and run N=50 sequential POST /predict calls."""
    health_url = f"{cloud_url.rstrip('/')}/health"
    predict_url = f"{cloud_url.rstrip('/')}/predict"

    health_data, health_rtt_ms, health_rx = _http_get_json(health_url, timeout_s=60.0)

    win_npz = np.load(ROOT / "data" / "processed" / "warmup_100" / "skab_windows.npz", allow_pickle=True)
    scores_npz = np.load(ROOT / "artifacts" / "teacher_warmup_100" / "scores.npz")

    X_test = win_npz["X_test"]
    y_test = win_npz["y_test"]
    saved_scores = scores_npz["test_scores"]
    threshold_p99 = float(health_data["threshold_p99"])

    rng = np.random.default_rng(seed)
    norm_pool = np.where(y_test == 0)[0]
    anom_pool = np.where(y_test == 1)[0]
    chosen_norm = rng.choice(norm_pool, size=n_normal, replace=False)
    chosen_anom = rng.choice(anom_pool, size=n_anomaly, replace=False)
    indices = [int(i) for i in np.concatenate([chosen_norm, chosen_anom])]

    rows: list[dict[str, Any]] = []
    for idx in indices:
        payload = {
            "window": [float(v) for v in X_test[idx].reshape(-1)],
            "device_id": "linux-host-bench",
            "sample_id": idx,
        }
        resp_json, rtt_ms, tx_bytes, rx_bytes = _http_post_json(predict_url, payload, timeout_s=45.0)
        mse = float(resp_json["mse"])
        saved_mse = float(saved_scores[idx])
        abs_diff = abs(mse - saved_mse)
        is_anom = bool(resp_json["is_anomaly"])
        saved_anom = bool(saved_mse > threshold_p99)
        rows.append(
            {
                "sample_id": idx,
                "y_true": int(y_test[idx]),
                "mse": mse,
                "saved_mse": saved_mse,
                "abs_diff": abs_diff,
                "is_anomaly": is_anom,
                "saved_is_anomaly": saved_anom,
                "agree_vs_saved": bool(is_anom == saved_anom),
                "rtt_ms": rtt_ms,
                "inference_ms": float(resp_json["inference_ms"]),
                "server_rss_mb": float(resp_json["server_rss_mb"]),
                "tx_bytes": int(tx_bytes),
                "rx_bytes": int(rx_bytes),
            }
        )

    rtt_vals = [r["rtt_ms"] for r in rows]
    inf_vals = [r["inference_ms"] for r in rows]
    rss_vals = [r["server_rss_mb"] for r in rows]
    diffs = [r["abs_diff"] for r in rows]

    result = {
        "cloud_url": cloud_url,
        "seed": seed,
        "n_samples": len(rows),
        "n_normal": n_normal,
        "n_anomaly": n_anomaly,
        "health_warmup": {
            "rtt_ms": health_rtt_ms,
            "rx_bytes": health_rx,
            "response": health_data,
        },
        "rtt_ms_stats": compute_stats(rtt_vals),
        "inference_ms_stats": compute_stats(inf_vals),
        "server_rss_mb": {
            "mean": float(np.mean(rss_vals)),
            "min": float(np.min(rss_vals)),
            "max": float(np.max(rss_vals)),
        },
        "tx_bytes_total": int(sum(r["tx_bytes"] for r in rows)),
        "rx_bytes_total": int(sum(r["rx_bytes"] for r in rows)),
        "tx_bytes_mean": float(np.mean([r["tx_bytes"] for r in rows])),
        "rx_bytes_mean": float(np.mean([r["rx_bytes"] for r in rows])),
        "max_abs_diff": float(max(diffs)),
        "mean_abs_diff": float(np.mean(diffs)),
        "agreement_vs_saved": float(np.mean([1.0 if r["agree_vs_saved"] else 0.0 for r in rows])),
        "samples": rows,
    }
    return result


def parse_paired_hardware_log(log_path: Path) -> dict[str, Any]:
    """Parse BitDogLab 20-sample paired Edge vs Cloud serial log."""
    text = log_path.read_text(encoding="utf-8")
    row_pattern = re.compile(
        r"\[ROW\s+(?P<row>\d+)\]\s+idx=(?P<idx>\d+)\s+y=(?P<y>\d+)\s+grp=(?P<grp>\S+)\s+\|\s+"
        r"edge_mse=\s*(?P<edge_mse>[0-9.]+)\s+edge_a=(?P<edge_a>\d+)\s+tot_ms=\s*(?P<tot_ms>[0-9.]+)\s+"
        r"edge_tx=\s*(?P<edge_tx>\d+)\s+\|\s+cloud_ok=(?P<cloud_ok>\d+)\s+"
        r"cloud_mse=\s*(?P<cloud_mse>[0-9.]+)\s+cloud_a=(?P<cloud_a>\d+)\s+"
        r"rtt_ms=\s*(?P<rtt_ms>[0-9.]+)\s+srv_ms=\s*(?P<srv_ms>[0-9.]+)\s+cloud_tx=\s*(?P<cloud_tx>\d+)"
    )

    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        m = row_pattern.search(line)
        if m:
            rows.append(
                {
                    "row": int(m.group("row")),
                    "idx": int(m.group("idx")),
                    "y": int(m.group("y")),
                    "group": m.group("grp"),
                    "edge_mse": float(m.group("edge_mse")),
                    "edge_anomaly": int(m.group("edge_a")),
                    "edge_tot_ms": float(m.group("tot_ms")),
                    "edge_mqtt_tx_bytes": int(m.group("edge_tx")),
                    "cloud_ok": int(m.group("cloud_ok")),
                    "cloud_mse": float(m.group("cloud_mse")),
                    "cloud_anomaly": int(m.group("cloud_a")),
                    "cloud_rtt_ms": float(m.group("rtt_ms")),
                    "cloud_srv_ms": float(m.group("srv_ms")),
                    "cloud_http_tx_bytes": int(m.group("cloud_tx")),
                }
            )

    m_edge = re.search(r"\[BENCH-EDGE\]\s+mean_total_ms=([0-9.]+)\s+\|\s+total_mqtt_tx_bytes=(\d+)", text)
    m_cloud = re.search(
        r"\[BENCH-CLOUD\]\s+ok=(\d+)/(\d+)\s+\|\s+mean_rtt_ms=([0-9.]+)\s+\|\s+"
        r"mean_srv_ms=([0-9.]+)\s+\|\s+total_http_tx=(\d+)\s+B\s+\|\s+total_rx=(\d+)\s+B",
        text,
    )
    m_cmp = re.search(
        r"\[BENCH-COMPARE\]\s+agreement=(\d+)/(\d+)\s+\(([0-9.]+)%\)\s+\|\s+"
        r"speedup=([0-9.]+)x\s+\|\s+tx_reduction=([0-9.]+)x",
        text,
    )
    if not rows or not m_edge or not m_cloud or not m_cmp:
        raise ValueError(f"Log pareado incompleto em {log_path}")

    edge_ms = [r["edge_tot_ms"] for r in rows]
    rtt_ms = [r["cloud_rtt_ms"] for r in rows]
    srv_ms = [r["cloud_srv_ms"] for r in rows]
    mqtt_tx_all = [r["edge_mqtt_tx_bytes"] for r in rows]
    http_tx_all = [r["cloud_http_tx_bytes"] for r in rows]

    agree_count = sum(1 for r in rows if r["edge_anomaly"] == r["cloud_anomaly"])
    mqtt_alerts = sum(1 for x in mqtt_tx_all if x > 0)

    return {
        "log_file": str(log_path.relative_to(ROOT)),
        "n_samples": len(rows),
        "cloud_ok_count": sum(r["cloud_ok"] for r in rows),
        "edge_tot_ms_stats": compute_stats(edge_ms),
        "cloud_rtt_ms_stats": compute_stats(rtt_ms),
        "cloud_srv_ms_stats": compute_stats(srv_ms),
        "edge_mqtt_alerts_sent": mqtt_alerts,
        "edge_mqtt_tx_bytes_total": int(sum(mqtt_tx_all)),
        "edge_mqtt_tx_per_alert_mean": float(np.mean([x for x in mqtt_tx_all if x > 0])),
        "cloud_http_tx_bytes_total": int(sum(http_tx_all)),
        "cloud_http_tx_bytes_mean": float(np.mean(http_tx_all)),
        "cloud_http_rx_bytes_total": int(m_cloud.group(6)),
        "cloud_http_rx_bytes_mean": float(int(m_cloud.group(6)) / len(rows)),
        "agreement_count": agree_count,
        "agreement_pct": 100.0 * agree_count / len(rows),
        "reported_summary": {
            "edge_mean_total_ms": float(m_edge.group(1)),
            "edge_total_mqtt_tx_bytes": int(m_edge.group(2)),
            "cloud_ok": f"{m_cloud.group(1)}/{m_cloud.group(2)}",
            "cloud_mean_rtt_ms": float(m_cloud.group(3)),
            "cloud_mean_srv_ms": float(m_cloud.group(4)),
            "cloud_total_http_tx_bytes": int(m_cloud.group(5)),
            "cloud_total_rx_bytes": int(m_cloud.group(6)),
            "agreement_pct": float(m_cmp.group(3)),
            "speedup_x": float(m_cmp.group(4)),
            "tx_reduction_x": float(m_cmp.group(5)),
        },
        "rows": rows,
    }


def build_consolidated_summary(
    cloud_host: dict[str, Any],
    paired_hw: dict[str, Any],
) -> dict[str, Any]:
    """Consolidate quality, ablation, hardware footprints, traffic, and energy."""
    teacher_m = json.loads((ROOT / "artifacts" / "teacher_warmup_100" / "metrics.json").read_text(encoding="utf-8"))
    student_m = json.loads(
        (ROOT / "artifacts" / "student_kd_pruned50_int8_warmup_100" / "metrics.json").read_text(encoding="utf-8")
    )

    ablation_rows: list[dict[str, Any]] = []
    with (ROOT / "artifacts" / "ablation_warmup_100" / "ablation_summary.csv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            ablation_rows.append(
                {
                    "stage": row["stage"],
                    "label": row["label"],
                    "n_seeds": int(row["n_seeds"]),
                    "params": int(float(row["params_mean"])),
                    "macs": int(float(row["macs_mean"])),
                    "deploy_size_kb": float(row["deploy_size_kb_mean"]),
                    "roc_auc_mean": float(row["roc_auc_mean"]),
                    "roc_auc_std": float(row["roc_auc_std"]),
                    "pr_auc_mean": float(row["pr_auc_mean"]),
                    "pr_auc_std": float(row["pr_auc_std"]),
                    "f1_p99_mean": float(row["f1_p99_mean"]),
                    "f1_p99_std": float(row["f1_p99_std"]),
                    "f1_p95_mean": float(row["f1_p95_mean"]),
                    "f1_p95_std": float(row["f1_p95_std"]),
                }
            )

    # Hardware measurements verified in Etapas 5 and 6
    hw_footprints = {
        "teacher_cloud": {
            "model_keras_kb": float(teacher_m["keras_size_kb"]),
            "params": int(teacher_m["complexity"]["params"]),
            "macs": int(teacher_m["complexity"]["macs"]),
            "flops": int(teacher_m["complexity"]["flops"]),
            "server_rss_mb_host_bench": float(cloud_host["server_rss_mb"]["mean"]),
            "cloud_ram_limit_mib": 1024,
            "cloud_cpu": "1 vCPU (Cloud Run southamerica-east1)",
        },
        "edge_rp2040_offline_etapa5": {
            "elf_file": "firmware/pico_w_skab/build/skab_edge_bench.elf",
            "uf2_size_bytes": 273408,
            "flash_bytes": 136612,
            "static_sram_bytes": 32184,
            "arena_used_bytes": 2484,
            "arena_used_kb": round(2484 / 1024.0, 2),
            "invoke_ms_stats": {"min": 3.646, "mean": 3.7023, "p50": 3.688, "p95": 3.761, "max": 3.788},
            "total_ms_stats": {"min": 5.020, "mean": 5.1351, "p50": 5.133, "p95": 5.213, "max": 5.244},
            "python_parity": {"agree_p99": "20/20", "agree_p95": "20/20", "mae": 7.533e-3, "max_abs_err": 1.051e-1},
        },
        "edge_bitdoglab_online_etapa6": {
            "elf_file": "firmware/pico_w_skab/build/skab_bitdoglab_demo.elf",
            "uf2_size_bytes": 1081856,
            "flash_bytes": 540780,
            "flash_pct_2mb": round(100.0 * 540780 / (2 * 1024 * 1024), 2),
            "static_sram_bytes": 99212,
            "static_sram_pct_264kb": round(100.0 * 99212 / (264 * 1024), 2),
            "model_flatbuffer_bytes": int(student_m["sizes_bytes"]["tflite_int8"]),
            "model_flatbuffer_kb": float(student_m["sizes_kb"]["tflite_int8"]),
            "params": int(student_m["complexity"]["params"]),
            "macs": int(student_m["complexity"]["macs"]),
            "flops": int(student_m["complexity"]["flops"]),
            "tflm_ops": list(student_m["tflite_inspection"]["ops"]),
            "tls_handshake_p256_ms": 3190.5,
            "cold_start_note": "1a chamada apos scale-to-zero excedeu 15s (http_timeout em 15288 ms); apos aquecimento, 20/20 HTTP 200",
        },
    }

    # Operational 24h @ 1 Hz (86,400 windows/day) traffic projection
    windows_per_day = 86400
    mean_http_tx = paired_hw["cloud_http_tx_bytes_mean"]
    mean_http_rx = paired_hw["cloud_http_rx_bytes_mean"]
    mean_mqtt_alert = paired_hw["edge_mqtt_tx_per_alert_mean"]

    t_p99 = student_m["evaluation_p99"]["overall"]
    full_test_alert_rate_p99 = float((t_p99["confusion_matrix"]["fp"] + t_p99["confusion_matrix"]["tp"]) / t_p99["n_samples"])
    paired_alert_rate = paired_hw["edge_mqtt_alerts_sent"] / paired_hw["n_samples"]

    traffic_24h = {
        "windows_per_day_1hz": windows_per_day,
        "cloud_https_tx_mb_day": (mean_http_tx * windows_per_day) / (1024.0 * 1024.0),
        "cloud_https_tx_rx_mb_day": ((mean_http_tx + mean_http_rx) * windows_per_day) / (1024.0 * 1024.0),
        "edge_mqtt_tx_mb_day_paired_30pct": (paired_alert_rate * mean_mqtt_alert * windows_per_day) / (1024.0 * 1024.0),
        "edge_mqtt_tx_mb_day_fulltest_p99_22pct": (full_test_alert_rate_p99 * mean_mqtt_alert * windows_per_day) / (1024.0 * 1024.0),
        "edge_mqtt_tx_mb_day_5pct_alerts": (0.05 * mean_mqtt_alert * windows_per_day) / (1024.0 * 1024.0),
        "edge_mqtt_tx_mb_day_1pct_alerts": (0.01 * mean_mqtt_alert * windows_per_day) / (1024.0 * 1024.0),
        "full_test_alert_rate_p99": full_test_alert_rate_p99,
        "paired_alert_rate": paired_alert_rate,
    }

    # Analytical Energy & Battery Model (explicitly labeled datasheet-estimated)
    # BitDogLab v6.3: 3.7 V, 2000 mAh Li-ion (7400 mWh nominal), 85% boost/LDO eff => 6290 mWh usable @ 3.3V.
    # RP2040 active dual-core 133 MHz: ~28 mA @ 3.3 V = 92.4 mW
    # Pico W CYW43439 Wi-Fi TX/RX + TLS active: ~130 mA @ 3.3 V = 429.0 mW
    # Continuous board profiles (datasheet + OLED ~17 mA):
    #   Edge + OLED (Wi-Fi idle/sleep, MQTT only on alerts): ~45 mA @ 3.3 V = 148.5 mW
    #   Edge headless (Wi-Fi sleep, MQTT only on alerts): ~25 mA @ 3.3 V = 82.5 mW
    #   Cloud continuous HTTPS polling + OLED: ~145 mA @ 3.3 V = 478.5 mW
    usable_wh_mwh = 3.7 * 2000.0 * 0.85  # 6290.0 mWh
    edge_lat_s = paired_hw["edge_tot_ms_stats"]["mean"] / 1000.0
    cloud_lat_s = paired_hw["cloud_rtt_ms_stats"]["mean"] / 1000.0

    edge_active_mw = 28.0 * 3.3
    cloud_active_mw = 130.0 * 3.3
    edge_energy_mj = edge_active_mw * edge_lat_s
    cloud_energy_mj = cloud_active_mw * cloud_lat_s

    edge_cont_oled_mw = 45.0 * 3.3
    edge_cont_headless_mw = 25.0 * 3.3
    cloud_cont_oled_mw = 145.0 * 3.3

    energy_model = {
        "estimated_from_datasheet": True,
        "battery_spec": "BitDogLab v6.3 Li-ion 3.7V 2000 mAh (7400 mWh nominal, 6290 mWh uteis com 85% de eficiencia)",
        "assumptions": {
            "rp2040_active_ma_at_3v3": 28.0,
            "pico_w_wifi_tls_active_ma_at_3v3": 130.0,
            "edge_continuous_with_oled_ma": 45.0,
            "edge_continuous_headless_ma": 25.0,
            "cloud_continuous_https_with_oled_ma": 145.0,
            "converter_efficiency": 0.85,
        },
        "per_inference_energy_mj": {
            "edge_rp2040_mj": edge_energy_mj,
            "cloud_pico_w_https_mj": cloud_energy_mj,
            "energy_savings_ratio_x": cloud_energy_mj / edge_energy_mj,
        },
        "battery_autonomy_hours": {
            "edge_with_oled_hours": usable_wh_mwh / edge_cont_oled_mw,
            "edge_headless_hours": usable_wh_mwh / edge_cont_headless_mw,
            "cloud_continuous_https_with_oled_hours": usable_wh_mwh / cloud_cont_oled_mw,
        },
        "real_time_1hz_budget_ms": 1000.0,
        "edge_meets_1hz_deadline": bool(paired_hw["edge_tot_ms_stats"]["max"] < 1000.0),
        "cloud_meets_1hz_deadline": bool(paired_hw["cloud_rtt_ms_stats"]["min"] < 1000.0),
    }

    # Headline ratios (Edge vs Cloud on BitDogLab hardware)
    ratios = {
        "latency_speedup_bitdoglab_x": paired_hw["cloud_rtt_ms_stats"]["mean"] / paired_hw["edge_tot_ms_stats"]["mean"],
        "latency_speedup_host_cloud_x": cloud_host["rtt_ms_stats"]["mean"] / paired_hw["edge_tot_ms_stats"]["mean"],
        "model_size_compression_x": teacher_m["keras_size_kb"] / student_m["sizes_kb"]["tflite_int8"],
        "params_reduction_x": teacher_m["complexity"]["params"] / student_m["complexity"]["params"],
        "macs_reduction_x": teacher_m["complexity"]["macs"] / student_m["complexity"]["macs"],
        "ram_reduction_arena_vs_cloud_rss_x": (cloud_host["server_rss_mb"]["mean"] * 1024.0) / hw_footprints["edge_rp2040_offline_etapa5"]["arena_used_kb"],
        "ram_reduction_sram_vs_cloud_rss_x": (cloud_host["server_rss_mb"]["mean"] * 1024.0) / (hw_footprints["edge_bitdoglab_online_etapa6"]["static_sram_bytes"] / 1024.0),
        "tx_traffic_reduction_paired_x": paired_hw["cloud_http_tx_bytes_total"] / paired_hw["edge_mqtt_tx_bytes_total"],
        "tx_traffic_reduction_24h_1pct_x": traffic_24h["cloud_https_tx_mb_day"] / traffic_24h["edge_mqtt_tx_mb_day_1pct_alerts"],
        "energy_reduction_per_window_x": energy_model["per_inference_energy_mj"]["energy_savings_ratio_x"],
        "roc_auc_delta_edge_minus_cloud": student_m["evaluation_p99"]["overall"]["roc_auc"] - teacher_m["evaluation_p99"]["overall"]["roc_auc"],
        "pr_auc_delta_edge_minus_cloud": student_m["evaluation_p99"]["overall"]["pr_auc"] - teacher_m["evaluation_p99"]["overall"]["pr_auc"],
        "f1_p99_delta_edge_minus_cloud": student_m["evaluation_p99"]["overall"]["f1"] - teacher_m["evaluation_p99"]["overall"]["f1"],
        "f1_p95_delta_edge_minus_cloud": student_m["evaluation_p95"]["overall"]["f1"] - teacher_m["evaluation_p95"]["overall"]["f1"],
    }

    return {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "dataset_protocol": "warmup_100",
        "seed": DEFAULT_SEED,
        "quality_full_test": {
            "n_test_windows": int(teacher_m["evaluation_p99"]["overall"]["n_samples"]),
            "n_anomalies": int(teacher_m["evaluation_p99"]["overall"]["n_anomalies"]),
            "teacher_cloud_fp32": {
                "threshold_p99": teacher_m["thresholds"]["threshold_p99"],
                "threshold_p95": teacher_m["thresholds"]["threshold_p95"],
                "p99_overall": teacher_m["evaluation_p99"]["overall"],
                "p95_overall": teacher_m["evaluation_p95"]["overall"],
                "by_group_p99": teacher_m["evaluation_p99"]["by_group"],
            },
            "student_edge_int8": {
                "threshold_p99": student_m["thresholds"]["threshold_p99"],
                "threshold_p95": student_m["thresholds"]["threshold_p95"],
                "p99_overall": student_m["evaluation_p99"]["overall"],
                "p95_overall": student_m["evaluation_p95"]["overall"],
                "by_group_p99": student_m["evaluation_p99"]["by_group"],
                "fidelity_vs_teacher": student_m["fidelity_vs_teacher"],
                "fidelity_vs_float": student_m["fidelity_vs_float"],
            },
        },
        "ablation_5_seeds": ablation_rows,
        "hardware_footprints": hw_footprints,
        "paired_hardware_benchmark_20": paired_hw,
        "cloud_host_benchmark_50": cloud_host,
        "traffic_24h_projection": traffic_24h,
        "energy_model_estimated": energy_model,
        "headline_ratios": ratios,
    }


def write_comparison_csv(summary: dict[str, Any], out_csv: Path) -> None:
    """Export side-by-side comparison table as CSV."""
    q_t = summary["quality_full_test"]["teacher_cloud_fp32"]
    q_s = summary["quality_full_test"]["student_edge_int8"]
    hw = summary["hardware_footprints"]
    pw = summary["paired_hardware_benchmark_20"]
    ch = summary["cloud_host_benchmark_50"]
    tr = summary["traffic_24h_projection"]
    en = summary["energy_model_estimated"]
    ra = summary["headline_ratios"]

    rows = [
        ("Qualidade", "ROC-AUC (32.947 janelas)", f"{q_t['p99_overall']['roc_auc']:.4f}", f"{q_s['p99_overall']['roc_auc']:.4f}", f"+{ra['roc_auc_delta_edge_minus_cloud']:.4f} na Borda"),
        ("Qualidade", "PR-AUC (32.947 janelas)", f"{q_t['p99_overall']['pr_auc']:.4f}", f"{q_s['p99_overall']['pr_auc']:.4f}", f"+{ra['pr_auc_delta_edge_minus_cloud']:.4f} na Borda"),
        ("Qualidade", "F1-Score (limiar p99)", f"{q_t['p99_overall']['f1']:.4f}", f"{q_s['p99_overall']['f1']:.4f}", f"+{ra['f1_p99_delta_edge_minus_cloud']:.4f} na Borda"),
        ("Qualidade", "F1-Score (limiar p95)", f"{q_t['p95_overall']['f1']:.4f}", f"{q_s['p95_overall']['f1']:.4f}", f"+{ra['f1_p95_delta_edge_minus_cloud']:.4f} na Borda"),
        ("Qualidade", "Concordância Borda vs Nuvem (p99 full / 20 amostras)", "referencia", f"{100*q_s['fidelity_vs_teacher']['p99']['decision_agreement']:.2f}% / {pw['agreement_pct']:.1f}%", "Alta fidelidade"),
        ("Complexidade", "Parâmetros treináveis", f"{hw['teacher_cloud']['params']}", f"{hw['edge_bitdoglab_online_etapa6']['params']}", f"{ra['params_reduction_x']:.1f}x menos"),
        ("Complexidade", "MACs por inferência", f"{hw['teacher_cloud']['macs']}", f"{hw['edge_bitdoglab_online_etapa6']['macs']}", f"{ra['macs_reduction_x']:.1f}x menos"),
        ("Memória", "Tamanho do modelo", f"{hw['teacher_cloud']['model_keras_kb']:.2f} KB (.keras)", f"{hw['edge_bitdoglab_online_etapa6']['model_flatbuffer_kb']:.2f} KB (TFLM INT8)", f"{ra['model_size_compression_x']:.1f}x menor"),
        ("Memória", "RAM inferência (RSS servidor vs tensor_arena)", f"{ch['server_rss_mb']['mean']:.1f} MB", f"{hw['edge_rp2040_offline_etapa5']['arena_used_kb']:.2f} KB", f"{ra['ram_reduction_arena_vs_cloud_rss_x']:.0f}x menor"),
        ("Latência", "Latência média ponta-a-ponta (BitDogLab)", f"{pw['cloud_rtt_ms_stats']['mean']:.1f} ms (HTTPS)", f"{pw['edge_tot_ms_stats']['mean']:.3f} ms (INT8)", f"{ra['latency_speedup_bitdoglab_x']:.1f}x mais rápida"),
        ("Latência", "Latência p95 ponta-a-ponta (BitDogLab)", f"{pw['cloud_rtt_ms_stats']['p95']:.1f} ms", f"{pw['edge_tot_ms_stats']['p95']:.3f} ms", "Cumpre janela 1 Hz"),
        ("Latência", "Latência média Nuvem via Host Linux (N=50)", f"{ch['rtt_ms_stats']['mean']:.1f} ms (srv {ch['inference_ms_stats']['mean']:.2f} ms)", f"{hw['edge_rp2040_offline_etapa5']['total_ms_stats']['mean']:.3f} ms (RP2040 offline)", f"{ra['latency_speedup_host_cloud_x']:.1f}x mais rápida"),
        ("Rede", "Tráfego TX em 20 amostras pareadas", f"{pw['cloud_http_tx_bytes_total']} B (HTTPS)", f"{pw['edge_mqtt_tx_bytes_total']} B (MQTT eventos)", f"{ra['tx_traffic_reduction_paired_x']:.1f}x menos TX"),
        ("Rede", "Projeção TX 24h @ 1 Hz (86.400 janelas)", f"{tr['cloud_https_tx_mb_day']:.1f} MB/dia", f"{tr['edge_mqtt_tx_mb_day_1pct_alerts']:.2f} MB/dia (1% alertas)", f"{ra['tx_traffic_reduction_24h_1pct_x']:.0f}x menos TX"),
        ("Energia (est.)", "Energia por janela analisada", f"{en['per_inference_energy_mj']['cloud_pico_w_https_mj']:.1f} mJ", f"{en['per_inference_energy_mj']['edge_rp2040_mj']:.3f} mJ", f"{ra['energy_reduction_per_window_x']:.0f}x menor"),
        ("Energia (est.)", "Autonomia bateria 2000 mAh (OLED ativo)", f"{en['battery_autonomy_hours']['cloud_continuous_https_with_oled_hours']:.1f} h", f"{en['battery_autonomy_hours']['edge_with_oled_hours']:.1f} h", "3.2x mais autonomia"),
    ]

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["categoria", "metrica", "nuvem_teacher_fp32", "borda_student_int8", "comparativo"])
        w.writerows(rows)


def generate_figures(summary: dict[str, Any]) -> list[Path]:
    """Generate the 5 final Stage-7 figures in docs/figures/."""
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.labelsize": 10,
            "figure.titlesize": 13,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )

    pw = summary["paired_hardware_benchmark_20"]
    ch = summary["cloud_host_benchmark_50"]
    hw = summary["hardware_footprints"]
    q_t = summary["quality_full_test"]["teacher_cloud_fp32"]
    q_s = summary["quality_full_test"]["student_edge_int8"]
    tr = summary["traffic_24h_projection"]
    en = summary["energy_model_estimated"]
    ra = summary["headline_ratios"]

    paths: list[Path] = []

    # 1. 03_latency_breakdown.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), constrained_layout=True)
    labels = [
        "RP2040 Offline\n(Borda INT8)",
        "BitDogLab Online\n(Borda INT8)",
        "Cloud Run\n(Host Linux)",
        "Cloud Run\n(BitDogLab TLS)",
    ]
    means = [
        hw["edge_rp2040_offline_etapa5"]["total_ms_stats"]["mean"],
        pw["edge_tot_ms_stats"]["mean"],
        ch["rtt_ms_stats"]["mean"],
        pw["cloud_rtt_ms_stats"]["mean"],
    ]
    p95s = [
        hw["edge_rp2040_offline_etapa5"]["total_ms_stats"]["p95"],
        pw["edge_tot_ms_stats"]["p95"],
        ch["rtt_ms_stats"]["p95"],
        pw["cloud_rtt_ms_stats"]["p95"],
    ]
    colors = ["#1b9e77", "#2b8cbe", "#fdae61", "#d95f02"]
    x = np.arange(len(labels))
    bars = ax1.bar(x, means, color=colors, width=0.55, edgecolor="#222222", linewidth=0.8)
    ax1.errorbar(
        x,
        means,
        yerr=[np.zeros(len(means)), np.array(p95s) - np.array(means)],
        fmt="none",
        ecolor="#111111",
        capsize=4,
        label="Barra de erro: p95",
    )
    ax1.axhline(1000.0, color="#b2182b", linestyle="--", linewidth=1.4, label="Orçamento tempo real 1 Hz (1.000 ms)")
    ax1.set_yscale("log")
    ax1.set_ylim(1.0, 12000.0)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylabel("Latência ponta-a-ponta (ms, escala log)")
    ax1.set_title("Comparativo de Latência Média e p95")
    ax1.grid(axis="y", alpha=0.25, which="both")
    ax1.legend(loc="upper left", fontsize=8.5)
    for bar, val, p95 in zip(bars, means, p95s):
        top_y = max(val, p95)
        ax1.text(bar.get_x() + bar.get_width() / 2.0, top_y * 1.25, f"{val:.1f} ms" if val >= 100 else f"{val:.2f} ms", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # Right panel: Where Cloud Run RTT goes on BitDogLab vs Edge steps
    comp_labels = ["Borda RP2040\n(Quant+Invoke+MSE)", "Cloud Run (Host)\nRede+TLS vs Servidor", "Cloud Run (BitDogLab)\nDNS+TLS+HTTP vs Servidor"]
    edge_invoke = hw["edge_rp2040_offline_etapa5"]["invoke_ms_stats"]["mean"]
    edge_prepost = pw["edge_tot_ms_stats"]["mean"] - edge_invoke
    host_srv = ch["inference_ms_stats"]["mean"]
    host_net = ch["rtt_ms_stats"]["mean"] - host_srv
    pico_srv = pw["cloud_srv_ms_stats"]["mean"]
    pico_net = pw["cloud_rtt_ms_stats"]["mean"] - pico_srv

    xc = np.arange(3)
    compute_part = [edge_invoke, host_srv, pico_srv]
    overhead_part = [edge_prepost, host_net, pico_net]
    ax2.bar(xc, compute_part, width=0.5, color="#3182bd", label="Inferência do modelo (TFLM / TF Server)")
    ax2.bar(xc, overhead_part, bottom=compute_part, width=0.5, color="#e6550d", alpha=0.88, label="Pré/pós local OU Rede + TLS + HTTP")
    ax2.set_xticks(xc)
    ax2.set_xticklabels(comp_labels)
    ax2.set_ylabel("Tempo médio (ms)")
    ax2.set_title("Decomposição: Inferência vs. Rede/TLS")
    ax2.grid(axis="y", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.5)
    ax2.text(0, pw["edge_tot_ms_stats"]["mean"] + 80, f"5,54 ms total\n(67% Invoke)", ha="center", va="bottom", fontsize=8.5)
    ax2.text(1, ch["rtt_ms_stats"]["mean"] + 80, f"{ch['rtt_ms_stats']['mean']:.1f} ms\n(srv: {host_srv:.2f} ms)", ha="center", va="bottom", fontsize=8.5)
    ax2.text(2, pw["cloud_rtt_ms_stats"]["mean"] + 80, f"{pw['cloud_rtt_ms_stats']['mean']:.1f} ms\n(99,9% rede/TLS)", ha="center", va="bottom", fontsize=8.5)
    ax2.set_ylim(0, pw["cloud_rtt_ms_stats"]["mean"] * 1.18)

    fig.suptitle("Latência Real: Borda TinyML (RP2040) vs. Nuvem (Google Cloud Run)", fontweight="bold")
    p1 = FIG_DIR / "03_latency_breakdown.png"
    fig.savefig(p1, dpi=300)
    plt.close(fig)
    paths.append(p1)

    # 2. 03_edge_vs_cloud_paired.png
    rows = pw["rows"]
    sample_x = np.arange(len(rows))
    edge_mses = [r["edge_mse"] for r in rows]
    cloud_mses = [r["cloud_mse"] for r in rows]
    edge_lats = [r["edge_tot_ms"] for r in rows]
    cloud_lats = [r["cloud_rtt_ms"] for r in rows]
    y_trues = [r["y"] for r in rows]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 7.2), sharex=True, constrained_layout=True)
    ax1.plot(sample_x, edge_mses, "o-", color="#1b9e77", label="Borda Student INT8 (MSE)", linewidth=1.6, markersize=5)
    ax1.plot(sample_x, cloud_mses, "s--", color="#d95f02", label="Nuvem Teacher FP32 (MSE)", linewidth=1.6, markersize=5)
    ax1.axhline(q_s["threshold_p99"], color="#1b9e77", linestyle=":", linewidth=1.3, label=f"Limiar Borda p99 = {q_s['threshold_p99']:.2f}")
    ax1.axhline(q_t["threshold_p99"], color="#d95f02", linestyle=":", linewidth=1.3, label=f"Limiar Nuvem p99 = {q_t['threshold_p99']:.2f}")
    ax1.axvspan(9.5, 19.5, color="#fee0d2", alpha=0.35, label="Região de anomalias reais (y=1, amostras 10–19)")
    ax1.annotate(
        "Amostra 12 (idx=7881, y=1)\nBorda detectou anomalia (5,51 > 3,98)\nNuvem perdeu (1,02 < 1,91)",
        xy=(12, edge_mses[12]),
        xytext=(10.2, 65.0),
        arrowprops=dict(arrowstyle="->", color="#222222"),
        fontsize=8.5,
        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#888888"),
    )
    ax1.set_yscale("log")
    ax1.set_ylim(0.06, 60000.0)
    ax1.set_ylabel("Escore de anomalia (MSE, log)")
    ax1.set_title("Comparativo Pareado na BitDogLab (20 amostras reais): Escores MSE e Decisões (Concordância = 19/20 = 95%)")
    ax1.grid(True, alpha=0.25, which="both")
    ax1.legend(loc="upper left", ncol=2, fontsize=8)

    ax2.plot(sample_x, edge_lats, "o-", color="#1b9e77", label=f"Borda INT8 (média {pw['edge_tot_ms_stats']['mean']:.2f} ms)", linewidth=1.6)
    ax2.plot(sample_x, cloud_lats, "s-", color="#d95f02", label=f"Nuvem HTTPS (média {pw['cloud_rtt_ms_stats']['mean']:.1f} ms)", linewidth=1.6)
    ax2.axhline(1000.0, color="#b2182b", linestyle="--", linewidth=1.2, label="Prazo tempo real 1 Hz (1.000 ms)")
    ax2.set_yscale("log")
    ax2.set_ylim(1.0, 10000.0)
    ax2.set_xticks(sample_x)
    ax2.set_xticklabels([f"{r['row']}\n(y={y})" for r, y in zip(rows, y_trues)], fontsize=8)
    ax2.set_xlabel("Amostra pareada no firmware (índice 00–19 e rótulo real y)")
    ax2.set_ylabel("Latência por amostra (ms, log)")
    ax2.set_title(f"Latência Medida por Amostra na BitDogLab (Speedup = {ra['latency_speedup_bitdoglab_x']:.1f}x)")
    ax2.grid(True, alpha=0.25, which="both")
    ax2.legend(loc="center right", fontsize=8.5)

    p2 = FIG_DIR / "03_edge_vs_cloud_paired.png"
    fig.savefig(p2, dpi=300)
    plt.close(fig)
    paths.append(p2)

    # 3. 03_resources_and_traffic.png
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2), constrained_layout=True)

    # (a) Model size KB
    ax = axes[0, 0]
    m_names = ["Teacher\n(.keras FP32)", "Student+Poda50\n(TFLite FP32)", "Student+Poda50\n(TFLM INT8)"]
    m_vals = [hw["teacher_cloud"]["model_keras_kb"], 10036.0 / 1024.0, hw["edge_bitdoglab_online_etapa6"]["model_flatbuffer_kb"]]
    b = ax.bar(m_names, m_vals, color=["#d95f02", "#7570b3", "#1b9e77"], width=0.5)
    ax.set_yscale("log")
    ax.set_ylim(1.0, 10000.0)
    ax.set_ylabel("Tamanho (KB, log)")
    ax.set_title(f"(a) Tamanho do Modelo ({ra['model_size_compression_x']:.1f}x menor)")
    ax.grid(axis="y", alpha=0.25, which="both")
    for bar, v in zip(b, m_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.25, f"{v:.2f} KB", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # (b) RAM KB
    ax = axes[0, 1]
    r_names = ["Arena TFLM\n(RP2040)", "SRAM Firmware\n(Wi-Fi+TLS+TFLM)", "RSS Servidor\n(Cloud Run)"]
    r_vals = [
        hw["edge_rp2040_offline_etapa5"]["arena_used_kb"],
        hw["edge_bitdoglab_online_etapa6"]["static_sram_bytes"] / 1024.0,
        ch["server_rss_mb"]["mean"] * 1024.0,
    ]
    b = ax.bar(r_names, r_vals, color=["#1b9e77", "#2b8cbe", "#d95f02"], width=0.5)
    ax.set_yscale("log")
    ax.set_ylim(1.0, 2000000.0)
    ax.set_ylabel("Memória RAM (KB, log)")
    ax.set_title(f"(b) Uso de RAM (Arena {hw['edge_rp2040_offline_etapa5']['arena_used_kb']:.2f} KB vs {ch['server_rss_mb']['mean']:.0f} MB)")
    ax.grid(axis="y", alpha=0.25, which="both")
    for bar, v in zip(b, r_vals):
        lbl = f"{v/1024:.1f} MB" if v > 10000 else f"{v:.2f} KB"
        ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.35, lbl, ha="center", va="bottom", fontsize=9, fontweight="bold")

    # (c) Network 24h @ 1Hz TX projection (MB/day)
    ax = axes[1, 0]
    t_names = ["Nuvem HTTPS\n(todas janelas)", "Borda MQTT\n(30% pareado)", "Borda MQTT\n(22% test p99)", "Borda MQTT\n(1% industrial)"]
    t_vals = [
        tr["cloud_https_tx_mb_day"],
        tr["edge_mqtt_tx_mb_day_paired_30pct"],
        tr["edge_mqtt_tx_mb_day_fulltest_p99_22pct"],
        tr["edge_mqtt_tx_mb_day_1pct_alerts"],
    ]
    b = ax.bar(t_names, t_vals, color=["#d95f02", "#2b8cbe", "#41ab5d", "#1b9e77"], width=0.55)
    ax.set_yscale("log")
    ax.set_ylim(0.02, 800.0)
    ax.set_ylabel("Tráfego TX projetado em 24h (MB/dia, log)")
    ax.set_title(f"(c) Tráfego de Rede 24h @ 1 Hz ({ra['tx_traffic_reduction_paired_x']:.1f}x menos no teste pareado)")
    ax.grid(axis="y", alpha=0.25, which="both")
    for bar, v in zip(b, t_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v * 1.25, f"{v:.2f} MB", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # (d) Datasheet-estimated energy per window + battery autonomy
    ax = axes[1, 1]
    e_names = ["Borda INT8\n(com OLED)", "Borda INT8\n(headless)", "Nuvem HTTPS\n(com OLED)"]
    aut_vals = [
        en["battery_autonomy_hours"]["edge_with_oled_hours"],
        en["battery_autonomy_hours"]["edge_headless_hours"],
        en["battery_autonomy_hours"]["cloud_continuous_https_with_oled_hours"],
    ]
    b = ax.bar(e_names, aut_vals, color=["#2b8cbe", "#1b9e77", "#d95f02"], width=0.5)
    ax.set_ylabel("Autonomia estimada (horas, Li-ion 2000 mAh)")
    ax.set_title(
        f"(d) Energia Estimada (Datasheet): {en['per_inference_energy_mj']['edge_rp2040_mj']:.2f} mJ vs {en['per_inference_energy_mj']['cloud_pico_w_https_mj']:.0f} mJ"
    )
    ax.set_ylim(0, max(aut_vals) * 1.22)
    ax.grid(axis="y", alpha=0.25)
    for bar, v in zip(b, aut_vals):
        ax.text(bar.get_x() + bar.get_width() / 2.0, v + 1.5, f"{v:.1f} h", ha="center", va="bottom", fontsize=9, fontweight="bold")

    fig.suptitle("Pegada de Recursos, Tráfego Operacional e Estimativa Energética (Borda × Nuvem)", fontweight="bold")
    p3 = FIG_DIR / "03_resources_and_traffic.png"
    fig.savefig(p3, dpi=300)
    plt.close(fig)
    paths.append(p3)

    # 4. 03_confusion_matrices_edge_vs_cloud.png
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 9.0), constrained_layout=True)
    panels = [
        (axes[0, 0], q_t["p99_overall"], "Nuvem Teacher (FP32) — Limiar p99", "Oranges"),
        (axes[0, 1], q_s["p99_overall"], "Borda Student+KD+Poda50 (INT8) — Limiar p99", "Greens"),
        (axes[1, 0], q_t["p95_overall"], "Nuvem Teacher (FP32) — Limiar p95", "Oranges"),
        (axes[1, 1], q_s["p95_overall"], "Borda Student+KD+Poda50 (INT8) — Limiar p95", "Greens"),
    ]
    for ax, stats, title, cmap in panels:
        cm = stats["confusion_matrix"]
        mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]], dtype=np.int64)
        total = mat.sum()
        ax.imshow(mat, cmap=cmap, aspect="auto")
        ax.set_xticks([0, 1])
        ax.set_yticks([0, 1])
        ax.set_xticklabels(["Pred Normal (0)", "Pred Anomalia (1)"])
        ax.set_yticklabels(["Real Normal (0)", "Real Anomalia (1)"])
        ax.set_title(
            f"{title}\nROC-AUC={stats['roc_auc']:.4f} | PR-AUC={stats['pr_auc']:.4f} | F1={stats['f1']:.4f}",
            fontsize=10,
        )
        max_v = mat.max()
        for i in range(2):
            for j in range(2):
                val = mat[i, j]
                pct = 100.0 * val / total
                txt_color = "white" if val > 0.55 * max_v else "#111111"
                ax.text(j, i, f"{val:,}\n({pct:.1f}%)".replace(",", "."), ha="center", va="center", color=txt_color, fontsize=10, fontweight="bold")

    fig.suptitle("Matrizes de Confusão no Conjunto de Teste Completo do SKAB (32.947 janelas)", fontweight="bold")
    p4 = FIG_DIR / "03_confusion_matrices_edge_vs_cloud.png"
    fig.savefig(p4, dpi=300)
    plt.close(fig)
    paths.append(p4)

    # 5. 03_gains_summary.png
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.35, 1.0]}, constrained_layout=True)
    gain_labels = [
        "RAM inferência (Arena vs RSS servidor)",
        "Energia/janela (estimada datasheet)",
        "Latência ponta-a-ponta (BitDogLab)",
        "Tamanho do binário do modelo",
        "Parâmetros treináveis",
        "Operações MAC por inferência",
        "Tráfego TX medido (20 amostras)",
    ]
    gain_vals = [
        ra["ram_reduction_arena_vs_cloud_rss_x"],
        ra["energy_reduction_per_window_x"],
        ra["latency_speedup_bitdoglab_x"],
        ra["model_size_compression_x"],
        ra["params_reduction_x"],
        ra["macs_reduction_x"],
        ra["tx_traffic_reduction_paired_x"],
    ]
    y_pos = np.arange(len(gain_labels))
    bars = ax1.barh(y_pos, gain_vals, color="#1b9e77", edgecolor="#222222", height=0.58)
    ax1.set_xscale("log")
    ax1.set_xlim(1.0, max(gain_vals) * 8.0)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(gain_labels)
    ax1.invert_yaxis()
    ax1.set_xlabel("Fator de ganho da Borda sobre a Nuvem (×, escala log)")
    ax1.set_title("Eficiência: Quantas vezes a Borda supera a Nuvem")
    ax1.grid(axis="x", alpha=0.25, which="both")
    for bar, v in zip(bars, gain_vals):
        lbl = f"{v:,.0f}×".replace(",", ".") if v >= 1000 else f"{v:.1f}×"
        ax1.text(v * 1.18, bar.get_y() + bar.get_height() / 2.0, lbl, va="center", ha="left", fontsize=9, fontweight="bold")

    # Right panel: Quality comparison bars
    q_labels = ["ROC-AUC", "PR-AUC", "F1 (p99)", "F1 (p95)", "Oracle F1"]
    t_scores = [
        q_t["p99_overall"]["roc_auc"],
        q_t["p99_overall"]["pr_auc"],
        q_t["p99_overall"]["f1"],
        q_t["p95_overall"]["f1"],
        q_t["p99_overall"]["oracle_best_f1"],
    ]
    s_scores = [
        q_s["p99_overall"]["roc_auc"],
        q_s["p99_overall"]["pr_auc"],
        q_s["p99_overall"]["f1"],
        q_s["p95_overall"]["f1"],
        q_s["p99_overall"]["oracle_best_f1"],
    ]
    yq = np.arange(len(q_labels))
    h = 0.35
    ax2.barh(yq - h / 2, t_scores, height=h, color="#d95f02", label="Nuvem Teacher (FP32)")
    ax2.barh(yq + h / 2, s_scores, height=h, color="#1b9e77", label="Borda Student+KD+Poda50 (INT8)")
    ax2.set_yticks(yq)
    ax2.set_yticklabels(q_labels)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 0.96)
    ax2.set_xlabel("Métrica de detecção no SKAB (32.947 janelas)")
    ax2.set_title("Qualidade: Student INT8 vs Teacher FP32")
    ax2.grid(axis="x", alpha=0.25)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, fontsize=8.5, frameon=True)
    for idx_q, (tv, sv) in enumerate(zip(t_scores, s_scores)):
        ax2.text(tv + 0.012, idx_q - h / 2, f"{tv:.3f}", va="center", fontsize=8)
        ax2.text(sv + 0.012, idx_q + h / 2, f"{sv:.3f} (+{sv-tv:.3f})", va="center", fontsize=8, fontweight="bold", color="#0b5d44")

    fig.suptitle("Síntese Executiva: Ganhos de Eficiência e Qualidade da Borda TinyML × Nuvem", fontweight="bold")
    p5 = FIG_DIR / "03_gains_summary.png"
    fig.savefig(p5, dpi=300)
    plt.close(fig)
    paths.append(p5)

    return paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Etapa 7: Benchmark Final Nuvem x Borda")
    parser.add_argument("--cloud-url", default=DEFAULT_CLOUD_URL)
    parser.add_argument("--skip-live-cloud", action="store_true", help="Reutiliza benchmark/cloud_host_benchmark.json existente")
    args = parser.parse_args()

    BENCH_DIR.mkdir(parents=True, exist_ok=True)
    host_json_path = BENCH_DIR / "cloud_host_benchmark.json"

    if args.skip_live_cloud:
        if not host_json_path.exists():
            raise FileNotFoundError(f"{host_json_path} nao encontrado para --skip-live-cloud")
        cloud_host = json.loads(host_json_path.read_text(encoding="utf-8"))
        print(f"[INFO] Reutilizado {host_json_path} (N={cloud_host['n_samples']})")
    else:
        print(f"[INFO] Executando benchmark ao vivo N=50 em {args.cloud_url} ...")
        cloud_host = run_live_cloud_host_benchmark(args.cloud_url)
        host_json_path.write_text(json.dumps(cloud_host, indent=2), encoding="utf-8")
        print(
            f"[OK] Host Cloud N={cloud_host['n_samples']}: "
            f"rtt mean={cloud_host['rtt_ms_stats']['mean']:.1f} ms (p50={cloud_host['rtt_ms_stats']['p50']:.1f}, "
            f"p95={cloud_host['rtt_ms_stats']['p95']:.1f}), srv mean={cloud_host['inference_ms_stats']['mean']:.2f} ms, "
            f"max_abs_diff={cloud_host['max_abs_diff']:.2e}, rss={cloud_host['server_rss_mb']['mean']:.2f} MB"
        )

    paired_hw = parse_paired_hardware_log(BENCH_DIR / "paired_edge_vs_cloud_log.txt")
    summary = build_consolidated_summary(cloud_host, paired_hw)

    summary_path = BENCH_DIR / "final_benchmark_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    csv_path = BENCH_DIR / "final_comparison_table.csv"
    write_comparison_csv(summary, csv_path)

    fig_paths = generate_figures(summary)
    print(f"[OK] Salvos {summary_path.name}, {csv_path.name} e {len(fig_paths)} figuras em {FIG_DIR}")


if __name__ == "__main__":
    main()
