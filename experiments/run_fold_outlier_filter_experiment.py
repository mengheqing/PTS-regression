"""Evaluate statistical filtering of five-fold RI predictions.

The five fold predictions are not independent biological replicates, so the
methods in this file are exploratory diagnostics rather than a replacement
for validation with known RI labels.  The script compares the current mean
of all five fold predictions with robust MAD filtering and Grubbs filtering.
Every run saves decisions, filtered predictions, a summary, and a UTF-8 log.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = (
    PROJECT_ROOT
    / "experiments"
    / "side_trim_optimization"
    / "run_20260827_140816_627164"
    / "side_trim_predictions.csv"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "fold_outlier_filter"
FOLD_COUNT = 5
DEFAULT_VARIANT = "side_trim_12px_each"


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test robust filtering of five-fold RI predictions."
    )
    parser.add_argument("--predictions-csv", type=Path, default=DEFAULT_PREDICTIONS)
    parser.add_argument("--variant", default=DEFAULT_VARIANT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def set_up_run(output_root: Path) -> tuple[Path, Path]:
    output_root = project_path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"run_{timestamp()}"
    run_dir.mkdir(parents=False)
    log_path = run_dir / "fold_outlier_filter_log.txt"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
        force=True,
    )
    return run_dir, log_path


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def sample_number(text: str) -> int:
    match = re.search(r"Sample\s*No\.?\s*(\d+)", str(text), flags=re.IGNORECASE)
    return int(match.group(1)) if match else 999


def read_rows(predictions_path: Path, variant: str) -> list[dict]:
    predictions_path = project_path(predictions_path)
    if not predictions_path.is_file():
        raise FileNotFoundError(f"Predictions CSV does not exist: {predictions_path}")
    with predictions_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {
            "image",
            "pair_id",
            "qr_text",
            "variant",
            "pts_path",
            *(f"fold_{index}_ri" for index in range(1, FOLD_COUNT + 1)),
        }
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Predictions CSV is missing columns: {sorted(missing)}")
        rows = [
            row for row in reader if str(row.get("variant") or "") == str(variant)
        ]
    if len(rows) != 40:
        raise ValueError(
            f"Expected 40 rows for variant {variant}, found {len(rows)} in "
            f"{predictions_path}"
        )
    return sorted(rows, key=lambda row: (row["image"], sample_number(row["qr_text"])))


def values_from_row(row: dict) -> np.ndarray:
    return np.asarray(
        [float(row[f"fold_{index}_ri"]) for index in range(1, FOLD_COUNT + 1)],
        dtype=float,
    )


def sd(values: np.ndarray) -> float:
    return float(np.std(values, ddof=1)) if len(values) >= 2 else float("nan")


def mad_filter(values: np.ndarray, threshold: float = 3.5) -> tuple[np.ndarray, dict]:
    """Return a robust MAD decision, retaining at least three folds."""
    median = float(np.median(values))
    mad = float(np.median(np.abs(values - median)))
    if mad <= 1e-12:
        return np.ones(len(values), dtype=bool), {
            "decision": "no_filter_mad_zero",
            "median": median,
            "mad": mad,
            "robust_z_max": 0.0,
        }
    robust_z = 0.67448975 * (values - median) / mad
    keep = np.abs(robust_z) <= float(threshold)
    if int(np.sum(keep)) < 3:
        return np.ones(len(values), dtype=bool), {
            "decision": "no_filter_minimum_three_folds",
            "median": median,
            "mad": mad,
            "robust_z_max": float(np.max(np.abs(robust_z))),
        }
    return keep, {
        "decision": "filtered_by_mad" if not np.all(keep) else "no_outlier_mad",
        "median": median,
        "mad": mad,
        "robust_z_max": float(np.max(np.abs(robust_z))),
    }


def grubbs_filter(
    values: np.ndarray, alpha: float
) -> tuple[np.ndarray, dict]:
    """Apply one two-sided Grubbs test and remove at most one fold."""
    n = len(values)
    if n < 3:
        return np.ones(n, dtype=bool), {"decision": "no_filter_too_few_folds"}
    mean = float(np.mean(values))
    sample_sd = sd(values)
    if not math.isfinite(sample_sd) or sample_sd <= 1e-12:
        return np.ones(n, dtype=bool), {
            "decision": "no_filter_zero_sd",
            "grubbs_g": 0.0,
        }
    outlier_index = int(np.argmax(np.abs(values - mean)))
    grubbs_g = float(abs(values[outlier_index] - mean) / sample_sd)
    t_critical = float(student_t.ppf(1.0 - float(alpha) / (2.0 * n), n - 2))
    critical_g = float(
        (n - 1)
        / math.sqrt(n)
        * math.sqrt(t_critical**2 / (n - 2 + t_critical**2))
    )
    keep = np.ones(n, dtype=bool)
    if grubbs_g > critical_g:
        keep[outlier_index] = False
        decision = "filtered_by_grubbs"
    else:
        decision = "no_outlier_grubbs"
    return keep, {
        "decision": decision,
        "grubbs_g": grubbs_g,
        "grubbs_critical_g": critical_g,
        "candidate_fold": outlier_index + 1,
        "alpha": float(alpha),
    }


def decisions_for_row(row: dict) -> list[dict]:
    values = values_from_row(row)
    methods = {
        "mean_all_folds": (
            np.ones(FOLD_COUNT, dtype=bool),
            {"decision": "all_folds_kept"},
        ),
        "mad_3p5_filter": mad_filter(values, threshold=3.5),
        "grubbs_alpha_0p05_filter": grubbs_filter(values, alpha=0.05),
        "grubbs_alpha_0p10_filter": grubbs_filter(values, alpha=0.10),
    }
    output = []
    full_mean = float(np.mean(values))
    full_sd = sd(values)
    for method, (keep, info) in methods.items():
        kept_values = values[keep]
        output.append(
            {
                "image": row["image"],
                "pair_id": row["pair_id"],
                "qr_text": row["qr_text"],
                "sample_no": sample_number(row["qr_text"]),
                "variant": row["variant"],
                "method": method,
                "fold_1_ri": row["fold_1_ri"],
                "fold_2_ri": row["fold_2_ri"],
                "fold_3_ri": row["fold_3_ri"],
                "fold_4_ri": row["fold_4_ri"],
                "fold_5_ri": row["fold_5_ri"],
                "full_mean_ri": full_mean,
                "full_fold_sd": full_sd,
                "kept_fold_count": int(np.sum(keep)),
                "removed_fold_numbers": ",".join(
                    str(index + 1) for index, kept in enumerate(keep) if not kept
                ),
                "filtered_mean_ri": float(np.mean(kept_values)),
                "filtered_fold_sd": sd(kept_values),
                "ri_delta_vs_full_mean": float(np.mean(kept_values) - full_mean),
                "decision": info.get("decision", ""),
                "mad": info.get("mad", ""),
                "robust_z_max": info.get("robust_z_max", ""),
                "grubbs_g": info.get("grubbs_g", ""),
                "grubbs_critical_g": info.get("grubbs_critical_g", ""),
                "candidate_fold": info.get("candidate_fold", ""),
                "alpha": info.get("alpha", ""),
            }
        )
    return output


def summarize(decision_rows: list[dict]) -> list[dict]:
    summary = []
    for method in sorted({row["method"] for row in decision_rows}):
        group = [row for row in decision_rows if row["method"] == method]
        filtered_sds = np.asarray(
            [float(row["filtered_fold_sd"]) for row in group], dtype=float
        )
        full_sds = np.asarray(
            [float(row["full_fold_sd"]) for row in group], dtype=float
        )
        filtered_ris = np.asarray(
            [float(row["filtered_mean_ri"]) for row in group], dtype=float
        )
        delta_ris = np.asarray(
            [float(row["ri_delta_vs_full_mean"]) for row in group], dtype=float
        )
        removed_counts = np.asarray(
            [FOLD_COUNT - int(row["kept_fold_count"]) for row in group], dtype=int
        )
        summary.append(
            {
                "method": method,
                "sample_count": len(group),
                "samples_with_removed_fold": int(np.sum(removed_counts > 0)),
                "total_removed_folds": int(np.sum(removed_counts)),
                "mean_kept_fold_count": f"{np.mean([int(row['kept_fold_count']) for row in group]):.6g}",
                "mean_full_fold_sd": f"{np.mean(full_sds):.10g}",
                "mean_filtered_fold_sd": f"{np.mean(filtered_sds):.10g}",
                "median_filtered_fold_sd": f"{np.median(filtered_sds):.10g}",
                "max_filtered_fold_sd": f"{np.max(filtered_sds):.10g}",
                "mean_filtered_ri": f"{np.mean(filtered_ris):.10g}",
                "mean_ri_delta_vs_full_mean": f"{np.mean(delta_ris):.10g}",
                "mean_abs_ri_delta_vs_full_mean": f"{np.mean(np.abs(delta_ris)):.10g}",
            }
        )
    return summary


def run_experiment(args: argparse.Namespace) -> Path:
    run_dir, log_path = set_up_run(args.output_root)
    predictions_path = project_path(args.predictions_csv)
    logging.info("Five-fold outlier-filter experiment started")
    logging.info("Predictions CSV: %s", predictions_path)
    logging.info("Variant: %s", args.variant)
    logging.info("Run directory: %s", run_dir)
    rows = read_rows(predictions_path, args.variant)
    decision_rows = [decision for row in rows for decision in decisions_for_row(row)]
    write_csv(
        run_dir / "fold_outlier_filter_predictions.csv",
        [
            "image",
            "pair_id",
            "qr_text",
            "sample_no",
            "variant",
            "method",
            "fold_1_ri",
            "fold_2_ri",
            "fold_3_ri",
            "fold_4_ri",
            "fold_5_ri",
            "full_mean_ri",
            "full_fold_sd",
            "kept_fold_count",
            "removed_fold_numbers",
            "filtered_mean_ri",
            "filtered_fold_sd",
            "ri_delta_vs_full_mean",
            "decision",
            "mad",
            "robust_z_max",
            "grubbs_g",
            "grubbs_critical_g",
            "candidate_fold",
            "alpha",
        ],
        decision_rows,
    )
    write_csv(
        run_dir / "fold_outlier_filter_summary.csv",
        [
            "method",
            "sample_count",
            "samples_with_removed_fold",
            "total_removed_folds",
            "mean_kept_fold_count",
            "mean_full_fold_sd",
            "mean_filtered_fold_sd",
            "median_filtered_fold_sd",
            "max_filtered_fold_sd",
            "mean_filtered_ri",
            "mean_ri_delta_vs_full_mean",
            "mean_abs_ri_delta_vs_full_mean",
        ],
        summarize(decision_rows),
    )
    with (run_dir / "experiment_parameters.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "variant": args.variant,
                "fold_count": FOLD_COUNT,
                "methods": [
                    "mean_all_folds",
                    "mad_3p5_filter",
                    "grubbs_alpha_0p05_filter",
                    "grubbs_alpha_0p10_filter",
                ],
                "note": "Five fold predictions are model outputs, not independent biological replicates.",
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
    logging.info("Summary written: %s", run_dir / "fold_outlier_filter_summary.csv")
    logging.info("Five-fold outlier-filter experiment completed; log: %s", log_path)
    return run_dir


def main() -> None:
    try:
        run_experiment(parse_args())
    except Exception:
        logging.exception("Five-fold outlier-filter experiment failed")
        raise


if __name__ == "__main__":
    main()
