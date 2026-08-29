"""Second-round post-combo optimization experiment for ten PTS card photos.

Every candidate starts from the same production crop that has already received
OBB perspective correction and illumination correction.  This script only
tests *additional* image processing after that baseline:

1. Conservative Lab-lightness normalization.
2. Training-domain contrast alignment and side-edge suppression.
3. A quality-gated version and a fixed fold-wise test-time ensemble.

The script is deliberately an offline experiment.  It does not change the
production detector/regression pipeline.  Every run writes a UTF-8 text log,
manifest, per-sample predictions, and summary CSV files under D:\\PTS-regression.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
REGRESSION_SCRIPT = (
    PROJECT_ROOT
    / "scripts"
    / "evaluate_real_test_set_5fold_ensemble_uncertainty_20260812.py"
)
DEFAULT_MAPPING = (
    PROJECT_ROOT
    / "experiments"
    / "all10_current_flow"
    / "detector"
    / "predict_20260826_211242_287879"
    / "yolo11n-obb"
    / "roi_results"
    / "qr_pts_mapping.csv"
)
DEFAULT_MODELS_DIR = (
    PROJECT_ROOT
    / "models"
    / "regression"
    / "ri_model"
    / "ConvNeXt-Tiny_5fold_seed37"
)
DEFAULT_TRAINING_REFERENCE = Path(
    r"D:\回归算法\dataset\five_fold\fold_1\train"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "all10_post_combo_optimization"
FOLD_COUNT = 5
IMAGE_SIZE = (200, 600)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Test post-combo preprocessing variants on the ten real images."
    )
    parser.add_argument("--mapping-csv", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument(
        "--training-reference-dir", type=Path, default=DEFAULT_TRAINING_REFERENCE
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_module(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import module: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def set_up_run(output_root: Path) -> tuple[Path, Path]:
    output_root = project_path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"run_{timestamp()}"
    run_dir.mkdir(parents=False)
    log_path = run_dir / "post_combo_optimization_log.txt"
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


def read_image(path: Path) -> np.ndarray:
    """Read paths containing Chinese characters on Windows safely."""
    data = np.fromfile(str(path), dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if image is None or image.size == 0:
        raise IOError(f"Could not read image: {path}")
    return image


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Could not save image: {path}")


def lightness(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB)[:, :, 0].astype(np.float32)


def replace_lightness(image: np.ndarray, l_channel: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lab[:, :, 0] = np.clip(l_channel, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def normalize_median_lightness(
    image: np.ndarray, target_median: float, max_gain: float = 2.2
) -> tuple[np.ndarray, dict]:
    source_l = lightness(image)
    source_median = float(np.median(source_l))
    gain = float(target_median) / max(source_median, 1.0)
    gain = float(np.clip(gain, 0.70, max_gain))
    output = replace_lightness(image, source_l * gain)
    return output, {
        "source_median_l": source_median,
        "target_median_l": float(target_median),
        "applied_gain": gain,
    }


def robust_training_contrast_match(
    image: np.ndarray, target_p10: float, target_p90: float
) -> tuple[np.ndarray, dict]:
    """Map source L10/L90 to training-reference L10/L90 with bounded gain."""
    source_l = lightness(image)
    source_p10 = float(np.percentile(source_l, 10))
    source_p90 = float(np.percentile(source_l, 90))
    source_span = max(source_p90 - source_p10, 8.0)
    raw_gain = (float(target_p90) - float(target_p10)) / source_span
    gain = float(np.clip(raw_gain, 0.70, 2.20))
    offset = float(target_p10) - gain * source_p10
    output = replace_lightness(image, source_l * gain + offset)
    return output, {
        "source_p10_l": source_p10,
        "source_p90_l": source_p90,
        "target_p10_l": float(target_p10),
        "target_p90_l": float(target_p90),
        "raw_gain": raw_gain,
        "applied_gain": gain,
        "offset": offset,
    }


def trim_side_edges(image: np.ndarray, ratio: float = 0.04) -> tuple[np.ndarray, dict]:
    height, width = image.shape[:2]
    margin = max(1, int(round(width * float(ratio))))
    if 2 * margin >= width - 10:
        raise ValueError(f"Requested side trim is too large for image width {width}")
    inner = image[:, margin : width - margin]
    output = cv2.resize(inner, (width, height), interpolation=cv2.INTER_CUBIC)
    return output, {"trim_each_side_px": margin, "trim_ratio": float(ratio)}


def image_files(directory: Path) -> list[Path]:
    allowed = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in allowed)


def training_reference_statistics(reference_dir: Path) -> dict:
    source_files = []
    for subdir in (reference_dir / "positive", reference_dir / "negative"):
        if not subdir.is_dir():
            raise FileNotFoundError(f"Training reference folder is missing: {subdir}")
        source_files.extend(image_files(subdir))
    if not source_files:
        raise ValueError(f"No reference images found under {reference_dir}")

    measurements = []
    for path in source_files:
        image = read_image(path)
        image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_AREA)
        values = lightness(image)
        measurements.append(
            {
                "median_l": float(np.median(values)),
                "p10_l": float(np.percentile(values, 10)),
                "p90_l": float(np.percentile(values, 90)),
            }
        )
    median_values = np.asarray([row["median_l"] for row in measurements], dtype=float)
    p10_values = np.asarray([row["p10_l"] for row in measurements], dtype=float)
    p90_values = np.asarray([row["p90_l"] for row in measurements], dtype=float)
    return {
        "reference_dir": str(reference_dir),
        "image_count": len(measurements),
        "median_l_median": float(np.median(median_values)),
        "median_l_lower_decile": float(np.percentile(median_values, 10)),
        "p10_l_median": float(np.median(p10_values)),
        "p90_l_median": float(np.median(p90_values)),
    }


def read_mapping(mapping_csv: Path) -> list[dict]:
    with mapping_csv.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"image", "pair_id", "qr_text", "pts_file"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Mapping CSV is missing columns: {sorted(missing)}")
        rows = [row for row in reader if str(row.get("pts_file") or "").strip()]
    if len(rows) != 40:
        raise ValueError(f"Expected 40 rows in the current mapping CSV, found {len(rows)}")
    return rows


def output_name(row: dict) -> str:
    return (
        f"{row['image']}_pair{row['pair_id']}_"
        f"SampleNo{sample_number(row['qr_text'])}.jpg"
    )


def make_variants(
    mapping_rows: list[dict],
    mapping_csv: Path,
    crops_dir: Path,
    reference: dict,
) -> tuple[list[dict], list[dict]]:
    """Make candidate inputs where every candidate begins with the combo crop."""
    model_rows = []
    manifest_rows = []
    dark_threshold = float(reference["median_l_lower_decile"])
    target_median = 190.0
    for row in mapping_rows:
        source_path = mapping_csv.parent / str(row["pts_file"])
        source = read_image(source_path)
        source = cv2.resize(source, IMAGE_SIZE, interpolation=cv2.INTER_CUBIC)
        source_median = float(np.median(lightness(source)))
        generated = {
            "baseline_combo": (source_path, {"source_median_l": source_median}),
        }
        m1_170, m1_170_info = normalize_median_lightness(source, 170.0)
        m1_170_path = crops_dir / "m1_median_l_170" / output_name(row)
        save_image(m1_170_path, m1_170)
        generated["m1_median_l_170"] = (m1_170_path, m1_170_info)

        m1_190, m1_190_info = normalize_median_lightness(source, target_median)
        m1_190_path = crops_dir / "m1_median_l_190" / output_name(row)
        save_image(m1_190_path, m1_190)
        generated["m1_median_l_190"] = (m1_190_path, m1_190_info)

        m2_contrast, m2_contrast_info = robust_training_contrast_match(
            source,
            target_p10=float(reference["p10_l_median"]),
            target_p90=float(reference["p90_l_median"]),
        )
        m2_contrast_path = crops_dir / "m2_robust_train_contrast" / output_name(row)
        save_image(m2_contrast_path, m2_contrast)
        generated["m2_robust_train_contrast"] = (m2_contrast_path, m2_contrast_info)

        m2_trim, m2_trim_info = trim_side_edges(source, ratio=0.04)
        m2_trim_path = crops_dir / "m2_trim_side_04" / output_name(row)
        save_image(m2_trim_path, m2_trim)
        generated["m2_trim_side_04"] = (m2_trim_path, m2_trim_info)

        if source_median < dark_threshold:
            generated["m3_quality_gate"] = (
                m1_190_path,
                {
                    **m1_190_info,
                    "quality_gate_threshold_l": dark_threshold,
                    "quality_gate_action": "median_l_190",
                },
            )
        else:
            generated["m3_quality_gate"] = (
                source_path,
                {
                    "source_median_l": source_median,
                    "quality_gate_threshold_l": dark_threshold,
                    "quality_gate_action": "baseline_combo",
                },
            )

        for variant, (path, details) in generated.items():
            common = {
                "image": str(row["image"]),
                "pair_id": str(row["pair_id"]),
                "qr_text": str(row["qr_text"]),
                "sample_no": sample_number(row["qr_text"]),
                "variant": variant,
                "pts_path": str(path),
            }
            model_rows.append(common)
            manifest_rows.append({**common, **details})
    return model_rows, manifest_rows


def build_prediction_rows(model_rows: list[dict], matrix: np.ndarray) -> list[dict]:
    rows = []
    for index, source in enumerate(model_rows):
        values = matrix[:, index]
        rows.append(
            {
                **source,
                **{
                    f"fold_{fold_index}_ri": f"{values[fold_index - 1]:.10g}"
                    for fold_index in range(1, FOLD_COUNT + 1)
                },
                "ri_predicted": f"{np.mean(values):.10g}",
                "ri_model_sd": f"{np.std(values, ddof=1):.10g}",
            }
        )
    return sorted(rows, key=lambda row: (row["variant"], row["image"], row["sample_no"]))


def summarize_variants(rows: list[dict]) -> list[dict]:
    baseline = {
        (row["image"], row["pair_id"]): row
        for row in rows
        if row["variant"] == "baseline_combo"
    }
    summary = []
    for variant in sorted({row["variant"] for row in rows}):
        group = [row for row in rows if row["variant"] == variant]
        sds = np.asarray([float(row["ri_model_sd"]) for row in group], dtype=float)
        ris = np.asarray([float(row["ri_predicted"]) for row in group], dtype=float)
        sd_deltas = np.asarray(
            [
                float(row["ri_model_sd"])
                - float(baseline[(row["image"], row["pair_id"])]["ri_model_sd"])
                for row in group
            ],
            dtype=float,
        )
        ri_deltas = np.asarray(
            [
                float(row["ri_predicted"])
                - float(baseline[(row["image"], row["pair_id"])]["ri_predicted"])
                for row in group
            ],
            dtype=float,
        )
        summary.append(
            {
                "variant": variant,
                "sample_count": len(group),
                "mean_ri_model_sd": f"{np.mean(sds):.10g}",
                "median_ri_model_sd": f"{np.median(sds):.10g}",
                "max_ri_model_sd": f"{np.max(sds):.10g}",
                "mean_ri_predicted": f"{np.mean(ris):.10g}",
                "mean_sd_delta_vs_baseline": f"{np.mean(sd_deltas):.10g}",
                "sd_improved_sample_count": int(np.sum(sd_deltas < 0)),
                "mean_ri_delta_vs_baseline": f"{np.mean(ri_deltas):.10g}",
                "mean_abs_ri_delta_vs_baseline": f"{np.mean(np.abs(ri_deltas)):.10g}",
            }
        )
    return summary


def build_tta_rows(prediction_rows: list[dict]) -> list[dict]:
    """Average fixed candidates within each fold; no per-sample selection occurs."""
    selected = (
        "baseline_combo",
        "m1_median_l_170",
        "m2_robust_train_contrast",
    )
    groups: dict[tuple[str, str, str], dict[str, dict]] = {}
    for row in prediction_rows:
        if row["variant"] not in selected:
            continue
        key = (row["image"], row["pair_id"], row["qr_text"])
        groups.setdefault(key, {})[row["variant"]] = row

    tta_rows = []
    for (image, pair_id, qr_text), group in groups.items():
        if set(group) != set(selected):
            raise ValueError(f"Incomplete TTA candidate group: {image}, pair {pair_id}")
        fold_means = []
        all_predictions = []
        for fold_index in range(1, FOLD_COUNT + 1):
            values = np.asarray(
                [float(group[name][f"fold_{fold_index}_ri"]) for name in selected],
                dtype=float,
            )
            fold_means.append(float(np.mean(values)))
            all_predictions.extend(values.tolist())
        fold_means_array = np.asarray(fold_means, dtype=float)
        variant_means = np.asarray(
            [float(group[name]["ri_predicted"]) for name in selected], dtype=float
        )
        tta_rows.append(
            {
                "image": image,
                "pair_id": pair_id,
                "qr_text": qr_text,
                "sample_no": sample_number(qr_text),
                "variant": "m3_fixed_tta_ensemble",
                "source_variants": "+".join(selected),
                **{
                    f"fold_{fold_index}_ri": f"{fold_means_array[fold_index - 1]:.10g}"
                    for fold_index in range(1, FOLD_COUNT + 1)
                },
                "ri_predicted": f"{np.mean(fold_means_array):.10g}",
                "ri_model_sd": f"{np.std(fold_means_array, ddof=1):.10g}",
                "candidate_mean_ri_sd": f"{np.std(variant_means, ddof=1):.10g}",
                "all_15_predictions_sd": f"{np.std(np.asarray(all_predictions), ddof=1):.10g}",
            }
        )
    return sorted(tta_rows, key=lambda row: (row["image"], row["sample_no"]))


def summarize_tta(tta_rows: list[dict], prediction_rows: list[dict]) -> list[dict]:
    baseline = {
        (row["image"], row["pair_id"]): row
        for row in prediction_rows
        if row["variant"] == "baseline_combo"
    }
    sds = np.asarray([float(row["ri_model_sd"]) for row in tta_rows], dtype=float)
    ris = np.asarray([float(row["ri_predicted"]) for row in tta_rows], dtype=float)
    sd_delta = np.asarray(
        [
            float(row["ri_model_sd"])
            - float(baseline[(row["image"], row["pair_id"])]["ri_model_sd"])
            for row in tta_rows
        ],
        dtype=float,
    )
    ri_delta = np.asarray(
        [
            float(row["ri_predicted"])
            - float(baseline[(row["image"], row["pair_id"])]["ri_predicted"])
            for row in tta_rows
        ],
        dtype=float,
    )
    return [
        {
            "variant": "m3_fixed_tta_ensemble",
            "sample_count": len(tta_rows),
            "mean_ri_model_sd": f"{np.mean(sds):.10g}",
            "median_ri_model_sd": f"{np.median(sds):.10g}",
            "max_ri_model_sd": f"{np.max(sds):.10g}",
            "mean_ri_predicted": f"{np.mean(ris):.10g}",
            "mean_sd_delta_vs_baseline": f"{np.mean(sd_delta):.10g}",
            "sd_improved_sample_count": int(np.sum(sd_delta < 0)),
            "mean_ri_delta_vs_baseline": f"{np.mean(ri_delta):.10g}",
            "mean_abs_ri_delta_vs_baseline": f"{np.mean(np.abs(ri_delta)):.10g}",
        }
    ]


def run_experiment(args: argparse.Namespace) -> Path:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    run_dir, log_path = set_up_run(args.output_root)
    mapping_csv = project_path(args.mapping_csv)
    models_dir = project_path(args.models_dir)
    training_reference_dir = Path(args.training_reference_dir)
    logging.info("Second-round post-combo optimization started")
    logging.info("Mapping CSV: %s", mapping_csv)
    logging.info("Models directory: %s", models_dir)
    logging.info("Training reference directory: %s", training_reference_dir)
    logging.info("Run directory: %s", run_dir)

    reference = training_reference_statistics(training_reference_dir)
    with (run_dir / "training_reference_statistics.json").open("w", encoding="utf-8") as file:
        json.dump(reference, file, ensure_ascii=False, indent=2)
    logging.info("Training reference statistics: %s", json.dumps(reference, ensure_ascii=False))

    mapping_rows = read_mapping(mapping_csv)
    model_rows, manifest_rows = make_variants(
        mapping_rows,
        mapping_csv,
        run_dir / "generated_crops",
        reference,
    )
    write_csv(
        run_dir / "variant_manifest.csv",
        [
            "image",
            "pair_id",
            "qr_text",
            "sample_no",
            "variant",
            "pts_path",
            "source_median_l",
            "target_median_l",
            "applied_gain",
            "source_p10_l",
            "source_p90_l",
            "target_p10_l",
            "target_p90_l",
            "raw_gain",
            "offset",
            "trim_each_side_px",
            "trim_ratio",
            "quality_gate_threshold_l",
            "quality_gate_action",
        ],
        manifest_rows,
    )
    logging.info("Prepared %d inputs across six direct variants", len(model_rows))

    regression = load_module(REGRESSION_SCRIPT, "post_combo_regression_module")
    config = regression.load_config(models_dir / "config_used.yaml")
    checkpoints = regression.discover_checkpoint_paths(models_dir)
    device = regression.select_device(args.device)
    logging.info("Starting five-fold inference on device=%s", device)
    matrix = regression.predict_five_folds(
        checkpoints, model_rows, config, device, args.batch_size
    )
    prediction_rows = build_prediction_rows(model_rows, matrix)
    write_csv(
        run_dir / "variant_predictions.csv",
        [
            "image",
            "pair_id",
            "qr_text",
            "sample_no",
            "variant",
            "pts_path",
            "fold_1_ri",
            "fold_2_ri",
            "fold_3_ri",
            "fold_4_ri",
            "fold_5_ri",
            "ri_predicted",
            "ri_model_sd",
        ],
        prediction_rows,
    )
    variant_summary = summarize_variants(prediction_rows)
    write_csv(
        run_dir / "variant_summary.csv",
        [
            "variant",
            "sample_count",
            "mean_ri_model_sd",
            "median_ri_model_sd",
            "max_ri_model_sd",
            "mean_ri_predicted",
            "mean_sd_delta_vs_baseline",
            "sd_improved_sample_count",
            "mean_ri_delta_vs_baseline",
            "mean_abs_ri_delta_vs_baseline",
        ],
        variant_summary,
    )
    tta_rows = build_tta_rows(prediction_rows)
    write_csv(
        run_dir / "m3_fixed_tta_ensemble.csv",
        [
            "image",
            "pair_id",
            "qr_text",
            "sample_no",
            "variant",
            "source_variants",
            "fold_1_ri",
            "fold_2_ri",
            "fold_3_ri",
            "fold_4_ri",
            "fold_5_ri",
            "ri_predicted",
            "ri_model_sd",
            "candidate_mean_ri_sd",
            "all_15_predictions_sd",
        ],
        tta_rows,
    )
    write_csv(
        run_dir / "m3_fixed_tta_summary.csv",
        [
            "variant",
            "sample_count",
            "mean_ri_model_sd",
            "median_ri_model_sd",
            "max_ri_model_sd",
            "mean_ri_predicted",
            "mean_sd_delta_vs_baseline",
            "sd_improved_sample_count",
            "mean_ri_delta_vs_baseline",
            "mean_abs_ri_delta_vs_baseline",
        ],
        summarize_tta(tta_rows, prediction_rows),
    )
    logging.info("Direct summary written: %s", run_dir / "variant_summary.csv")
    logging.info("TTA summary written: %s", run_dir / "m3_fixed_tta_summary.csv")
    logging.info("Post-combo optimization completed; log: %s", log_path)
    return run_dir


def main() -> None:
    try:
        run_experiment(parse_args())
    except Exception:
        logging.exception("Post-combo optimization failed")
        raise


if __name__ == "__main__":
    main()
