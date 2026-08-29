"""Compare crop/preprocessing variants on the ten real four-panel images.

The experiment is deliberately separate from the production pipeline. It uses
the detector's already verified OBB detections and QR/PTS mapping, then tests:

1. Slightly expanded perspective crops (method 1).
2. Milder illumination correction (method 2).
3. A three-crop ensemble, averaging the current crop and two expanded crops
   before calculating the five-fold model SD (method 3).

Every run writes a UTF-8 text log and CSV result files under D:\\PTS-regression.
The production detector and regression scripts are not changed by this file.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import logging
import re
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DETECTOR_SCRIPT = PROJECT_ROOT / "scripts" / "predict&cut&filter&pair.py"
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
DEFAULT_LABEL_DIR = (
    PROJECT_ROOT
    / "experiments"
    / "all10_current_flow"
    / "detector"
    / "predict_20260826_211242_287879"
    / "yolo11n-obb"
    / "predict"
    / "labels"
)
DEFAULT_SOURCE_DIR = PROJECT_ROOT / "data" / "raw_images"
DEFAULT_MODELS_DIR = (
    PROJECT_ROOT
    / "models"
    / "regression"
    / "ri_model"
    / "ConvNeXt-Tiny_5fold_seed37"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "all10_optimization"
CLASS_PTS = 1
PTS_SIZE = (200, 600)
ILLUMINATION_SIGMA = 35.0
FOLD_COUNT = 5


def load_module(path: Path, module_name: str):
    if not path.is_file():
        raise FileNotFoundError(f"Module file does not exist: {path}")
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module spec: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare crop boundary and illumination variants on ten images."
    )
    parser.add_argument("--mapping-csv", type=Path, default=DEFAULT_MAPPING)
    parser.add_argument("--label-dir", type=Path, default=DEFAULT_LABEL_DIR)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def normalize_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def setup_run_dir(output_root: Path) -> tuple[Path, Path]:
    output_root = normalize_path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"run_{timestamp()}"
    run_dir.mkdir(parents=False, exist_ok=False)
    log_path = run_dir / "optimization_experiment_log.txt"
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


def sample_number(text: str) -> int:
    match = re.search(r"Sample\s*No\.?\s*(\d+)", str(text), flags=re.IGNORECASE)
    return int(match.group(1)) if match else 999


def locate_source_image(source_dir: Path, image_stem: str) -> Path:
    candidates = sorted(
        path
        for path in source_dir.iterdir()
        if path.is_file() and path.stem.casefold() == image_stem.casefold()
    )
    if not candidates:
        raise FileNotFoundError(
            f"Could not find source image for {image_stem} under {source_dir}"
        )
    return candidates[0]


def read_mapping(mapping_csv: Path) -> list[dict]:
    rows = []
    with mapping_csv.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"image", "pair_id", "pts_obb_idx", "qr_text", "pts_file", "pts_raw_file"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Mapping CSV is missing columns: {sorted(missing)}")
        for row in reader:
            if not str(row.get("pts_file") or "").strip():
                continue
            rows.append(row)
    if len(rows) != 40:
        raise ValueError(f"Expected 40 mapped PTS rows, found {len(rows)}")
    return rows


def read_detection_quads(label_path: Path, image_width: int, image_height: int) -> dict[int, np.ndarray]:
    """Read YOLO OBB labels; the line number is the Ultralytics OBB index."""
    result = {}
    with label_path.open("r", encoding="utf-8") as file:
        for index, line in enumerate(file):
            values = line.strip().split()
            if not values:
                continue
            if len(values) < 9:
                raise ValueError(f"Invalid OBB label line in {label_path}: {line!r}")
            class_id = int(float(values[0]))
            if class_id != CLASS_PTS:
                continue
            coordinates = np.asarray([float(value) for value in values[1:9]], dtype=np.float32)
            quad = coordinates.reshape(4, 2)
            quad[:, 0] *= float(image_width)
            quad[:, 1] *= float(image_height)
            result[index] = quad
    return result


def illumination_correct_alpha(image: np.ndarray, alpha: float) -> np.ndarray:
    """Apply the production correction with a controllable strength."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0].astype(np.float32)
    background = cv2.GaussianBlur(
        lightness,
        (0, 0),
        sigmaX=ILLUMINATION_SIGMA,
        sigmaY=ILLUMINATION_SIGMA,
    )
    scale = float(np.median(background))
    corrected = lightness / np.maximum(background, 1.0) * scale
    blended = lightness + float(alpha) * (corrected - lightness)
    lab[:, :, 0] = np.clip(blended, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def save_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if image is None or image.size == 0 or not cv2.imwrite(str(path), image):
        raise IOError(f"Could not save generated crop: {path}")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build_variant_inputs(
    mapping_rows: list[dict],
    mapping_csv: Path,
    label_dir: Path,
    source_dir: Path,
    crops_dir: Path,
) -> tuple[list[dict], list[dict]]:
    """Generate all direct-test crops and return model rows plus a manifest."""
    variants = (
        ("baseline_raw", "raw_crop", None, None),
        ("current_combo", "perspective_plus_illumination", 0.0, 1.0),
        ("m1_margin_02_combo", "margin_0.02_plus_illumination", 0.02, 1.0),
        ("m1_margin_04_combo", "margin_0.04_plus_illumination", 0.04, 1.0),
        ("m2_alpha_050", "perspective_plus_illumination_alpha_0.50", 0.0, 0.50),
        ("m2_alpha_075", "perspective_plus_illumination_alpha_0.75", 0.0, 0.75),
        ("reference_perspective_only", "perspective_only", 0.0, 0.0),
    )
    model_rows = []
    manifest_rows = []
    for source_row in mapping_rows:
        image_stem = str(source_row["image"])
        source_image_path = locate_source_image(source_dir, image_stem)
        image = cv2.imread(str(source_image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise IOError(f"Could not read source image: {source_image_path}")
        height, width = image.shape[:2]
        label_path = label_dir / f"{image_stem}.txt"
        quads = read_detection_quads(label_path, width, height)
        pts_index = int(source_row["pts_obb_idx"])
        if pts_index not in quads:
            raise KeyError(f"PTS OBB index {pts_index} is not available in {label_path}")
        quad = quads[pts_index]
        pair_id = str(source_row["pair_id"])
        qr_text = str(source_row["qr_text"])
        current_path = mapping_csv.parent / str(source_row["pts_file"])
        raw_path = mapping_csv.parent / str(source_row["pts_raw_file"])
        if not current_path.is_file() or not raw_path.is_file():
            raise FileNotFoundError(f"Mapped crop is missing for {image_stem} pair {pair_id}")

        base_info = {
            "image": image_stem,
            "pair_id": pair_id,
            "qr_text": qr_text,
            "sample_no": sample_number(qr_text),
            "source_image": str(source_image_path),
            "pts_obb_idx": pts_index,
        }
        for variant_name, preprocess_name, margin, alpha in variants:
            if variant_name == "baseline_raw":
                crop_path = raw_path
            elif variant_name == "current_combo":
                crop_path = current_path
            else:
                perspective = __import__("detector_experiment_module").perspective_crop(
                    image, quad, PTS_SIZE, margin_ratio=float(margin or 0.0)
                )
                if perspective is None or perspective.size == 0:
                    raise RuntimeError(f"Perspective crop failed: {image_stem} pair {pair_id}")
                if float(alpha or 0.0) > 0:
                    crop = illumination_correct_alpha(perspective, float(alpha))
                else:
                    crop = perspective
                crop_path = crops_dir / variant_name / (
                    f"{image_stem}_pair{pair_id}_SampleNo{base_info['sample_no']}.jpg"
                )
                save_image(crop_path, crop)
            row = {
                **base_info,
                "variant": variant_name,
                "preprocess": preprocess_name,
                "pts_path": str(crop_path),
            }
            model_rows.append(row)
            manifest_rows.append(row)
    return model_rows, manifest_rows


def variant_summary_rows(prediction_rows: list[dict]) -> list[dict]:
    summaries = []
    for variant in sorted({row["variant"] for row in prediction_rows}):
        rows = [row for row in prediction_rows if row["variant"] == variant]
        sds = np.asarray([float(row["ri_model_sd"]) for row in rows], dtype=float)
        means = np.asarray([float(row["ri_predicted"]) for row in rows], dtype=float)
        summaries.append(
            {
                "variant": variant,
                "sample_count": len(rows),
                "mean_ri_model_sd": f"{np.mean(sds):.10g}",
                "median_ri_model_sd": f"{np.median(sds):.10g}",
                "max_ri_model_sd": f"{np.max(sds):.10g}",
                "mean_ri_predicted": f"{np.mean(means):.10g}",
                "median_ri_predicted": f"{np.median(means):.10g}",
            }
        )
    return summaries


def build_three_crop_ensemble(prediction_rows: list[dict]) -> list[dict]:
    selected = ("current_combo", "m1_margin_02_combo", "m1_margin_04_combo")
    grouped = {}
    for row in prediction_rows:
        if row["variant"] in selected:
            key = (row["image"], row["pair_id"], row["qr_text"])
            grouped.setdefault(key, {})[row["variant"]] = row
    output = []
    for (image, pair_id, qr_text), variants in sorted(
        grouped.items(), key=lambda item: (item[0][0], sample_number(item[0][2]))
    ):
        if set(variants) != set(selected):
            raise ValueError(f"Incomplete multi-crop group: {image} pair {pair_id}")
        fold_means = []
        variant_means = []
        all_predictions = []
        for fold_index in range(1, FOLD_COUNT + 1):
            values = np.asarray(
                [float(variants[name][f"fold_{fold_index}_ri"]) for name in selected],
                dtype=float,
            )
            fold_means.append(float(np.mean(values)))
            all_predictions.extend(values.tolist())
        for name in selected:
            variant_means.append(float(variants[name]["ri_predicted"]))
        fold_means_array = np.asarray(fold_means, dtype=float)
        variant_means_array = np.asarray(variant_means, dtype=float)
        output.append(
            {
                "image": image,
                "pair_id": pair_id,
                "qr_text": qr_text,
                "sample_no": sample_number(qr_text),
                "method": "method3_three_crop_ensemble",
                "source_variants": "+".join(selected),
                **{
                    f"fold_{index}_ri": f"{fold_means_array[index - 1]:.10g}"
                    for index in range(1, FOLD_COUNT + 1)
                },
                "ri_predicted": f"{np.mean(fold_means_array):.10g}",
                "ri_model_sd": f"{np.std(fold_means_array, ddof=1):.10g}",
                "crop_variant_sd": f"{np.std(variant_means_array, ddof=1):.10g}",
                "ri_all_15_predictions_sd": f"{np.std(np.asarray(all_predictions), ddof=1):.10g}",
            }
        )
    return output


def run_experiment(args: argparse.Namespace) -> Path:
    run_dir, log_path = setup_run_dir(args.output_root)
    mapping_csv = normalize_path(args.mapping_csv)
    label_dir = normalize_path(args.label_dir)
    source_dir = normalize_path(args.source_dir)
    models_dir = normalize_path(args.models_dir)
    crops_dir = run_dir / "generated_crops"
    logging.info("Optimization experiment started")
    logging.info("Mapping CSV: %s", mapping_csv)
    logging.info("Source directory: %s", source_dir)
    logging.info("Output directory: %s", run_dir)

    detector_module = load_module(DETECTOR_SCRIPT, "detector_experiment_module")
    regression_module = load_module(REGRESSION_SCRIPT, "regression_experiment_module")
    mapping_rows = read_mapping(mapping_csv)
    model_rows, manifest_rows = build_variant_inputs(
        mapping_rows, mapping_csv, label_dir, source_dir, crops_dir
    )
    write_csv(
        run_dir / "variant_manifest.csv",
        [
            "image",
            "pair_id",
            "qr_text",
            "sample_no",
            "source_image",
            "pts_obb_idx",
            "variant",
            "preprocess",
            "pts_path",
        ],
        manifest_rows,
    )
    logging.info("Generated/loaded %d model inputs across %d variants", len(model_rows), 7)

    config_path = models_dir / "config_used.yaml"
    config = regression_module.load_config(config_path)
    checkpoint_paths = regression_module.discover_checkpoint_paths(models_dir)
    device = regression_module.select_device(args.device)
    logging.info("Running five-fold inference on %d inputs with device=%s", len(model_rows), device)
    prediction_matrix = regression_module.predict_five_folds(
        checkpoint_paths, model_rows, config, device, args.batch_size
    )

    prediction_rows = []
    for index, source_row in enumerate(model_rows):
        fold_values = prediction_matrix[:, index]
        prediction_rows.append(
            {
                **{key: source_row[key] for key in ("image", "pair_id", "qr_text", "sample_no", "variant", "preprocess", "pts_path")},
                **{
                    f"fold_{fold_index}_ri": f"{fold_values[fold_index - 1]:.10g}"
                    for fold_index in range(1, FOLD_COUNT + 1)
                },
                "ri_predicted": f"{np.mean(fold_values):.10g}",
                "ri_model_sd": f"{np.std(fold_values, ddof=1):.10g}",
            }
        )
    prediction_rows.sort(key=lambda row: (row["variant"], row["image"], int(row["sample_no"])))
    write_csv(
        run_dir / "variant_predictions.csv",
        [
            "image",
            "pair_id",
            "qr_text",
            "sample_no",
            "variant",
            "preprocess",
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
    write_csv(
        run_dir / "variant_summary.csv",
        [
            "variant",
            "sample_count",
            "mean_ri_model_sd",
            "median_ri_model_sd",
            "max_ri_model_sd",
            "mean_ri_predicted",
            "median_ri_predicted",
        ],
        variant_summary_rows(prediction_rows),
    )
    ensemble_rows = build_three_crop_ensemble(prediction_rows)
    write_csv(
        run_dir / "method3_three_crop_ensemble.csv",
        [
            "image",
            "pair_id",
            "qr_text",
            "sample_no",
            "method",
            "source_variants",
            "fold_1_ri",
            "fold_2_ri",
            "fold_3_ri",
            "fold_4_ri",
            "fold_5_ri",
            "ri_predicted",
            "ri_model_sd",
            "crop_variant_sd",
            "ri_all_15_predictions_sd",
        ],
        ensemble_rows,
    )
    logging.info("Direct variant results: %s", run_dir / "variant_predictions.csv")
    logging.info("Variant summary: %s", run_dir / "variant_summary.csv")
    logging.info("Method 3 results: %s", run_dir / "method3_three_crop_ensemble.csv")
    logging.info("Experiment finished; log: %s", log_path)
    return run_dir


def main() -> None:
    try:
        run_experiment(parse_args())
    except Exception:
        logging.exception("Optimization experiment failed")
        raise


if __name__ == "__main__":
    main()
