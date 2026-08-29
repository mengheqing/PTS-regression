"""Evaluate center-crop preprocessing after the accepted L=170 pipeline.

The input for this experiment is the previously generated
``m1_median_l_170`` crop, which already contains OBB perspective correction,
illumination correction, and Lab median-lightness normalization.  Each
candidate removes a centered region of the 200x600 PTS image and resizes it
back to 200x600 before five-fold RI inference.

This is an offline experiment.  It does not change the production pipeline.
Every run saves generated images, a manifest, predictions, summaries, and a
UTF-8 text log under D:\\PTS-regression.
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
REGRESSION_SCRIPT = (
    PROJECT_ROOT
    / "scripts"
    / "evaluate_real_test_set_5fold_ensemble_uncertainty_20260812.py"
)
DEFAULT_SOURCE_MANIFEST = (
    PROJECT_ROOT
    / "experiments"
    / "all10_post_combo_optimization"
    / "run_20260827_102428_211727"
    / "variant_manifest.csv"
)
DEFAULT_MODELS_DIR = (
    PROJECT_ROOT
    / "models"
    / "regression"
    / "ri_model"
    / "ConvNeXt-Tiny_5fold_seed37"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "center_crop_optimization"
FOLD_COUNT = 5
IMAGE_SIZE = (200, 600)  # width, height

# Width x height.  The first two isolate the two directions; the last four
# progressively remove more border pixels and include the proposed 160x550.
CENTER_CROP_CANDIDATES = (
    ("center_w180_h600", 180, 600),
    ("center_w200_h580", 200, 580),
    ("center_w180_h580", 180, 580),
    ("center_w170_h565", 170, 565),
    ("center_w160_h550", 160, 550),
    ("center_w150_h540", 150, 540),
)


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate center-crop candidates after the L=170 baseline."
    )
    parser.add_argument(
        "--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST
    )
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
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
    log_path = run_dir / "center_crop_optimization_log.txt"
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


def output_name(row: dict) -> str:
    return (
        f"{row['image']}_pair{row['pair_id']}_"
        f"SampleNo{sample_number(row['qr_text'])}.jpg"
    )


def read_baseline_rows(manifest_path: Path) -> list[dict]:
    manifest_path = project_path(manifest_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Source manifest does not exist: {manifest_path}")
    with manifest_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"image", "pair_id", "qr_text", "variant", "pts_path"}
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Source manifest is missing columns: {sorted(missing)}")
        rows = [
            row
            for row in reader
            if str(row.get("variant") or "") == "m1_median_l_170"
        ]
    if len(rows) != 40:
        raise ValueError(
            "Expected 40 m1_median_l_170 baseline rows, "
            f"found {len(rows)} in {manifest_path}"
        )

    baseline_rows = []
    for row in rows:
        path = Path(str(row["pts_path"]))
        if not path.is_absolute():
            path = manifest_path.parent / path
        if not path.is_file():
            raise FileNotFoundError(f"Baseline crop is missing: {path}")
        baseline_rows.append(
            {
                "image": str(row["image"]),
                "pair_id": str(row["pair_id"]),
                "qr_text": str(row["qr_text"]),
                "sample_no": sample_number(row["qr_text"]),
                "variant": "baseline_m1_median_l_170",
                "pts_path": str(path),
                "source_path": str(path),
                "crop_width": IMAGE_SIZE[0],
                "crop_height": IMAGE_SIZE[1],
                "margin_left_px": 0,
                "margin_right_px": 0,
                "margin_top_px": 0,
                "margin_bottom_px": 0,
            }
        )
    return sorted(baseline_rows, key=lambda row: (row["image"], row["sample_no"]))


def center_crop_resize(
    image: np.ndarray, crop_width: int, crop_height: int
) -> tuple[np.ndarray, dict]:
    height, width = image.shape[:2]
    target_width, target_height = IMAGE_SIZE
    if width != target_width or height != target_height:
        image = cv2.resize(image, IMAGE_SIZE, interpolation=cv2.INTER_CUBIC)
        height, width = image.shape[:2]
    if crop_width > width or crop_height > height:
        raise ValueError(
            f"Center crop {crop_width}x{crop_height} exceeds image size {width}x{height}"
        )
    margin_left = (width - crop_width) // 2
    margin_top = (height - crop_height) // 2
    crop = image[
        margin_top : margin_top + crop_height,
        margin_left : margin_left + crop_width,
    ]
    output = cv2.resize(crop, IMAGE_SIZE, interpolation=cv2.INTER_CUBIC)
    return output, {
        "crop_width": crop_width,
        "crop_height": crop_height,
        "margin_left_px": margin_left,
        "margin_right_px": width - crop_width - margin_left,
        "margin_top_px": margin_top,
        "margin_bottom_px": height - crop_height - margin_top,
    }


def prepare_inputs(
    baseline_rows: list[dict], run_dir: Path
) -> tuple[list[dict], list[dict]]:
    model_rows = []
    manifest_rows = []
    generated_root = run_dir / "generated_crops"

    for baseline in baseline_rows:
        model_rows.append(dict(baseline))
        manifest_rows.append(dict(baseline))
        source = read_image(Path(baseline["source_path"]))
        for variant, crop_width, crop_height in CENTER_CROP_CANDIDATES:
            output, crop_info = center_crop_resize(source, crop_width, crop_height)
            path = generated_root / variant / output_name(baseline)
            save_image(path, output)
            row = {
                **baseline,
                "variant": variant,
                "pts_path": str(path),
                **crop_info,
            }
            model_rows.append(row)
            manifest_rows.append(row)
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
    return rows


def add_baseline_deltas(rows: list[dict]) -> list[dict]:
    baseline = {
        (row["image"], row["pair_id"]): row
        for row in rows
        if row["variant"] == "baseline_m1_median_l_170"
    }
    output = []
    for row in rows:
        base = baseline[(row["image"], row["pair_id"])]
        output.append(
            {
                **row,
                "ri_delta_vs_baseline": (
                    float(row["ri_predicted"]) - float(base["ri_predicted"])
                ),
                "sd_delta_vs_baseline": (
                    float(row["ri_model_sd"]) - float(base["ri_model_sd"])
                ),
            }
        )
    return output


def summarize(rows: list[dict]) -> list[dict]:
    baseline = [
        row for row in rows if row["variant"] == "baseline_m1_median_l_170"
    ]
    baseline_sd = np.asarray([float(row["ri_model_sd"]) for row in baseline])
    baseline_ri = np.asarray([float(row["ri_predicted"]) for row in baseline])
    baseline_stats = {
        "mean_sd": float(np.mean(baseline_sd)),
        "median_sd": float(np.median(baseline_sd)),
        "max_sd": float(np.max(baseline_sd)),
        "mean_ri": float(np.mean(baseline_ri)),
    }

    summary = []
    for variant in sorted({row["variant"] for row in rows}):
        group = [row for row in rows if row["variant"] == variant]
        sds = np.asarray([float(row["ri_model_sd"]) for row in group])
        ris = np.asarray([float(row["ri_predicted"]) for row in group])
        sd_deltas = np.asarray([float(row["sd_delta_vs_baseline"]) for row in group])
        ri_deltas = np.asarray([float(row["ri_delta_vs_baseline"]) for row in group])
        summary.append(
            {
                "variant": variant,
                "sample_count": len(group),
                "crop_width": group[0]["crop_width"],
                "crop_height": group[0]["crop_height"],
                "margin_left_px": group[0]["margin_left_px"],
                "margin_top_px": group[0]["margin_top_px"],
                "mean_ri_model_sd": f"{np.mean(sds):.10g}",
                "median_ri_model_sd": f"{np.median(sds):.10g}",
                "max_ri_model_sd": f"{np.max(sds):.10g}",
                "mean_ri_predicted": f"{np.mean(ris):.10g}",
                "mean_sd_delta_vs_baseline": f"{np.mean(sd_deltas):.10g}",
                "sd_improved_sample_count": int(np.sum(sd_deltas < 0)),
                "mean_ri_delta_vs_baseline": f"{np.mean(ri_deltas):.10g}",
                "mean_abs_ri_delta_vs_baseline": f"{np.mean(np.abs(ri_deltas)):.10g}",
                "baseline_mean_ri_model_sd": f"{baseline_stats['mean_sd']:.10g}",
                "baseline_mean_ri_predicted": f"{baseline_stats['mean_ri']:.10g}",
            }
        )
    return summary


def run_experiment(args: argparse.Namespace) -> Path:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    run_dir, log_path = set_up_run(args.output_root)
    source_manifest = project_path(args.source_manifest)
    models_dir = project_path(args.models_dir)
    logging.info("Center-crop optimization started")
    logging.info("Source manifest: %s", source_manifest)
    logging.info("Models directory: %s", models_dir)
    logging.info("Run directory: %s", run_dir)
    logging.info("Candidates: %s", CENTER_CROP_CANDIDATES)

    baseline_rows = read_baseline_rows(source_manifest)
    model_rows, manifest_rows = prepare_inputs(baseline_rows, run_dir)
    write_csv(
        run_dir / "center_crop_manifest.csv",
        [
            "image",
            "pair_id",
            "qr_text",
            "sample_no",
            "variant",
            "source_path",
            "pts_path",
            "crop_width",
            "crop_height",
            "margin_left_px",
            "margin_right_px",
            "margin_top_px",
            "margin_bottom_px",
        ],
        manifest_rows,
    )
    logging.info(
        "Prepared %d inputs: %d baseline + %d candidates x %d samples",
        len(model_rows),
        len(baseline_rows),
        len(CENTER_CROP_CANDIDATES),
        len(baseline_rows),
    )

    regression = load_module(REGRESSION_SCRIPT, "center_crop_regression_module")
    config = regression.load_config(models_dir / "config_used.yaml")
    checkpoints = regression.discover_checkpoint_paths(models_dir)
    device = regression.select_device(args.device)
    logging.info("Starting five-fold inference on device=%s", device)
    matrix = regression.predict_five_folds(
        checkpoints, model_rows, config, device, args.batch_size
    )
    prediction_rows = add_baseline_deltas(build_prediction_rows(model_rows, matrix))
    prediction_rows = sorted(
        prediction_rows,
        key=lambda row: (row["variant"], row["image"], row["sample_no"]),
    )
    write_csv(
        run_dir / "center_crop_predictions.csv",
        [
            "image",
            "pair_id",
            "qr_text",
            "sample_no",
            "variant",
            "pts_path",
            "crop_width",
            "crop_height",
            "margin_left_px",
            "margin_top_px",
            "fold_1_ri",
            "fold_2_ri",
            "fold_3_ri",
            "fold_4_ri",
            "fold_5_ri",
            "ri_predicted",
            "ri_model_sd",
            "ri_delta_vs_baseline",
            "sd_delta_vs_baseline",
        ],
        prediction_rows,
    )
    summary_rows = summarize(prediction_rows)
    write_csv(
        run_dir / "center_crop_summary.csv",
        [
            "variant",
            "sample_count",
            "crop_width",
            "crop_height",
            "margin_left_px",
            "margin_top_px",
            "mean_ri_model_sd",
            "median_ri_model_sd",
            "max_ri_model_sd",
            "mean_ri_predicted",
            "mean_sd_delta_vs_baseline",
            "sd_improved_sample_count",
            "mean_ri_delta_vs_baseline",
            "mean_abs_ri_delta_vs_baseline",
            "baseline_mean_ri_model_sd",
            "baseline_mean_ri_predicted",
        ],
        summary_rows,
    )
    logging.info("Summary written: %s", run_dir / "center_crop_summary.csv")
    logging.info("Center-crop optimization completed; log: %s", log_path)
    return run_dir


def main() -> None:
    try:
        run_experiment(parse_args())
    except Exception:
        logging.exception("Center-crop optimization failed")
        raise


if __name__ == "__main__":
    main()
