"""Compare fixed-height side-edge trimming after the accepted L=170 pipeline.

The source images are the previously generated ``m1_median_l_170`` crops.
Only the left and right sides are trimmed; the full 600-pixel height is kept.
Each candidate is resized back to 200x600 and evaluated with the same five
fold RI ensemble.  The experiment is offline and does not change production
code.  Every run writes a UTF-8 text log and auditable CSV/image outputs.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path

from run_center_crop_optimization import (
    DEFAULT_MODELS_DIR,
    DEFAULT_SOURCE_MANIFEST,
    PROJECT_ROOT,
    add_baseline_deltas,
    build_prediction_rows,
    center_crop_resize,
    load_module,
    output_name,
    project_path,
    read_image,
    read_baseline_rows,
    save_image,
    summarize,
)


REGRESSION_SCRIPT = (
    PROJECT_ROOT
    / "scripts"
    / "evaluate_real_test_set_5fold_ensemble_uncertainty_20260812.py"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "side_trim_optimization"
FOLD_COUNT = 5

# Each value means pixels removed from each side. Height remains 600.
# The last three candidates deliberately test more aggressive trimming.
SIDE_TRIM_PIXELS = (5, 8, 10, 12, 15, 20, 25, 30)
IMAGE_SIZE = (200, 600)  # width, height


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare side-edge trim sizes after L=170 preprocessing."
    )
    parser.add_argument(
        "--source-manifest", type=Path, default=DEFAULT_SOURCE_MANIFEST
    )
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def set_up_run(output_root: Path) -> tuple[Path, Path]:
    output_root = project_path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"run_{timestamp()}"
    run_dir.mkdir(parents=False)
    log_path = run_dir / "side_trim_optimization_log.txt"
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
        for trim_pixels in SIDE_TRIM_PIXELS:
            crop_width = IMAGE_SIZE[0] - 2 * trim_pixels
            output, crop_info = center_crop_resize(
                source, crop_width=crop_width, crop_height=IMAGE_SIZE[1]
            )
            variant = f"side_trim_{trim_pixels}px_each"
            path = generated_root / variant / output_name(baseline)
            save_image(path, output)
            row = {
                **baseline,
                "variant": variant,
                "pts_path": str(path),
                **crop_info,
                "trim_each_side_px": trim_pixels,
            }
            model_rows.append(row)
            manifest_rows.append(row)
    return model_rows, manifest_rows


def run_experiment(args: argparse.Namespace) -> Path:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    run_dir, log_path = set_up_run(args.output_root)
    source_manifest = project_path(args.source_manifest)
    models_dir = project_path(args.models_dir)
    logging.info("Fixed-height side-trim optimization started")
    logging.info("Source manifest: %s", source_manifest)
    logging.info("Models directory: %s", models_dir)
    logging.info("Side trims: %s pixels per side", SIDE_TRIM_PIXELS)
    logging.info("Run directory: %s", run_dir)

    baseline_rows = read_baseline_rows(source_manifest)
    model_rows, manifest_rows = prepare_inputs(baseline_rows, run_dir)
    write_csv(
        run_dir / "side_trim_manifest.csv",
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
            "trim_each_side_px",
        ],
        manifest_rows,
    )
    with (run_dir / "experiment_parameters.json").open("w", encoding="utf-8") as file:
        json.dump(
            {
                "baseline": "m1_median_l_170",
                "input_size": {"width": 200, "height": 600},
                "side_trim_pixels_each": list(SIDE_TRIM_PIXELS),
                "source_manifest": str(source_manifest),
            },
            file,
            ensure_ascii=False,
            indent=2,
        )
    logging.info(
        "Prepared %d inputs: %d baseline + %d candidates x %d samples",
        len(model_rows),
        len(baseline_rows),
        len(SIDE_TRIM_PIXELS),
        len(baseline_rows),
    )

    regression = load_module(REGRESSION_SCRIPT, "side_trim_regression_module")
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
        run_dir / "side_trim_predictions.csv",
        [
            "image",
            "pair_id",
            "qr_text",
            "sample_no",
            "variant",
            "pts_path",
            "crop_width",
            "crop_height",
            "trim_each_side_px",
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
    write_csv(
        run_dir / "side_trim_summary.csv",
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
        summarize(prediction_rows),
    )
    shutil.copy2(source_manifest, run_dir / "source_manifest_used.csv")
    logging.info("Summary written: %s", run_dir / "side_trim_summary.csv")
    logging.info("Fixed-height side-trim optimization completed; log: %s", log_path)
    return run_dir


def main() -> None:
    try:
        run_experiment(parse_args())
    except Exception:
        logging.exception("Fixed-height side-trim optimization failed")
        raise


if __name__ == "__main__":
    main()
