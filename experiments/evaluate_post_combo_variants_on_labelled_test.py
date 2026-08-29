"""Safety-evaluate post-combo image variants on the labelled clear-strip test set.

This is not a substitute for labelled card-box validation.  It verifies whether
the proposed second-stage processing dramatically damages RI regression on
images whose RI labels are known.  It writes all derived images, predictions,
metrics, and a UTF-8 text log under D:\\PTS-regression.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import logging
import math
import sys
from datetime import datetime
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
POST_COMBO_SCRIPT = PROJECT_ROOT / "experiments" / "run_all10_post_combo_optimization.py"
REGRESSION_SCRIPT = (
    PROJECT_ROOT
    / "scripts"
    / "evaluate_real_test_set_5fold_ensemble_uncertainty_20260812.py"
)
DEFAULT_TEST_DIR = Path(r"D:\回归算法\dataset\five_fold\test")
DEFAULT_TRAIN_REFERENCE = Path(r"D:\回归算法\dataset\five_fold\fold_1\train")
DEFAULT_MODELS_DIR = (
    PROJECT_ROOT
    / "models"
    / "regression"
    / "ri_model"
    / "ConvNeXt-Tiny_5fold_seed37"
)
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "experiments" / "labelled_post_combo_safety"
FOLD_COUNT = 5


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate post-combo variants against labelled RI test images."
    )
    parser.add_argument("--test-dir", type=Path, default=DEFAULT_TEST_DIR)
    parser.add_argument("--training-reference-dir", type=Path, default=DEFAULT_TRAIN_REFERENCE)
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODELS_DIR)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    return parser.parse_args()


def import_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not import: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def set_up_run(output_root: Path) -> tuple[Path, Path]:
    output_root.mkdir(parents=True, exist_ok=True)
    run_dir = output_root / f"run_{timestamp()}"
    run_dir.mkdir(parents=False)
    log_path = run_dir / "labelled_safety_evaluation_log.txt"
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


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def read_test_rows(test_dir: Path) -> list[dict]:
    rows = []
    for class_name in ("positive", "negative"):
        metadata = test_dir / class_name / "metadata.csv"
        if not metadata.is_file():
            raise FileNotFoundError(f"Missing test metadata: {metadata}")
        with metadata.open("r", encoding="utf-8-sig", newline="") as file:
            for source in csv.DictReader(file):
                filename = str(source.get("renamed_image") or "").strip()
                if not filename:
                    continue
                image_path = metadata.parent / filename
                if not image_path.is_file():
                    raise FileNotFoundError(f"Missing labelled image: {image_path}")
                rows.append(
                    {
                        "image_id": str(source.get("image_id") or image_path.stem),
                        "class_name": class_name,
                        "target_ri": float(source["ri"]),
                        "source_path": image_path,
                    }
                )
    if not rows:
        raise ValueError("No labelled test images were loaded")
    return rows


def prepare_variants(
    test_rows: list[dict], post, reference: dict, crops_dir: Path
) -> tuple[list[dict], list[dict]]:
    model_rows = []
    manifest = []
    threshold = float(reference["median_l_lower_decile"])
    for source in test_rows:
        image = post.read_image(source["source_path"])
        image = post.cv2.resize(image, post.IMAGE_SIZE, interpolation=post.cv2.INTER_CUBIC)
        median_l = float(np.median(post.lightness(image)))
        filename = f"{source['class_name']}_{source['image_id']}.jpg"
        variants = {"baseline": (source["source_path"], {"source_median_l": median_l})}

        m170, info170 = post.normalize_median_lightness(image, 170.0)
        p170 = crops_dir / "m1_median_l_170" / filename
        post.save_image(p170, m170)
        variants["m1_median_l_170"] = (p170, info170)

        m190, info190 = post.normalize_median_lightness(image, 190.0)
        p190 = crops_dir / "m1_median_l_190" / filename
        post.save_image(p190, m190)
        variants["m1_median_l_190"] = (p190, info190)

        contrast, contrast_info = post.robust_training_contrast_match(
            image,
            float(reference["p10_l_median"]),
            float(reference["p90_l_median"]),
        )
        pcontrast = crops_dir / "m2_robust_train_contrast" / filename
        post.save_image(pcontrast, contrast)
        variants["m2_robust_train_contrast"] = (pcontrast, contrast_info)

        trim, trim_info = post.trim_side_edges(image, ratio=0.04)
        ptrim = crops_dir / "m2_trim_side_04" / filename
        post.save_image(ptrim, trim)
        variants["m2_trim_side_04"] = (ptrim, trim_info)

        if median_l < threshold:
            variants["m3_quality_gate"] = (
                p190,
                {
                    **info190,
                    "quality_gate_threshold_l": threshold,
                    "quality_gate_action": "median_l_190",
                },
            )
        else:
            variants["m3_quality_gate"] = (
                source["source_path"],
                {
                    "source_median_l": median_l,
                    "quality_gate_threshold_l": threshold,
                    "quality_gate_action": "baseline",
                },
            )

        for variant, (path, details) in variants.items():
            common = {
                **source,
                "variant": variant,
                "pts_path": Path(path),
                "image": source["image_id"],
                "pair_id": "",
                "qr_text": "",
                "pts_file": Path(path).name,
            }
            model_rows.append(common)
            manifest.append(
                {
                    "image_id": source["image_id"],
                    "class_name": source["class_name"],
                    "target_ri": source["target_ri"],
                    "variant": variant,
                    "source_path": str(source["source_path"]),
                    "pts_path": str(path),
                    **details,
                }
            )
    return model_rows, manifest


def prediction_rows(model_rows: list[dict], matrix: np.ndarray) -> list[dict]:
    rows = []
    for index, source in enumerate(model_rows):
        values = matrix[:, index]
        mean = float(np.mean(values))
        target = float(source["target_ri"])
        rows.append(
            {
                "image_id": source["image_id"],
                "class_name": source["class_name"],
                "target_ri": f"{target:.10g}",
                "variant": source["variant"],
                "pts_path": str(source["pts_path"]),
                **{
                    f"fold_{fold_index}_ri": f"{values[fold_index - 1]:.10g}"
                    for fold_index in range(1, FOLD_COUNT + 1)
                },
                "ri_predicted": f"{mean:.10g}",
                "ri_model_sd": f"{np.std(values, ddof=1):.10g}",
                "absolute_error": f"{abs(mean - target):.10g}",
                "signed_error": f"{mean - target:.10g}",
            }
        )
    return sorted(rows, key=lambda row: (row["variant"], row["class_name"], row["image_id"]))


def metrics(rows: list[dict]) -> dict:
    target = np.asarray([float(row["target_ri"]) for row in rows], dtype=float)
    pred = np.asarray([float(row["ri_predicted"]) for row in rows], dtype=float)
    sd = np.asarray([float(row["ri_model_sd"]) for row in rows], dtype=float)
    errors = pred - target
    return {
        "sample_count": len(rows),
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(math.sqrt(np.mean(errors**2))),
        "mean_signed_error": float(np.mean(errors)),
        "pearson_r": float(np.corrcoef(target, pred)[0, 1]),
        "mean_ri_model_sd": float(np.mean(sd)),
        "median_ri_model_sd": float(np.median(sd)),
    }


def summary_rows(rows: list[dict]) -> list[dict]:
    baseline = metrics([row for row in rows if row["variant"] == "baseline"])
    output = []
    for variant in sorted({row["variant"] for row in rows}):
        values = [row for row in rows if row["variant"] == variant]
        stat = metrics(values)
        output.append(
            {
                "variant": variant,
                **{key: f"{value:.10g}" if isinstance(value, float) else value for key, value in stat.items()},
                "mae_delta_vs_baseline": f"{stat['mae'] - baseline['mae']:.10g}",
                "rmse_delta_vs_baseline": f"{stat['rmse'] - baseline['rmse']:.10g}",
                "mean_sd_delta_vs_baseline": f"{stat['mean_ri_model_sd'] - baseline['mean_ri_model_sd']:.10g}",
            }
        )
    return output


def tta_rows(rows: list[dict]) -> list[dict]:
    selected = ("baseline", "m1_median_l_170", "m2_robust_train_contrast")
    grouped: dict[str, dict[str, dict]] = {}
    for row in rows:
        if row["variant"] in selected:
            grouped.setdefault(row["image_id"], {})[row["variant"]] = row
    output = []
    for image_id, group in grouped.items():
        if set(group) != set(selected):
            raise ValueError(f"Incomplete TTA group for {image_id}")
        fold_means = []
        for fold_index in range(1, FOLD_COUNT + 1):
            fold_means.append(
                float(
                    np.mean(
                        [float(group[name][f"fold_{fold_index}_ri"]) for name in selected]
                    )
                )
            )
        fold_values = np.asarray(fold_means, dtype=float)
        target = float(group["baseline"]["target_ri"])
        mean = float(np.mean(fold_values))
        output.append(
            {
                "image_id": image_id,
                "class_name": group["baseline"]["class_name"],
                "target_ri": f"{target:.10g}",
                "variant": "m3_fixed_tta_ensemble",
                "source_variants": "+".join(selected),
                **{
                    f"fold_{fold_index}_ri": f"{fold_values[fold_index - 1]:.10g}"
                    for fold_index in range(1, FOLD_COUNT + 1)
                },
                "ri_predicted": f"{mean:.10g}",
                "ri_model_sd": f"{np.std(fold_values, ddof=1):.10g}",
                "absolute_error": f"{abs(mean - target):.10g}",
                "signed_error": f"{mean - target:.10g}",
            }
        )
    return sorted(output, key=lambda row: (row["class_name"], row["image_id"]))


def run(args: argparse.Namespace) -> Path:
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1")
    run_dir, log_path = set_up_run(args.output_root)
    test_dir = Path(args.test_dir)
    train_ref = Path(args.training_reference_dir)
    models_dir = Path(args.models_dir)
    logging.info("Labelled clear-strip safety evaluation started")
    logging.info("Test directory: %s", test_dir)
    logging.info("Training reference: %s", train_ref)
    logging.info("Output directory: %s", run_dir)

    post = import_module(POST_COMBO_SCRIPT, "post_combo_safety_module")
    regression = import_module(REGRESSION_SCRIPT, "safety_regression_module")
    reference = post.training_reference_statistics(train_ref)
    with (run_dir / "training_reference_statistics.json").open("w", encoding="utf-8") as file:
        json.dump(reference, file, ensure_ascii=False, indent=2)
    test_rows = read_test_rows(test_dir)
    model_rows, manifest = prepare_variants(test_rows, post, reference, run_dir / "generated_crops")
    write_csv(
        run_dir / "variant_manifest.csv",
        [
            "image_id", "class_name", "target_ri", "variant", "source_path", "pts_path",
            "source_median_l", "target_median_l", "applied_gain", "source_p10_l",
            "source_p90_l", "target_p10_l", "target_p90_l", "raw_gain", "offset",
            "trim_each_side_px", "trim_ratio", "quality_gate_threshold_l", "quality_gate_action",
        ],
        manifest,
    )
    logging.info("Prepared %d inputs from %d labelled test images", len(model_rows), len(test_rows))
    config = regression.load_config(models_dir / "config_used.yaml")
    checkpoints = regression.discover_checkpoint_paths(models_dir)
    device = regression.select_device(args.device)
    matrix = regression.predict_five_folds(checkpoints, model_rows, config, device, args.batch_size)
    direct = prediction_rows(model_rows, matrix)
    fields = [
        "image_id", "class_name", "target_ri", "variant", "pts_path",
        "fold_1_ri", "fold_2_ri", "fold_3_ri", "fold_4_ri", "fold_5_ri",
        "ri_predicted", "ri_model_sd", "absolute_error", "signed_error",
    ]
    write_csv(run_dir / "variant_predictions.csv", fields, direct)
    summary = summary_rows(direct)
    summary_fields = [
        "variant", "sample_count", "mae", "rmse", "mean_signed_error", "pearson_r",
        "mean_ri_model_sd", "median_ri_model_sd", "mae_delta_vs_baseline",
        "rmse_delta_vs_baseline", "mean_sd_delta_vs_baseline",
    ]
    write_csv(run_dir / "variant_metrics.csv", summary_fields, summary)
    tta = tta_rows(direct)
    write_csv(run_dir / "m3_fixed_tta_predictions.csv", [field for field in fields if field != "pts_path"] + ["source_variants"], tta)
    tta_metric = metrics(tta)
    baseline_metric = metrics([row for row in direct if row["variant"] == "baseline"])
    tta_summary = [{
        "variant": "m3_fixed_tta_ensemble",
        **{key: f"{value:.10g}" if isinstance(value, float) else value for key, value in tta_metric.items()},
        "mae_delta_vs_baseline": f"{tta_metric['mae'] - baseline_metric['mae']:.10g}",
        "rmse_delta_vs_baseline": f"{tta_metric['rmse'] - baseline_metric['rmse']:.10g}",
        "mean_sd_delta_vs_baseline": f"{tta_metric['mean_ri_model_sd'] - baseline_metric['mean_ri_model_sd']:.10g}",
    }]
    write_csv(run_dir / "m3_fixed_tta_metrics.csv", summary_fields, tta_summary)
    logging.info("Direct metrics: %s", run_dir / "variant_metrics.csv")
    logging.info("TTA metrics: %s", run_dir / "m3_fixed_tta_metrics.csv")
    logging.info("Safety evaluation completed; log: %s", log_path)
    return run_dir


def main() -> None:
    try:
        run(parse_args())
    except Exception:
        logging.exception("Labelled safety evaluation failed")
        raise


if __name__ == "__main__":
    main()
