"""Compare PTS crop correction methods with the existing five-fold RI model.

This is an offline experiment. It does not change the production web pipeline.
The script reuses the formal regression model loader and preprocessing, writes
all generated images and CSV files under D:\\PTS-regression\\experiments, and
creates a UTF-8 text log for later troubleshooting.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
import shutil
import sys
from contextlib import redirect_stderr, redirect_stdout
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
MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "regression"
    / "ri_model"
    / "ConvNeXt-Tiny_5fold_seed37"
)
JOBS = (
    "20260826_112357_3deacb55",
    "20260826_112658_b9a5093d",
    "20260826_150946_be677fd3",
    "20260826_151434_7392925b",
    "20260826_151651_7c116ec6",
)
VARIANTS = (
    "raw_crop",
    "illumination_corrected",
    "illumination_plus_clahe",
    "perspective_corrected",
    "perspective_plus_illumination",
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


class Tee:
    """Write console output and a UTF-8 log at the same time."""

    def __init__(self, console, log_file):
        self.console = console
        self.log_file = log_file

    def write(self, message: str) -> int:
        self.console.write(message)
        self.log_file.write(message)
        return len(message)

    def flush(self) -> None:
        self.console.flush()
        self.log_file.flush()


def timestamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare PTS crop illumination and perspective correction methods."
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device for the five-fold model.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference batch size.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "crop_correction_comparison",
        help="Directory for this experiment's generated files.",
    )
    return parser.parse_args()


def load_regression_module():
    if not REGRESSION_SCRIPT.is_file():
        raise FileNotFoundError(f"Regression script does not exist: {REGRESSION_SCRIPT}")
    spec = importlib.util.spec_from_file_location(
        "pts_regression_inference_module", REGRESSION_SCRIPT
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load regression script: {REGRESSION_SCRIPT}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def parse_sample_number(text: str) -> int | None:
    match = re.search(r"sample\s*no\.?\s*(\d+)", str(text or ""), re.IGNORECASE)
    return int(match.group(1)) if match else None


def order_quad_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float32)
    point_sum = points.sum(axis=1)
    point_diff = np.diff(points, axis=1).reshape(-1)
    return np.asarray(
        [
            points[np.argmin(point_sum)],
            points[np.argmin(point_diff)],
            points[np.argmax(point_sum)],
            points[np.argmax(point_diff)],
        ],
        dtype=np.float32,
    )


def parse_obb_quads(label_path: Path, image_width: int, image_height: int) -> list[dict]:
    rows = []
    with label_path.open("r", encoding="utf-8") as file:
        for index, line in enumerate(file):
            values = line.strip().split()
            if len(values) < 9:
                continue
            class_id = int(float(values[0]))
            coordinates = np.asarray(
                [float(value) for value in values[1:9]], dtype=np.float32
            ).reshape(4, 2)
            coordinates[:, 0] *= image_width
            coordinates[:, 1] *= image_height
            rows.append(
                {
                    "idx": index,
                    "class_id": class_id,
                    "quad": coordinates,
                }
            )
    return rows


def perspective_crop(image: np.ndarray, quad: np.ndarray) -> np.ndarray:
    ordered = order_quad_points(quad)
    destination = np.asarray(
        [[0, 0], [199, 0], [199, 599], [0, 599]], dtype=np.float32
    )
    transform = cv2.getPerspectiveTransform(ordered, destination)
    return cv2.warpPerspective(
        image,
        transform,
        (200, 600),
        flags=cv2.INTER_CUBIC,
    )


def illumination_correct(image: np.ndarray) -> np.ndarray:
    """Reduce smooth shadow variation while keeping the RGB image format."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0].astype(np.float32)
    background = cv2.GaussianBlur(lightness, (0, 0), sigmaX=35, sigmaY=35)
    scale = float(np.median(background))
    corrected = lightness / np.maximum(background, 1.0) * scale
    lab[:, :, 0] = np.clip(corrected, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def illumination_plus_clahe(image: np.ndarray) -> np.ndarray:
    corrected = illumination_correct(image)
    lab = cv2.cvtColor(corrected, cv2.COLOR_BGR2LAB)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    lab[:, :, 0] = clahe.apply(lab[:, :, 0])
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def image_stats(image: np.ndarray) -> dict[str, float]:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    return {
        "brightness_mean": float(np.mean(gray)),
        "brightness_sd": float(np.std(gray)),
        "brightness_p10": float(np.percentile(gray, 10)),
        "brightness_p50": float(np.percentile(gray, 50)),
        "brightness_p90": float(np.percentile(gray, 90)),
    }


def save_variant(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise IOError(f"Could not save experiment image: {path}")


def prepare_job(job_id: str, output_dir: Path) -> tuple[list[dict], list[dict]]:
    job_dir = PROJECT_ROOT / "runs" / "web_jobs" / job_id
    input_path = job_dir / "input" / "input.jpg"
    inference_dirs = list((job_dir / "inference").glob("predict_*/yolo11n-obb"))
    if not inference_dirs:
        raise FileNotFoundError(f"Detection output not found for job: {job_id}")
    detector_dir = max(inference_dirs, key=lambda path: path.stat().st_mtime)
    roi_dir = detector_dir / "roi_results"
    mapping_path = roi_dir / "qr_pts_mapping.csv"
    label_path = detector_dir / "predict" / "labels" / "input.txt"
    for path in (input_path, mapping_path, label_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required experiment input is missing: {path}")

    raw_image = cv2.imread(str(input_path), cv2.IMREAD_COLOR)
    if raw_image is None:
        raise RuntimeError(f"Could not read source image: {input_path}")
    height, width = raw_image.shape[:2]
    label_rows = parse_obb_quads(label_path, width, height)
    mapping_rows = read_csv(mapping_path)
    job_output = output_dir / job_id
    job_output.mkdir(parents=True, exist_ok=True)

    experiment_rows = []
    stats_rows = []
    for mapping_row in mapping_rows:
        pts_file = str(mapping_row.get("pts_file") or "").strip()
        original_path = roi_dir / pts_file
        original_image = cv2.imread(str(original_path), cv2.IMREAD_COLOR)
        if original_image is None:
            raise RuntimeError(f"Could not read saved PTS crop: {original_path}")
        pts_index = int(mapping_row["pts_obb_idx"])
        matching_labels = [row for row in label_rows if row["idx"] == pts_index]
        if not matching_labels:
            raise RuntimeError(
                f"PTS OBB index {pts_index} was not found in label file: {label_path}"
            )
        perspective_image = perspective_crop(raw_image, matching_labels[0]["quad"])
        images = {
            "raw_crop": original_image,
            "illumination_corrected": illumination_correct(original_image),
            "illumination_plus_clahe": illumination_plus_clahe(original_image),
            "perspective_corrected": perspective_image,
            "perspective_plus_illumination": illumination_correct(perspective_image),
        }
        sample_no = parse_sample_number(mapping_row.get("qr_text", ""))
        safe_sample = f"sample_{sample_no:02d}" if sample_no is not None else "sample_unknown"
        for variant, image in images.items():
            if variant == "raw_crop":
                prediction_path = original_path
                audit_path = job_output / variant / f"{safe_sample}.png"
                save_variant(audit_path, image)
            else:
                prediction_path = job_output / variant / f"{safe_sample}.png"
                save_variant(prediction_path, image)
                audit_path = prediction_path
            stats = image_stats(image)
            stats_rows.append(
                {
                    "job_id": job_id,
                    "sample_no": sample_no or "",
                    "qr_text": mapping_row.get("qr_text", ""),
                    "variant": variant,
                    "pts_file": pts_file,
                    "audit_image": str(audit_path),
                    **{key: f"{value:.8f}" for key, value in stats.items()},
                }
            )
            experiment_rows.append(
                {
                    "job_id": job_id,
                    "image": mapping_row.get("image", "input"),
                    "pair_id": mapping_row.get("pair_id", ""),
                    "qr_text": mapping_row.get("qr_text", ""),
                    "sample_no": sample_no or "",
                    "variant": variant,
                    "pts_file": pts_file,
                    "pts_path": prediction_path,
                }
            )
    return experiment_rows, stats_rows


def format_number(value: float) -> str:
    return "" if not math.isfinite(float(value)) else f"{float(value):.10g}"


def run_experiment(args: argparse.Namespace) -> Path:
    output_dir = args.output_root.resolve() / f"run_{timestamp()}"
    output_dir.mkdir(parents=True, exist_ok=False)
    log_path = output_dir / "experiment_log.txt"
    with log_path.open("w", encoding="utf-8") as log_file:
        stdout_tee = Tee(sys.stdout, log_file)
        stderr_tee = Tee(sys.stderr, log_file)
        with redirect_stdout(stdout_tee), redirect_stderr(stderr_tee):
            print("========== PTS 自动裁剪校正对照实验开始 ==========")
            print(f"实验输出目录：{output_dir}")
            print(f"模型目录：{MODEL_DIR}")
            print(f"实验方法：{', '.join(VARIANTS)}")
            if args.batch_size < 1:
                raise ValueError("--batch-size must be at least 1")

            regression = load_regression_module()
            config = regression.load_config(MODEL_DIR / "config_used.yaml")
            checkpoints = regression.discover_checkpoint_paths(MODEL_DIR)
            device = regression.select_device(args.device)
            print(f"设备：{device}")

            all_rows = []
            all_stats = []
            for job_id in JOBS:
                print(f"准备任务：{job_id}")
                rows, stats = prepare_job(job_id, output_dir)
                all_rows.extend(rows)
                all_stats.extend(stats)
            print(f"总输入数量：{len(all_rows)}（{len(JOBS)} 张图片 × 4 条 × {len(VARIANTS)} 种版本）")

            prediction_matrix = regression.predict_five_folds(
                checkpoints,
                all_rows,
                config,
                device,
                args.batch_size,
            )
            if prediction_matrix.shape != (5, len(all_rows)):
                raise RuntimeError(f"Unexpected prediction matrix shape: {prediction_matrix.shape}")

            result_rows = []
            for index, source_row in enumerate(all_rows):
                fold_values = prediction_matrix[:, index].astype(float)
                mean_value = float(np.mean(fold_values))
                sd_value = float(np.std(fold_values, ddof=1))
                result_rows.append(
                    {
                        "job_id": source_row["job_id"],
                        "sample_no": source_row["sample_no"],
                        "qr_text": source_row["qr_text"],
                        "pair_id": source_row["pair_id"],
                        "variant": source_row["variant"],
                        "pts_file": source_row["pts_file"],
                        "pts_path": str(source_row["pts_path"]),
                        "fold_1_ri": format_number(fold_values[0]),
                        "fold_2_ri": format_number(fold_values[1]),
                        "fold_3_ri": format_number(fold_values[2]),
                        "fold_4_ri": format_number(fold_values[3]),
                        "fold_5_ri": format_number(fold_values[4]),
                        "ri_mean": format_number(mean_value),
                        "ri_sd": format_number(sd_value),
                    }
                )

            raw_lookup = {
                (row["job_id"], str(row["sample_no"])): row
                for row in result_rows
                if row["variant"] == "raw_crop"
            }
            for row in result_rows:
                raw_row = raw_lookup[(row["job_id"], str(row["sample_no"]))]
                row["ri_mean_delta_vs_raw"] = format_number(
                    float(row["ri_mean"]) - float(raw_row["ri_mean"])
                )
                row["ri_sd_delta_vs_raw"] = format_number(
                    float(row["ri_sd"]) - float(raw_row["ri_sd"])
                )

            result_rows.sort(
                key=lambda row: (
                    row["job_id"],
                    int(row["sample_no"]),
                    VARIANTS.index(row["variant"]),
                )
            )
            write_csv(
                output_dir / "variant_predictions.csv",
                list(result_rows[0].keys()),
                result_rows,
            )
            write_csv(
                output_dir / "variant_image_stats.csv",
                list(all_stats[0].keys()),
                sorted(all_stats, key=lambda row: (row["job_id"], int(row["sample_no"]), VARIANTS.index(row["variant"]))),
            )

            summary_rows = []
            for variant in VARIANTS:
                selected = [row for row in result_rows if row["variant"] == variant]
                sd_values = np.asarray([float(row["ri_sd"]) for row in selected], dtype=float)
                mean_values = np.asarray([float(row["ri_mean"]) for row in selected], dtype=float)
                summary_rows.append(
                    {
                        "variant": variant,
                        "sample_count": len(selected),
                        "mean_ri_sd": format_number(float(np.mean(sd_values))),
                        "median_ri_sd": format_number(float(np.median(sd_values))),
                        "max_ri_sd": format_number(float(np.max(sd_values))),
                        "mean_predicted_ri": format_number(float(np.mean(mean_values))),
                        "mean_brightness": format_number(
                            float(
                                np.mean(
                                    [
                                        float(row["brightness_mean"])
                                        for row in all_stats
                                        if row["variant"] == variant
                                    ]
                                )
                            )
                        ),
                    }
                )
            write_csv(
                output_dir / "variant_summary.csv",
                list(summary_rows[0].keys()),
                summary_rows,
            )

            metadata = {
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "jobs": list(JOBS),
                "variants": list(VARIANTS),
                "model_dir": str(MODEL_DIR),
                "regression_script": str(REGRESSION_SCRIPT),
                "device": str(device),
                "config": config,
                "notes": [
                    "raw_crop uses the existing PTS crop saved by the detector.",
                    "illumination correction operates on the Lab lightness channel.",
                    "perspective correction uses the four YOLO OBB corners and outputs 200x600.",
                    "This experiment has no ground-truth RI labels for the two uploaded photos.",
                    "A lower fold SD alone is not sufficient evidence that a correction is valid.",
                ],
            }
            (output_dir / "experiment_config.json").write_text(
                json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"预测结果：{output_dir / 'variant_predictions.csv'}")
            print(f"方法汇总：{output_dir / 'variant_summary.csv'}")
            print(f"图像统计：{output_dir / 'variant_image_stats.csv'}")
            print(f"运行日志：{log_path}")
            print("========== PTS 自动裁剪校正对照实验完成 ==========")
    return output_dir


def main() -> None:
    args = parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
