"""Predict RI and CFU/mL from PTS crops with the ConvNeXt-Tiny five-fold model.

The original file evaluated a labelled external test set and iterated over
many model families and seeds. The project version is an inference module for
the current first-stage workflow:

    PTS crop -> five ConvNeXt-Tiny folds -> mean RI -> work-curve inversion

It reads ``qr_pts_mapping.csv`` produced by the YOLO11n-OBB script, keeps the
QR text as sample metadata, and does not use QR text as a model feature. The
work-curve fit and its raw points are loaded from the project data directory.
Both fold-to-fold RI variation and calibration uncertainty are written to the
result CSV. Every run also writes a UTF-8 text log.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import sys
import time
from contextlib import nullcontext, redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torchvision.transforms as transforms
import yaml
from PIL import Image


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_ROOT = (
    PROJECT_ROOT
    / "models"
    / "regression"
    / "ri_model"
    / "ConvNeXt-Tiny_5fold_seed37"
)
DEFAULT_CURVE_FIT = PROJECT_ROOT / "data" / "work_curve" / "work_curve_fit.json"
DEFAULT_CURVE_POINTS = PROJECT_ROOT / "data" / "work_curve" / "work_curve_points.csv"
DEFAULT_INFERENCE_ROOT = PROJECT_ROOT / "runs" / "inference"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs" / "regression"

IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}
MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
FOLD_COUNT = 5
INFERENCE_WEIGHTS_DIRECTORY = "inference_weights"
INFERENCE_WEIGHTS_MANIFEST = "manifest.json"


class Tee:
    """Write console output to both the terminal and a text log."""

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


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use the ConvNeXt-Tiny five-fold RI ensemble on PTS crops and "
            "convert RI to CFU/mL with the project work curve."
        )
    )
    parser.add_argument(
        "--roi-dir",
        type=Path,
        default=None,
        help=(
            "Directory containing PTS crops and qr_pts_mapping.csv. "
            "If omitted, use the newest ROI result under runs/inference."
        ),
    )
    parser.add_argument(
        "--mapping-csv",
        type=Path,
        default=None,
        help="Optional explicit QR/PTS mapping CSV.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=DEFAULT_MODEL_ROOT,
        help="ConvNeXt-Tiny five-fold model directory.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Preprocessing YAML. Default: config_used.yaml under --models-dir.",
    )
    parser.add_argument(
        "--curve-fit",
        type=Path,
        default=DEFAULT_CURVE_FIT,
        help="JSON file containing the RI/log10(CFU/mL) fit.",
    )
    parser.add_argument(
        "--curve-points",
        type=Path,
        default=DEFAULT_CURVE_POINTS,
        help="Raw work-curve CSV containing lgC, RI and measured SD.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Parent directory for timestamped regression results.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference batch size. Default: 32.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device. auto selects CUDA when available.",
    )
    parser.add_argument(
        "--uncertainty-z-score",
        type=float,
        default=1.96,
        help="Multiplier for the RI uncertainty interval. Default: 1.96.",
    )
    return parser.parse_args()


def select_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available.")
        return torch.device("cuda")
    if requested == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def create_unique_run_dir(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    base = output_root / f"RI_CFU_inference_{timestamp()}"
    candidate = base
    suffix = 2
    while candidate.exists():
        candidate = output_root / f"{base.name}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=False)
    return candidate


def load_config(path: Path) -> dict:
    if not path.is_file():
        raise FileNotFoundError(f"Preprocessing config does not exist: {path}")
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML preprocessing config: {path}")
    return config


def build_transform(config: dict) -> transforms.Compose:
    required = ("resize_h", "resize_w", "pad_left", "pad_right", "image_size")
    missing = [key for key in required if key not in config]
    if missing:
        raise ValueError(f"Preprocessing config is missing fields: {missing}")
    return transforms.Compose(
        [
            transforms.Resize((int(config["resize_h"]), int(config["resize_w"]))),
            transforms.Pad(
                (int(config["pad_left"]), 0, int(config["pad_right"]), 0),
                fill=0,
            ),
            transforms.Resize((int(config["image_size"]), int(config["image_size"]))),
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ]
    )


def load_curve(fit_path: Path, points_path: Path) -> dict:
    if not fit_path.is_file():
        raise FileNotFoundError(f"Work-curve fit JSON does not exist: {fit_path}")
    if not points_path.is_file():
        raise FileNotFoundError(f"Work-curve points CSV does not exist: {points_path}")
    with fit_path.open("r", encoding="utf-8") as file:
        fit = json.load(file)
    try:
        slope = float(fit["slope"])
        intercept = float(fit["intercept"])
        valid_range = tuple(float(value) for value in fit["valid_lgC_range"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid work-curve fit JSON: {fit_path}") from error
    if slope <= 0 or len(valid_range) != 2 or valid_range[0] >= valid_range[1]:
        raise ValueError(f"Invalid slope or valid range in work-curve fit: {fit_path}")

    points = []
    with points_path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        required = {"lgC_CFU_per_mL", "RI", "measured_SD"}
        if not required.issubset(set(reader.fieldnames or [])):
            raise ValueError(
                f"Work-curve CSV must contain {sorted(required)}: {points_path}"
            )
        for row in reader:
            if not any(str(value or "").strip() for value in row.values()):
                continue
            try:
                points.append(
                    {
                        "log10_c": float(row["lgC_CFU_per_mL"]),
                        "ri": float(row["RI"]),
                        "sd_ri": float(row["measured_SD"]),
                    }
                )
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid numeric work-curve row: {row}") from error
    if len(points) < 3 or any(point["sd_ri"] <= 0 for point in points):
        raise ValueError("At least three work-curve points with positive SD are required.")
    return {
        "fit": fit,
        "slope": slope,
        "intercept": intercept,
        "valid_log10_range": valid_range,
        "points": points,
    }


def build_calibration_uncertainty(curve: dict) -> dict:
    points = curve["points"]
    x = np.asarray([point["log10_c"] for point in points], dtype=float)
    y = np.asarray([point["ri"] for point in points], dtype=float)
    sd = np.asarray([point["sd_ri"] for point in points], dtype=float)
    design = np.column_stack([np.ones_like(x), x])
    weights = 1.0 / np.square(sd)
    normal_matrix = design.T @ (weights[:, None] * design)
    inverse_normal_matrix = np.linalg.pinv(normal_matrix)
    fitted = curve["intercept"] + curve["slope"] * x
    residuals = y - fitted
    dof = max(len(x) - 2, 1)
    ordinary_residual_sd = float(np.sqrt(np.sum(np.square(residuals)) / dof))
    reported_rss = float(curve["fit"].get("residual_sum_of_squares", np.sum(weights * residuals**2)))
    covariance = (reported_rss / dof) * inverse_normal_matrix
    return {
        "ordinary_residual_sd_ri": ordinary_residual_sd,
        "parameter_covariance_intercept_slope": covariance,
        "parameter_se_intercept_slope": np.sqrt(np.diag(covariance)),
        "weighted_residual_sum_of_squares": reported_rss,
        "point_count": len(points),
    }


def calibration_prediction_sd_ri(log10_values: np.ndarray, curve: dict, info: dict) -> np.ndarray:
    covariance = np.asarray(info["parameter_covariance_intercept_slope"], dtype=float)
    residual_sd = float(info["ordinary_residual_sd_ri"])
    low, high = curve["valid_log10_range"]
    result = np.full(log10_values.shape, np.nan, dtype=float)
    valid = np.isfinite(log10_values) & (log10_values >= low) & (log10_values <= high)
    for index in np.flatnonzero(valid):
        vector = np.asarray([1.0, log10_values[index]], dtype=float)
        parameter_variance = float(vector @ covariance @ vector)
        result[index] = math.sqrt(max(parameter_variance, 0.0) + residual_sd**2)
    return result


def discover_latest_roi_dir(input_root: Path) -> Path:
    input_root = resolve_project_path(input_root)
    if not input_root.is_dir():
        raise FileNotFoundError(f"Inference output root does not exist: {input_root}")
    mapping_files = list(input_root.rglob("qr_pts_mapping.csv"))
    if not mapping_files:
        raise FileNotFoundError(
            f"No qr_pts_mapping.csv found under the inference output root: {input_root}"
        )
    return max(mapping_files, key=lambda path: path.stat().st_mtime).parent


def load_input_rows(roi_dir: Path, mapping_csv: Path | None) -> list[dict]:
    roi_dir = resolve_project_path(roi_dir)
    if not roi_dir.is_dir():
        raise FileNotFoundError(f"ROI directory does not exist: {roi_dir}")
    if mapping_csv is None:
        candidate = roi_dir / "qr_pts_mapping.csv"
        mapping_csv = candidate if candidate.is_file() else None

    rows = []
    if mapping_csv is not None:
        mapping_csv = resolve_project_path(mapping_csv)
        if not mapping_csv.is_file():
            raise FileNotFoundError(f"Mapping CSV does not exist: {mapping_csv}")
        with mapping_csv.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            if "pts_file" not in (reader.fieldnames or []):
                raise ValueError(f"Mapping CSV has no pts_file column: {mapping_csv}")
            for index, source_row in enumerate(reader, start=1):
                pts_file = str(source_row.get("pts_file") or "").strip()
                if not pts_file:
                    continue
                pts_path = Path(pts_file)
                if not pts_path.is_absolute():
                    pts_path = mapping_csv.parent / pts_path
                if not pts_path.is_file():
                    raise FileNotFoundError(f"PTS crop listed in mapping is missing: {pts_path}")
                rows.append(
                    {
                        "input_index": index,
                        "image": str(source_row.get("image") or ""),
                        "pair_id": str(source_row.get("pair_id") or ""),
                        "qr_text": str(source_row.get("qr_text") or ""),
                        "pts_file": pts_file,
                        "pts_path": pts_path,
                    }
                )
    else:
        image_paths = sorted(
            (
                path
                for path in roi_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda path: path.name.casefold(),
        )
        pts_named = [path for path in image_paths if "_pts_" in path.stem.lower()]
        selected_paths = pts_named if pts_named else image_paths
        for index, pts_path in enumerate(selected_paths, start=1):
            rows.append(
                {
                    "input_index": index,
                    "image": pts_path.stem,
                    "pair_id": "",
                    "qr_text": "",
                    "pts_file": pts_path.name,
                    "pts_path": pts_path,
                }
            )
    if not rows:
        raise ValueError(f"No PTS crop is available for RI inference in: {roi_dir}")
    return rows


def fold_checkpoint_paths(models_dir: Path) -> list[Path]:
    return [
        models_dir / f"fold_{index}" / "best_model.pth"
        for index in range(1, FOLD_COUNT + 1)
    ]


def discover_original_checkpoints(models_dir: Path) -> list[Path]:
    paths = fold_checkpoint_paths(resolve_project_path(models_dir))
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "The ConvNeXt-Tiny five-fold model is incomplete; missing: "
            + "; ".join(str(path) for path in missing)
        )
    return paths


def checkpoint_file_info(paths: list[Path]) -> list[dict[str, int]]:
    files = []
    for path in paths:
        info = path.stat()
        files.append(
            {
                "size": info.st_size,
                "mtime_ns": info.st_mtime_ns,
                "ctime_ns": info.st_ctime_ns,
                "device": info.st_dev,
                "inode": info.st_ino,
            }
        )
    return files


def inference_source_info(paths: list[Path]) -> dict:
    return {
        "files": checkpoint_file_info(paths),
        "torch_version": str(torch.__version__),
    }


def inference_checkpoint_directory(models_dir: Path, source_info: dict) -> Path:
    fingerprint = hashlib.sha256(
        json.dumps(source_info, sort_keys=True).encode("utf-8")
    ).hexdigest()
    return models_dir / INFERENCE_WEIGHTS_DIRECTORY / fingerprint


def discover_exported_checkpoints(directory: Path, source_info: dict) -> list[Path] | None:
    paths = fold_checkpoint_paths(directory)
    try:
        manifest = json.loads((directory / INFERENCE_WEIGHTS_MANIFEST).read_text(encoding="utf-8"))
        if manifest == {"source": source_info, "files": checkpoint_file_info(paths)}:
            return paths
    except (OSError, ValueError):
        pass
    return None


def discover_checkpoint_paths(models_dir: Path) -> list[Path]:
    models_dir = resolve_project_path(models_dir)
    originals = discover_original_checkpoints(models_dir)
    try:
        source_info = inference_source_info(originals)
        directory = inference_checkpoint_directory(models_dir, source_info)
        exported = discover_exported_checkpoints(directory, source_info)
        if exported is not None:
            print("权重类型：推理专用")
            return exported
    except OSError:
        pass
    print("权重类型：原始训练包")
    return originals


def create_model(config: dict, device: torch.device) -> nn.Module:
    model_name = str(config.get("model_name", "convnext_tiny"))
    dropout = float(config.get("dropout", 0.5))
    # pretrained=False is intentional: the checkpoint contains the trained weights.
    model = timm.create_model(
        model_name,
        pretrained=False,
        num_classes=1,
        drop_rate=dropout,
    )
    return model.to(device)


def extract_model_state_dict(checkpoint, checkpoint_path: Path) -> dict:
    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        return checkpoint["model_state_dict"]
    if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        return checkpoint["state_dict"]
    if isinstance(checkpoint, dict):
        return checkpoint
    raise ValueError(f"Unsupported checkpoint format: {checkpoint_path}")


def load_checkpoint(model: nn.Module, checkpoint_path: Path, device: torch.device) -> None:
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(extract_model_state_dict(checkpoint, checkpoint_path))


def load_image_tensor(path: Path, transform) -> torch.Tensor:
    try:
        with Image.open(path) as image:
            return transform(image.convert("RGB"))
    except Exception as error:
        raise RuntimeError(f"Failed to load PTS crop {path}: {error}") from error


def predict_five_folds(
    checkpoint_paths: list[Path],
    input_rows: list[dict],
    config: dict,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    transform = build_transform(config)
    paths = [row["pts_path"] for row in input_rows]
    use_amp = device.type == "cuda" and bool(config.get("amp", True))
    fold_predictions = []
    model_build_seconds = 0.0
    checkpoint_seconds = 0.0
    preprocess_seconds = 0.0
    forward_seconds = 0.0

    folds_started_at = time.perf_counter()
    for fold_index, checkpoint_path in enumerate(checkpoint_paths, start=1):
        print(f"加载 fold_{fold_index}：{checkpoint_path}")
        model_started_at = time.perf_counter()
        model = create_model(config, device)
        model_built_at = time.perf_counter()
        load_checkpoint(model, checkpoint_path, device)
        checkpoint_loaded_at = time.perf_counter()
        model_build_seconds += model_built_at - model_started_at
        checkpoint_seconds += checkpoint_loaded_at - model_built_at
        model.eval()
        predictions = []
        with torch.no_grad():
            for start in range(0, len(paths), batch_size):
                preprocess_started_at = time.perf_counter()
                batch_paths = paths[start : start + batch_size]
                images = torch.stack(
                    [load_image_tensor(path, transform) for path in batch_paths]
                ).to(device, non_blocking=device.type == "cuda")
                images_prepared_at = time.perf_counter()
                context = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if use_amp
                    else nullcontext()
                )
                with context:
                    output = model(images).reshape(-1)
                predictions.extend(output.float().cpu().numpy().tolist())
                predictions_collected_at = time.perf_counter()
                preprocess_seconds += images_prepared_at - preprocess_started_at
                forward_seconds += predictions_collected_at - images_prepared_at
        fold_predictions.append(np.asarray(predictions, dtype=float))
        print(f"fold_{fold_index} 完成，样本数：{len(predictions)}")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    matrix = np.vstack(fold_predictions)
    if matrix.shape != (FOLD_COUNT, len(input_rows)):
        raise RuntimeError(f"Unexpected five-fold prediction matrix shape: {matrix.shape}")
    print(
        f"[耗时] 回归五折合计={time.perf_counter() - folds_started_at:.3f} 秒 | "
        f"创建模型={model_build_seconds:.3f} 秒 | "
        f"读权重={checkpoint_seconds:.3f} 秒 | "
        f"图像预处理与搬运={preprocess_seconds:.3f} 秒 | "
        f"模型计算与结果取回={forward_seconds:.3f} 秒"
    )
    return matrix


def cfu_range_label(log10_cfu: float, valid_range: tuple[float, float]) -> str:
    low, high = valid_range
    if log10_cfu < low:
        return f"<10^{low:g} CFU/mL"
    if log10_cfu > high:
        return f">10^{high:g} CFU/mL"
    return f"10^{math.floor(log10_cfu)} CFU/mL"


def format_cfu(cfu_ml: float) -> str:
    if not math.isfinite(cfu_ml):
        return ""
    return f"{cfu_ml:.4g} CFU/mL"


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def number_for_csv(value: float) -> str:
    return "" if not math.isfinite(float(value)) else f"{float(value):.10g}"


def sample_sort_key(row: dict) -> tuple[int, int, str]:
    """Sort output rows by decoded Sample No.; keep undecoded rows last."""
    qr_text = str(row.get("qr_text") or "")
    match = re.search(r"sample\s*no\.?\s*(\d+)", qr_text, flags=re.IGNORECASE)
    if match:
        return (0, int(match.group(1)), str(row.get("pair_id") or ""))
    return (1, 10**9, str(row.get("pair_id") or ""))


def build_result_rows(
    input_rows: list[dict],
    prediction_matrix: np.ndarray,
    curve: dict,
    calibration_info: dict,
    uncertainty_z: float,
) -> list[dict]:
    slope = curve["slope"]
    intercept = curve["intercept"]
    valid_range = curve["valid_log10_range"]
    fold_sd = np.std(prediction_matrix, axis=0, ddof=1)
    ri_mean = np.mean(prediction_matrix, axis=0)
    log10_values = (ri_mean - intercept) / slope
    cfu_values = np.power(10.0, log10_values)
    calibration_sd = calibration_prediction_sd_ri(log10_values, curve, calibration_info)
    total_sd = np.sqrt(fold_sd**2 + np.nan_to_num(calibration_sd, nan=0.0) ** 2)
    ri_low = ri_mean - uncertainty_z * total_sd
    ri_high = ri_mean + uncertainty_z * total_sd
    log10_low = (ri_low - intercept) / slope
    log10_high = (ri_high - intercept) / slope
    cfu_low = np.power(10.0, log10_low)
    cfu_high = np.power(10.0, log10_high)

    output_rows = []
    for index, source_row in enumerate(input_rows):
        log10_value = float(log10_values[index])
        cfu_value = float(cfu_values[index])
        if log10_value < valid_range[0]:
            status = "below_linear_range"
        elif log10_value > valid_range[1]:
            status = "above_linear_range"
        else:
            status = "within_linear_range"
        row = {
            "input_index": source_row["input_index"],
            "image": source_row["image"],
            "pair_id": source_row["pair_id"],
            "qr_text": source_row["qr_text"],
            "pts_file": source_row["pts_file"],
            "pts_path": str(source_row["pts_path"]),
        }
        for fold_index in range(FOLD_COUNT):
            row[f"fold_{fold_index + 1}_ri"] = number_for_csv(
                prediction_matrix[fold_index, index]
            )
        row.update(
            {
                "ri_predicted": number_for_csv(ri_mean[index]),
                "ri_model_sd": number_for_csv(fold_sd[index]),
                "ri_calibration_sd": number_for_csv(calibration_sd[index]),
                "ri_total_sd": number_for_csv(total_sd[index]),
                "ri_lower_95": number_for_csv(ri_low[index]),
                "ri_upper_95": number_for_csv(ri_high[index]),
                "log10_cfu_ml": number_for_csv(log10_value),
                "cfu_ml": number_for_csv(cfu_value),
                "cfu_lower_95": number_for_csv(cfu_low[index]),
                "cfu_upper_95": number_for_csv(cfu_high[index]),
                "cfu_display": format_cfu(cfu_value),
                "cfu_range_label": cfu_range_label(log10_value, valid_range),
                "ri_cfu_status": status,
                "is_cfu_extrapolated": status != "within_linear_range",
            }
        )
        output_rows.append(row)
    # pair_id is an internal detection order, not the physical or sample order.
    # Keep the saved CSV and all downstream displays in Sample No.1 -> No.4 order.
    return sorted(output_rows, key=sample_sort_key)


def run_inference(args: argparse.Namespace, run_dir: Path) -> dict:
    models_dir = resolve_project_path(args.models_dir)
    config_path = resolve_project_path(args.config) if args.config else models_dir / "config_used.yaml"
    curve_fit_path = resolve_project_path(args.curve_fit)
    curve_points_path = resolve_project_path(args.curve_points)
    roi_dir = (
        resolve_project_path(args.roi_dir)
        if args.roi_dir is not None
        else discover_latest_roi_dir(DEFAULT_INFERENCE_ROOT)
    )
    mapping_csv = resolve_project_path(args.mapping_csv) if args.mapping_csv else None
    if args.batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")
    if args.uncertainty_z_score <= 0:
        raise ValueError("--uncertainty-z-score must be greater than 0.")

    device = select_device(args.device)
    config = load_config(config_path)
    curve = load_curve(curve_fit_path, curve_points_path)
    calibration_info = build_calibration_uncertainty(curve)
    checkpoint_paths = discover_checkpoint_paths(models_dir)
    input_rows = load_input_rows(roi_dir, mapping_csv)

    print("========== ConvNeXt-Tiny 五折 RI/浓度推理开始 ==========")
    print(f"PTS 输入目录：{roi_dir}")
    print(f"映射 CSV：{mapping_csv or roi_dir / 'qr_pts_mapping.csv'}")
    print(f"模型目录：{models_dir}")
    print(f"预处理配置：{config_path}")
    print(f"工作曲线：{curve_fit_path}")
    print(f"输入 PTS 数量：{len(input_rows)}")
    print(f"设备：{device}")
    print(
        "工作曲线方程："
        f"RI = {curve['intercept']:.8g} + {curve['slope']:.8g} * log10(CFU/mL)"
    )
    print(f"线性有效范围：log10(CFU/mL)={curve['valid_log10_range']}")

    prediction_matrix = predict_five_folds(
        checkpoint_paths,
        input_rows,
        config,
        device,
        args.batch_size,
    )
    result_rows = build_result_rows(
        input_rows,
        prediction_matrix,
        curve,
        calibration_info,
        args.uncertainty_z_score,
    )
    result_csv = run_dir / "ri_cfu_predictions.csv"
    write_csv(
        result_csv,
        [
            "input_index",
            "image",
            "pair_id",
            "qr_text",
            "pts_file",
            "pts_path",
            "fold_1_ri",
            "fold_2_ri",
            "fold_3_ri",
            "fold_4_ri",
            "fold_5_ri",
            "ri_predicted",
            "ri_model_sd",
            "ri_calibration_sd",
            "ri_total_sd",
            "ri_lower_95",
            "ri_upper_95",
            "log10_cfu_ml",
            "cfu_ml",
            "cfu_lower_95",
            "cfu_upper_95",
            "cfu_display",
            "cfu_range_label",
            "ri_cfu_status",
            "is_cfu_extrapolated",
        ],
        result_rows,
    )

    shutil.copy2(config_path, run_dir / "config_used.yaml")
    shutil.copy2(curve_fit_path, run_dir / "work_curve_fit_used.json")
    shutil.copy2(curve_points_path, run_dir / "work_curve_points_used.csv")
    if mapping_csv is not None and mapping_csv.is_file():
        shutil.copy2(mapping_csv, run_dir / "qr_pts_mapping_used.csv")

    summary = {
        "status": "completed",
        "model": "ConvNeXt-Tiny",
        "ensemble": "mean of fold_1 through fold_5",
        "models_dir": str(models_dir),
        "checkpoint_paths": [str(path) for path in checkpoint_paths],
        "config_path": str(config_path),
        "roi_dir": str(roi_dir),
        "mapping_csv": str(mapping_csv) if mapping_csv else "",
        "curve_fit_path": str(curve_fit_path),
        "curve_points_path": str(curve_points_path),
        "output_csv": str(result_csv),
        "device": str(device),
        "batch_size": args.batch_size,
        "input_count": len(input_rows),
        "preprocessing": {
            "resize_h": int(config["resize_h"]),
            "resize_w": int(config["resize_w"]),
            "pad_left": int(config["pad_left"]),
            "pad_right": int(config["pad_right"]),
            "image_size": int(config["image_size"]),
        },
        "work_curve": {
            "equation": curve["fit"].get("equation", ""),
            "intercept": curve["intercept"],
            "slope": curve["slope"],
            "valid_log10_cfu_range": list(curve["valid_log10_range"]),
            "point_count": len(curve["points"]),
        },
        "uncertainty": {
            "z_score": args.uncertainty_z_score,
            "fold_sd": "sample standard deviation across five fold predictions",
            "calibration_sd": "work-curve parameter and ordinary fit residual uncertainty",
            "total_sd": "sqrt(fold_sd^2 + calibration_sd^2)",
            "technical_repeatability_included": False,
            "calibration_parameter_se_intercept_slope": calibration_info[
                "parameter_se_intercept_slope"
            ].tolist(),
            "calibration_ordinary_residual_sd_ri": calibration_info[
                "ordinary_residual_sd_ri"
            ],
        },
        "log_file": str(run_dir / "run_log.txt"),
    }
    (run_dir / "inference_run_info.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("========== ConvNeXt-Tiny 五折 RI/浓度推理完成 ==========")
    print(f"结果 CSV：{result_csv}")
    print(f"结果数量：{len(result_rows)}")
    return summary


def main() -> None:
    args = parse_args()
    output_root = resolve_project_path(args.output_root)
    run_dir = create_unique_run_dir(output_root)
    log_path = run_dir / "run_log.txt"
    with log_path.open("w", encoding="utf-8") as log_file:
        stdout_tee = Tee(sys.stdout, log_file)
        stderr_tee = Tee(sys.stderr, log_file)
        with redirect_stdout(stdout_tee), redirect_stderr(stderr_tee):
            print(f"项目目录：{PROJECT_ROOT}")
            print(f"本次输出目录：{run_dir}")
            try:
                run_inference(args, run_dir)
            except Exception as error:
                print(f"❌ RI/浓度推理失败：{error!r}")
                raise
            finally:
                print(f"运行日志：{log_path}")


if __name__ == "__main__":
    main()
