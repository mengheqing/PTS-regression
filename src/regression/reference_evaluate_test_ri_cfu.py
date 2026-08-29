"""Evaluate saved RI-regression models on the fixed test set and derive CFU results."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader

import train as base_train


ROOT = Path(__file__).resolve().parent
MODEL_ROOT = ROOT / "results" / "models"
DEFAULT_CONFIG_PATH = ROOT / "5foldconfig.yaml"

CALIBRATION_SLOPE = 0.05034
CALIBRATION_INTERCEPT = 0.0162
LINEAR_LOG10_CFU_MIN = 3.0
LINEAR_LOG10_CFU_MAX = 7.0
PLOT_LOG10_CFU_MAX = 9.0
PLOT_LOG10_CFU_MIN = 3.0
PLOT_AXIS_MIN = 2.0
PLOT_AXIS_MAX = 9.0
LINEAR_RI_MIN = (
    CALIBRATION_SLOPE * LINEAR_LOG10_CFU_MIN + CALIBRATION_INTERCEPT
)
LINEAR_RI_MAX = (
    CALIBRATION_SLOPE * LINEAR_LOG10_CFU_MAX + CALIBRATION_INTERCEPT
)

# Folder names in results/models are the user-facing model labels.
MODEL_SPECS = {
    "ConvNeXt-Tiny": {"model_name": "convnext_tiny", "image_size": 256},
    "DenseNet121": {"model_name": "densenet121", "image_size": 256},
    "DenseNet169": {"model_name": "densenet169", "image_size": 256},
    "DenseNet201": {"model_name": "densenet201", "image_size": 256},
    "EfficientNet-B0": {"model_name": "efficientnet_b0", "image_size": 256},
    "EfficientNetv2_rw_s": {"model_name": "efficientnetv2_rw_s", "image_size": 256},
    "MobileNetv3_large": {"model_name": "mobilenetv3_large_100", "image_size": 256},
    "ResNet18": {"model_name": "resnet18", "image_size": 256},
    "ResNet34": {"model_name": "resnet34", "image_size": 256},
    "ResNet50": {"model_name": "resnet50", "image_size": 256},
    "ResNet50-D": {"model_name": "resnet50d", "image_size": 256},
    "Swin-Tiny": {
        "model_name": "swin_tiny_patch4_window7_224",
        "image_size": 224,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate saved RI regression model(s) on dataset/five_fold/test and "
            "derive CFU estimates using RI = 0.05034 * log10(CFU/mL) + 0.0162."
        )
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help=(
            "Model folder names under results/models. "
            "Default: evaluate every supported model found there."
        ),
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=MODEL_ROOT,
        help="Directory containing one best_model.pth per model folder.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Shared preprocessing configuration.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results",
        help="Parent directory for the timestamped evaluation result directory.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override test batch size. Default: batch_size_val in the YAML config.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device. Default: auto.",
    )
    return parser.parse_args()


def resolve(path: Path) -> Path:
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def resolve_device(requested_device: str) -> torch.device:
    if requested_device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available.")
        return torch.device("cuda")
    if requested_device == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_test_rows(config: dict) -> list[dict[str, str]]:
    rows = base_train.load_split_rows(
        ROOT,
        str(config["dataset_dir"]),
        str(config["test_subdir"]),
    )
    image_ids = [row["image_id"] for row in rows]
    if len(image_ids) != len(set(image_ids)):
        raise ValueError("Duplicate image_id values found in the fixed test metadata.")
    return rows


def make_test_loader(
    rows: list[dict[str, str]],
    config: dict,
    batch_size: int,
) -> DataLoader:
    dataset = base_train.RegressionDataset(
        rows,
        ROOT,
        base_train.build_transform(config, train=False),
    )
    num_workers = int(config["num_workers"])
    loader_kwargs = {
        "batch_size": batch_size,
        "shuffle": False,
        "num_workers": num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = int(config.get("prefetch_factor", 2))
    return DataLoader(dataset, **loader_kwargs)


def ri_to_log10_cfu(ri: float) -> float:
    return (ri - CALIBRATION_INTERCEPT) / CALIBRATION_SLOPE


def log10_cfu_to_cfu_ml(log10_cfu: float) -> float:
    return float(10.0**log10_cfu)


def ri_cfu_status(ri: float) -> str:
    if ri < LINEAR_RI_MIN:
        return "below_linear_range"
    if ri > LINEAR_RI_MAX:
        return "above_linear_range"
    return "within_linear_range"


def cfu_range_label(log10_cfu: float) -> str:
    if log10_cfu < LINEAR_LOG10_CFU_MIN:
        return "<10^3 CFU/mL"
    if log10_cfu > LINEAR_LOG10_CFU_MAX:
        return ">10^7 CFU/mL"
    return f"10^{int(np.floor(log10_cfu))} CFU/mL"


def derived_cfu_fields(ri: float) -> dict[str, object]:
    log10_cfu = ri_to_log10_cfu(ri)
    status = ri_cfu_status(ri)
    return {
        "log10_cfu": log10_cfu,
        "cfu_ml": log10_cfu_to_cfu_ml(log10_cfu),
        "cfu_range_label": cfu_range_label(log10_cfu),
        "ri_cfu_status": status,
        "is_cfu_extrapolated": status != "within_linear_range",
    }


def calculate_log10_metrics(
    measured_log10: np.ndarray,
    predicted_log10: np.ndarray,
) -> dict[str, float]:
    return base_train.regression_metrics(measured_log10, predicted_log10)


def plot_cfu_regression(
    output_dir: Path,
    measured_log10: np.ndarray,
    predicted_log10: np.ndarray,
) -> None:
    plot_mask = (
        (measured_log10 >= PLOT_LOG10_CFU_MIN)
        & (measured_log10 <= PLOT_LOG10_CFU_MAX)
    )
    plot_measured = measured_log10[plot_mask]
    plot_predicted = predicted_log10[plot_mask]
    if len(plot_measured) == 0:
        raise ValueError(
            "No samples remain for cfu_regression_scatter.png after applying "
            f"{PLOT_LOG10_CFU_MIN:g} <= log10(CFU/mL) <= "
            f"{PLOT_LOG10_CFU_MAX:g} to measured concentrations."
        )

    metrics = calculate_log10_metrics(plot_measured, plot_predicted)

    plt.figure(figsize=(8, 7))
    plt.scatter(
        plot_measured,
        plot_predicted,
        s=24,
        alpha=0.75,
        edgecolors="none",
    )
    plt.plot(
        [PLOT_AXIS_MIN, PLOT_AXIS_MAX],
        [PLOT_AXIS_MIN, PLOT_AXIS_MAX],
        "k--",
        label="Ideal y=x",
    )
    plt.xlabel("ImageJ-derived log10(CFU/mL)")
    plt.ylabel("Predicted log10(CFU/mL)")
    plt.title(
        "CFU regression: "
        f"MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}, "
        f"R$^2$={metrics['r2']:.4f}"
    )
    plt.legend()
    plt.grid(alpha=0.25)
    plt.xlim(PLOT_AXIS_MIN, PLOT_AXIS_MAX)
    plt.ylim(PLOT_AXIS_MIN, PLOT_AXIS_MAX)
    plt.tight_layout()
    plt.savefig(output_dir / "cfu_regression_scatter.png", dpi=300)
    plt.close()


def write_predictions(
    output_path: Path,
    rows: list[dict[str, str]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, object]:
    row_by_id = {row["image_id"]: row for row in rows}
    fieldnames = [
        "image_id",
        "renamed_image",
        "source_folder",
        "measured_ri",
        "predicted_ri",
        "ri_residual",
        "imagej_log10_cfu_ml",
        "predicted_log10_cfu_ml",
        "log10_cfu_residual",
        "imagej_cfu_ml",
        "predicted_cfu_ml",
        "imagej_cfu_range_label",
        "predicted_cfu_range_label",
        "imagej_ri_cfu_status",
        "predicted_ri_cfu_status",
        "imagej_is_cfu_extrapolated",
        "predicted_is_cfu_extrapolated",
    ]
    measured_log10: list[float] = []
    predicted_log10: list[float] = []
    measured_statuses: list[str] = []
    predicted_statuses: list[str] = []

    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for row, measured_ri, predicted_ri in zip(rows, y_true, y_pred):
            expected_row = row_by_id.get(row["image_id"])
            if expected_row is not row:
                raise RuntimeError("Test row ordering changed while writing predictions.")
            measured = derived_cfu_fields(float(measured_ri))
            predicted = derived_cfu_fields(float(predicted_ri))
            measured_log10.append(float(measured["log10_cfu"]))
            predicted_log10.append(float(predicted["log10_cfu"]))
            measured_statuses.append(str(measured["ri_cfu_status"]))
            predicted_statuses.append(str(predicted["ri_cfu_status"]))
            writer.writerow(
                {
                    "image_id": row["image_id"],
                    "renamed_image": row["renamed_image"],
                    "source_folder": row["source_folder"],
                    "measured_ri": float(measured_ri),
                    "predicted_ri": float(predicted_ri),
                    "ri_residual": float(predicted_ri - measured_ri),
                    "imagej_log10_cfu_ml": measured["log10_cfu"],
                    "predicted_log10_cfu_ml": predicted["log10_cfu"],
                    "log10_cfu_residual": (
                        float(predicted["log10_cfu"]) - float(measured["log10_cfu"])
                    ),
                    "imagej_cfu_ml": measured["cfu_ml"],
                    "predicted_cfu_ml": predicted["cfu_ml"],
                    "imagej_cfu_range_label": measured["cfu_range_label"],
                    "predicted_cfu_range_label": predicted["cfu_range_label"],
                    "imagej_ri_cfu_status": measured["ri_cfu_status"],
                    "predicted_ri_cfu_status": predicted["ri_cfu_status"],
                    "imagej_is_cfu_extrapolated": measured["is_cfu_extrapolated"],
                    "predicted_is_cfu_extrapolated": predicted["is_cfu_extrapolated"],
                }
            )

    measured_log10_array = np.asarray(measured_log10, dtype=float)
    predicted_log10_array = np.asarray(predicted_log10, dtype=float)
    within_both = np.asarray(
        [
            measured == "within_linear_range"
            and predicted == "within_linear_range"
            for measured, predicted in zip(measured_statuses, predicted_statuses)
        ],
        dtype=bool,
    )
    return {
        "measured_log10_cfu": measured_log10_array,
        "predicted_log10_cfu": predicted_log10_array,
        "within_both_linear_range": within_both,
    }


def metric_summary(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    conversion_data: dict[str, object],
) -> dict[str, object]:
    measured_log10 = conversion_data["measured_log10_cfu"]
    predicted_log10 = conversion_data["predicted_log10_cfu"]
    within_both = conversion_data["within_both_linear_range"]
    assert isinstance(measured_log10, np.ndarray)
    assert isinstance(predicted_log10, np.ndarray)
    assert isinstance(within_both, np.ndarray)

    within_metrics: dict[str, object]
    if int(within_both.sum()) >= 2:
        within_metrics = {
            "count": int(within_both.sum()),
            "ri_metrics": base_train.regression_metrics(
                y_true[within_both], y_pred[within_both]
            ),
            "log10_cfu_metrics": calculate_log10_metrics(
                measured_log10[within_both], predicted_log10[within_both]
            ),
        }
    else:
        within_metrics = {
            "count": int(within_both.sum()),
            "ri_metrics": None,
            "log10_cfu_metrics": None,
        }

    return {
        "fixed_test_count": int(len(y_true)),
        "ri_metrics_all_test_images": base_train.regression_metrics(y_true, y_pred),
        "log10_cfu_metrics_all_test_images": calculate_log10_metrics(
            measured_log10, predicted_log10
        ),
        "both_measured_and_predicted_within_linear_range": within_metrics,
        "calibration_curve": {
            "equation": "RI = 0.05034 * log10(CFU/mL) + 0.0162",
            "r_squared": 0.91465,
            "linear_log10_cfu_range": [
                LINEAR_LOG10_CFU_MIN,
                LINEAR_LOG10_CFU_MAX,
            ],
            "linear_ri_range": [LINEAR_RI_MIN, LINEAR_RI_MAX],
            "out_of_range_policy": (
                "CFU/mL values are retained in the CSV for traceability, but "
                "values outside the linear range must be interpreted as "
                "boundary/semquantitative results rather than exact concentrations."
            ),
        },
    }


def evaluate_model(
    model_label: str,
    model_dir: Path,
    base_config: dict,
    test_rows: list[dict[str, str]],
    output_dir: Path,
    batch_size: int,
    device: torch.device,
) -> dict[str, object]:
    spec = MODEL_SPECS[model_label]
    checkpoint_path = model_dir / "best_model.pth"
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Missing saved model checkpoint: {checkpoint_path}")

    config = dict(base_config)
    config["model_name"] = str(spec["model_name"])
    config["image_size"] = int(spec["image_size"])
    config["pretrained"] = False
    model_output_dir = output_dir / model_label
    model_output_dir.mkdir(parents=True, exist_ok=False)

    test_loader = make_test_loader(test_rows, config, batch_size)
    model = base_train.create_model(config, device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
    if "model_state_dict" not in checkpoint:
        raise ValueError(f"Checkpoint has no model_state_dict: {checkpoint_path}")
    model.load_state_dict(checkpoint["model_state_dict"])

    use_amp = device.type == "cuda" and bool(config.get("amp", True))
    y_true, y_pred, image_ids = base_train.collect_predictions(
        model,
        test_loader,
        device,
        use_amp,
    )
    expected_ids = [row["image_id"] for row in test_rows]
    if image_ids != expected_ids:
        raise RuntimeError(
            f"Test image order differs from metadata for {model_label}: "
            f"{image_ids[:3]} != {expected_ids[:3]}"
        )

    conversion_data = write_predictions(
        model_output_dir / "test_predictions_with_cfu.csv",
        test_rows,
        y_true,
        y_pred,
    )
    base_train.plot_regression_results(model_output_dir, y_true, y_pred)
    plot_cfu_regression(
        model_output_dir,
        conversion_data["measured_log10_cfu"],
        conversion_data["predicted_log10_cfu"],
    )
    summary = {
        "model_label": model_label,
        "model_name": config["model_name"],
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_seed": checkpoint.get("seed"),
        "image_size": config["image_size"],
        "batch_size": batch_size,
        "device": str(device),
        **metric_summary(y_true, y_pred, conversion_data),
    }
    (model_output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8",
    )
    return summary


def write_all_model_summary(
    output_path: Path,
    summaries: list[dict[str, object]],
) -> None:
    fieldnames = [
        "model_label",
        "model_name",
        "fixed_test_count",
        "ri_mae",
        "ri_rmse",
        "ri_r2",
        "log10_cfu_mae",
        "log10_cfu_rmse",
        "log10_cfu_r2",
        "both_within_linear_range_count",
        "both_within_linear_range_ri_mae",
        "both_within_linear_range_log10_cfu_mae",
        "checkpoint_path",
    ]
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            ri_metrics = summary["ri_metrics_all_test_images"]
            log10_metrics = summary["log10_cfu_metrics_all_test_images"]
            within_range = summary["both_measured_and_predicted_within_linear_range"]
            assert isinstance(ri_metrics, dict)
            assert isinstance(log10_metrics, dict)
            assert isinstance(within_range, dict)
            within_ri_metrics = within_range["ri_metrics"]
            within_log10_metrics = within_range["log10_cfu_metrics"]
            writer.writerow(
                {
                    "model_label": summary["model_label"],
                    "model_name": summary["model_name"],
                    "fixed_test_count": summary["fixed_test_count"],
                    "ri_mae": ri_metrics["mae"],
                    "ri_rmse": ri_metrics["rmse"],
                    "ri_r2": ri_metrics["r2"],
                    "log10_cfu_mae": log10_metrics["mae"],
                    "log10_cfu_rmse": log10_metrics["rmse"],
                    "log10_cfu_r2": log10_metrics["r2"],
                    "both_within_linear_range_count": within_range["count"],
                    "both_within_linear_range_ri_mae": (
                        within_ri_metrics["mae"]
                        if isinstance(within_ri_metrics, dict)
                        else ""
                    ),
                    "both_within_linear_range_log10_cfu_mae": (
                        within_log10_metrics["mae"]
                        if isinstance(within_log10_metrics, dict)
                        else ""
                    ),
                    "checkpoint_path": summary["checkpoint_path"],
                }
            )


def main() -> None:
    args = parse_args()
    models_dir = resolve(args.models_dir)
    config_path = resolve(args.config)
    output_parent = resolve(args.output_dir)
    config = base_train.load_config(config_path)
    test_rows = load_test_rows(config)
    batch_size = (
        int(args.batch_size)
        if args.batch_size is not None
        else int(config["batch_size_val"])
    )
    if batch_size < 1:
        raise ValueError("--batch-size must be at least 1.")

    available_models = sorted(
        path.name
        for path in models_dir.iterdir()
        if path.is_dir() and (path / "best_model.pth").is_file()
    )
    selected_models = args.models or available_models
    unsupported_models = [
        model for model in selected_models if model not in MODEL_SPECS
    ]
    missing_models = [
        model for model in selected_models if model not in available_models
    ]
    if unsupported_models:
        raise ValueError(
            "No inference specification for model folder(s): "
            f"{', '.join(unsupported_models)}. Add them to MODEL_SPECS first."
        )
    if missing_models:
        raise FileNotFoundError(
            "Model folder or best_model.pth not found: "
            f"{', '.join(missing_models)}"
        )

    device = resolve_device(args.device)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = output_parent / f"Test_RI_CFU_Evaluation_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, run_dir / "config_used.yaml")
    (run_dir / "run_info.json").write_text(
        json.dumps(
            {
                "models_dir": str(models_dir),
                "models": selected_models,
                "fixed_test_dir": str(
                    ROOT / config["dataset_dir"] / config["test_subdir"]
                ),
                "fixed_test_count": len(test_rows),
                "device": str(device),
                "batch_size": batch_size,
                "calibration_equation": (
                    "RI = 0.05034 * log10(CFU/mL) + 0.0162"
                ),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    all_summaries: list[dict[str, object]] = []
    for model_label in selected_models:
        print(f"\nEvaluating {model_label}...")
        summary = evaluate_model(
            model_label,
            models_dir / model_label,
            config,
            test_rows,
            run_dir,
            batch_size,
            device,
        )
        all_summaries.append(summary)
        ri_metrics = summary["ri_metrics_all_test_images"]
        assert isinstance(ri_metrics, dict)
        print(
            f"{model_label}: RI MAE={ri_metrics['mae']:.5f}, "
            f"RMSE={ri_metrics['rmse']:.5f}, R2={ri_metrics['r2']:.5f}"
        )

    (run_dir / "all_model_metrics_summary.json").write_text(
        json.dumps(all_summaries, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8",
    )
    write_all_model_summary(run_dir / "all_model_metrics_summary.csv", all_summaries)
    print(f"\nEvaluation complete: {run_dir}")


if __name__ == "__main__":
    main()
