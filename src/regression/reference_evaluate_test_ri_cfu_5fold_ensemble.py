"""Evaluate saved 5-fold RI-regression models on the fixed test set and derive CFU results."""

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
from evaluate_test_ri_cfu import (
    CALIBRATION_INTERCEPT,
    CALIBRATION_SLOPE,
    DEFAULT_CONFIG_PATH,
    LINEAR_LOG10_CFU_MAX,
    LINEAR_LOG10_CFU_MIN,
    LINEAR_RI_MAX,
    LINEAR_RI_MIN,
    MODEL_ROOT,
    MODEL_SPECS,
    PLOT_AXIS_MAX,
    PLOT_AXIS_MIN,
    PLOT_LOG10_CFU_MAX,
    PLOT_LOG10_CFU_MIN,
    ROOT,
    calculate_log10_metrics,
    cfu_range_label,
    derived_cfu_fields,
    load_test_rows,
    log10_cfu_to_cfu_ml,
    metric_summary,
    plot_cfu_regression,
    resolve,
    resolve_device,
    ri_cfu_status,
    ri_to_log10_cfu,
    make_test_loader,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate saved 5-fold RI regression models on dataset/five_fold/test "
            "and derive CFU estimates using RI = 0.05034 * log10(CFU/mL) + 0.0162."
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
        help="Directory containing one 5-fold checkpoint set per model folder.",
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


def get_checkpoint_paths(model_dir: Path) -> list[Path]:
    paths = [model_dir / f"best_model-{index}.pth" for index in range(1, 6)]
    missing = [path.name for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            f"Missing 5-fold checkpoints in {model_dir}: {', '.join(missing)}"
        )
    return paths


def write_fold_predictions(
    path: Path,
    image_ids: list[str],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> None:
    with path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "measured_ri", "predicted_ri", "residual"])
        for image_id, true_value, pred_value in zip(image_ids, y_true, y_pred):
            writer.writerow([image_id, true_value, pred_value, pred_value - true_value])


def write_predictions(
    output_path: Path,
    rows: list[dict[str, str]],
    y_true: np.ndarray,
    prediction_matrix: np.ndarray,
    fold_prediction_times_s: list[float],
    fold_prediction_times_per_image_s: list[float],
) -> dict[str, object]:
    fold_count = int(prediction_matrix.shape[0])
    ensemble_mean = np.mean(prediction_matrix, axis=0)
    ensemble_sd = np.std(prediction_matrix, axis=0, ddof=1)
    ensemble_time_per_image_s = float(np.mean(fold_prediction_times_per_image_s))
    ensemble_time_per_image_sd_s = float(
        np.std(fold_prediction_times_per_image_s, ddof=1)
    )
    row_by_id = {row["image_id"]: row for row in rows}
    fieldnames = [
        "image_id",
        "renamed_image",
        "source_folder",
        "measured_ri",
    ] + [f"fold_{fold_id}_predicted_ri" for fold_id in range(1, fold_count + 1)] + [
        "fold_1_prediction_time_s",
        "fold_2_prediction_time_s",
        "fold_3_prediction_time_s",
        "fold_4_prediction_time_s",
        "fold_5_prediction_time_s",
        "fold_1_prediction_time_per_image_s",
        "fold_2_prediction_time_per_image_s",
        "fold_3_prediction_time_per_image_s",
        "fold_4_prediction_time_per_image_s",
        "fold_5_prediction_time_per_image_s",
        "ensemble_prediction_time_s",
        "ensemble_prediction_time_per_image_s",
        "ensemble_prediction_time_per_image_sd_s",
        "ensemble_mean_ri",
        "ensemble_sd_ri",
        "ensemble_residual",
        "imagej_log10_cfu_ml",
        "ensemble_log10_cfu_ml",
        "log10_cfu_residual",
        "imagej_cfu_ml",
        "ensemble_cfu_ml",
        "imagej_cfu_range_label",
        "ensemble_cfu_range_label",
        "imagej_ri_cfu_status",
        "ensemble_ri_cfu_status",
        "imagej_is_cfu_extrapolated",
        "ensemble_is_cfu_extrapolated",
    ]
    measured_log10: list[float] = []
    predicted_log10: list[float] = []
    measured_statuses: list[str] = []
    predicted_statuses: list[str] = []

    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(fieldnames)
        for index, (row, measured_ri) in enumerate(zip(rows, y_true)):
            expected_row = row_by_id.get(row["image_id"])
            if expected_row is not row:
                raise RuntimeError(
                    "Test row ordering changed while writing ensemble predictions."
                )
            ensemble = derived_cfu_fields(float(ensemble_mean[index]))
            measured = derived_cfu_fields(float(measured_ri))
            measured_log10.append(float(measured["log10_cfu"]))
            predicted_log10.append(float(ensemble["log10_cfu"]))
            measured_statuses.append(str(measured["ri_cfu_status"]))
            predicted_statuses.append(str(ensemble["ri_cfu_status"]))
            writer.writerow(
                [
                    row["image_id"],
                    row["renamed_image"],
                    row["source_folder"],
                    float(measured_ri),
                    *[float(prediction_matrix[fold_id, index]) for fold_id in range(fold_count)],
                    *[float(value) for value in fold_prediction_times_s],
                    *[float(value) for value in fold_prediction_times_per_image_s],
                    float(np.sum(fold_prediction_times_s)),
                    ensemble_time_per_image_s,
                    ensemble_time_per_image_sd_s,
                    float(ensemble_mean[index]),
                    float(ensemble_sd[index]),
                    float(ensemble_mean[index] - measured_ri),
                    measured["log10_cfu"],
                    ensemble["log10_cfu"],
                    float(ensemble["log10_cfu"]) - float(measured["log10_cfu"]),
                    measured["cfu_ml"],
                    ensemble["cfu_ml"],
                    measured["cfu_range_label"],
                    ensemble["cfu_range_label"],
                    measured["ri_cfu_status"],
                    ensemble["ri_cfu_status"],
                    measured["is_cfu_extrapolated"],
                    ensemble["is_cfu_extrapolated"],
                ]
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
        "ensemble_mean": ensemble_mean,
        "ensemble_sd": ensemble_sd,
        "ensemble_time_per_image_s": ensemble_time_per_image_s,
        "ensemble_time_per_image_sd_s": ensemble_time_per_image_sd_s,
    }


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
        "prediction_time_per_image_mean_s",
        "prediction_time_per_image_sd_s",
        "ensemble_sd_mean",
        "ensemble_sd_median",
        "ensemble_sd_max",
        "checkpoint_paths",
    ]
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        for summary in summaries:
            ri_metrics = summary["ri_metrics_all_test_images"]
            log10_metrics = summary["log10_cfu_metrics_all_test_images"]
            ensemble_sd_summary = summary["ensemble_sd_summary"]
            timing_summary = summary["prediction_time_summary"]
            assert isinstance(ri_metrics, dict)
            assert isinstance(log10_metrics, dict)
            assert isinstance(ensemble_sd_summary, dict)
            assert isinstance(timing_summary, dict)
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
                    "prediction_time_per_image_mean_s": timing_summary[
                        "mean_per_image_s"
                    ],
                    "prediction_time_per_image_sd_s": timing_summary["sd_per_image_s"],
                    "ensemble_sd_mean": ensemble_sd_summary["mean"],
                    "ensemble_sd_median": ensemble_sd_summary["median"],
                    "ensemble_sd_max": ensemble_sd_summary["max"],
                    "checkpoint_paths": "; ".join(summary["checkpoint_paths"]),
                }
            )


def plot_model_timing_comparison(
    output_path: Path,
    summaries: list[dict[str, object]],
) -> None:
    ordered = sorted(
        summaries,
        key=lambda item: float(item["prediction_time_summary"]["mean_per_image_s"]),
    )
    labels = [str(item["model_label"]) for item in ordered]
    means = [float(item["prediction_time_summary"]["mean_per_image_s"]) for item in ordered]
    errors = [float(item["prediction_time_summary"]["sd_per_image_s"]) for item in ordered]

    plt.figure(figsize=(10, 6))
    y_pos = np.arange(len(labels))
    plt.barh(y_pos, means, xerr=errors, color="#5b9bd5", alpha=0.9)
    plt.yticks(y_pos, labels)
    plt.xlabel("Mean prediction time per image (s)")
    plt.ylabel("Model")
    plt.title("5-fold ensemble prediction time comparison")
    plt.grid(axis="x", alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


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
    checkpoint_paths = get_checkpoint_paths(model_dir)

    config = dict(base_config)
    config["model_name"] = str(spec["model_name"])
    config["image_size"] = int(spec["image_size"])
    config["pretrained"] = False
    model_output_dir = output_dir / model_label
    model_output_dir.mkdir(parents=True, exist_ok=False)

    test_loader = make_test_loader(test_rows, config, batch_size)
    use_amp = device.type == "cuda" and bool(config.get("amp", True))
    fold_predictions: list[np.ndarray] = []
    fold_test_metrics: dict[str, dict[str, float]] = {}
    all_true: np.ndarray | None = None
    all_ids: list[str] | None = None
    checkpoint_epochs: list[object] = []
    fold_prediction_times_s: list[float] = []
    fold_prediction_times_per_image_s: list[float] = []

    for fold_index, checkpoint_path in enumerate(checkpoint_paths, start=1):
        model = base_train.create_model(config, device)
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if "model_state_dict" not in checkpoint:
            raise ValueError(f"Checkpoint has no model_state_dict: {checkpoint_path}")
        model.load_state_dict(checkpoint["model_state_dict"])
        checkpoint_epochs.append(checkpoint.get("epoch"))

        start_time = time.perf_counter()
        y_true, y_pred, image_ids = base_train.collect_predictions(
            model,
            test_loader,
            device,
            use_amp,
        )
        elapsed_s = time.perf_counter() - start_time
        per_image_s = elapsed_s / len(y_true)
        fold_prediction_times_s.append(float(elapsed_s))
        fold_prediction_times_per_image_s.append(float(per_image_s))
        if all_true is None:
            all_true = y_true
            all_ids = image_ids
        elif image_ids != all_ids or not np.array_equal(y_true, all_true):
            raise RuntimeError(
                f"Test ordering or RI labels differ between fold predictions for {model_label}"
            )

        fold_predictions.append(y_pred)
        fold_test_metrics[f"fold_{fold_index}"] = base_train.regression_metrics(
            y_true, y_pred
        )
        write_fold_predictions(
            model_output_dir / f"best_test_predictions_fold{fold_index}.csv",
            image_ids,
            y_true,
            y_pred,
        )
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    assert all_true is not None and all_ids is not None
    prediction_matrix = np.vstack(fold_predictions)
    conversion_data = write_predictions(
        model_output_dir / "ensemble_test_predictions.csv",
        test_rows,
        all_true,
        prediction_matrix,
        fold_prediction_times_s,
        fold_prediction_times_per_image_s,
    )
    ensemble_mean = conversion_data["ensemble_mean"]
    ensemble_sd = conversion_data["ensemble_sd"]
    assert isinstance(ensemble_mean, np.ndarray)
    assert isinstance(ensemble_sd, np.ndarray)

    ensemble_metrics = base_train.regression_metrics(all_true, ensemble_mean)
    base_train.plot_regression_results(model_output_dir, all_true, ensemble_mean)
    plot_cfu_regression(
        model_output_dir,
        conversion_data["measured_log10_cfu"],
        conversion_data["predicted_log10_cfu"],
    )
    summary = {
        "model_label": model_label,
        "model_name": config["model_name"],
        "checkpoint_paths": [str(path) for path in checkpoint_paths],
        "checkpoint_epochs": checkpoint_epochs,
        "image_size": config["image_size"],
        "batch_size": batch_size,
        "device": str(device),
        "fixed_test_count": len(all_true),
        "fold_test_metrics": fold_test_metrics,
        "ri_metrics_all_test_images": ensemble_metrics,
        "log10_cfu_metrics_all_test_images": calculate_log10_metrics(
            conversion_data["measured_log10_cfu"],
            conversion_data["predicted_log10_cfu"],
        ),
        "prediction_time_summary": {
            "fold_total_times_s": fold_prediction_times_s,
            "fold_time_per_image_s": fold_prediction_times_per_image_s,
            "mean_per_image_s": float(np.mean(fold_prediction_times_per_image_s)),
            "sd_per_image_s": float(np.std(fold_prediction_times_per_image_s, ddof=1)),
            "mean_total_s": float(np.mean(fold_prediction_times_s)),
            "sd_total_s": float(np.std(fold_prediction_times_s, ddof=1)),
        },
        "both_measured_and_predicted_within_linear_range": metric_summary(
            all_true, ensemble_mean, conversion_data
        )["both_measured_and_predicted_within_linear_range"],
        "ensemble_sd_summary": {
            "mean": float(np.mean(ensemble_sd)),
            "median": float(np.median(ensemble_sd)),
            "max": float(np.max(ensemble_sd)),
        },
        "calibration_curve": {
            "equation": "RI = 0.05034 * log10(CFU/mL) + 0.0162",
            "r_squared": 0.91465,
            "linear_log10_cfu_range": [
                LINEAR_LOG10_CFU_MIN,
                LINEAR_LOG10_CFU_MAX,
            ],
            "linear_ri_range": [LINEAR_RI_MIN, LINEAR_RI_MAX],
        },
    }
    (model_output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=True),
        encoding="utf-8",
    )
    return summary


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
        if path.is_dir() and (path / "best_model-1.pth").is_file()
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
            "Model folder or best_model-1..5.pth not found: "
            f"{', '.join(missing_models)}"
        )

    device = resolve_device(args.device)
    timestamp = time.strftime("%Y%m%d-%H%M%S")
    run_dir = output_parent / f"Test_RI_CFU_5FoldEnsemble_Evaluation_{timestamp}"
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
                "ensemble_policy": "mean of best_model-1.pth to best_model-5.pth",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    all_summaries: list[dict[str, object]] = []
    for model_label in selected_models:
        print(f"\nEvaluating {model_label} with 5-fold ensemble...")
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
    plot_model_timing_comparison(
        run_dir / "model_prediction_time_comparison.png",
        all_summaries,
    )
    print(f"\nEvaluation complete: {run_dir}")


if __name__ == "__main__":
    main()
