"""Train a DenseNet image-to-RI regression model on fixed data splits."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import shutil
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import timm
import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.transforms as transforms
import yaml
from PIL import Image
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset


MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]
SOURCE_FOLDERS = ("negative", "positive")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an image-to-RI regression model.")
    parser.add_argument("--config", type=Path, default=Path("config.yaml"))
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if not isinstance(config, dict):
        raise ValueError(f"Invalid YAML configuration: {path}")
    return config


def set_seed(seed: int) -> int:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    return seed


def build_transform(config: dict, train: bool) -> transforms.Compose:
    steps = [
        transforms.Resize((int(config["resize_h"]), int(config["resize_w"]))),
        transforms.Pad(
            (int(config["pad_left"]), 0, int(config["pad_right"]), 0),
            fill=0,
        ),
        transforms.Resize((int(config["image_size"]), int(config["image_size"]))),
    ]
    if train:
        steps.extend(
            [
                transforms.RandomRotation(degrees=float(config["rotation_degrees"])),
                transforms.RandomAffine(
                    degrees=0,
                    translate=(
                        float(config["translate_x"]),
                        float(config["translate_y"]),
                    ),
                ),
            ]
        )
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=MEAN, std=STD),
        ]
    )
    return transforms.Compose(steps)


class RegressionDataset(Dataset):
    def __init__(self, rows: list[dict[str, str]], root: Path, transform) -> None:
        self.rows = rows
        self.root = root
        self.transform = transform

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int):
        row = self.rows[index]
        image_path = self.root / row["copied_image_path"]
        try:
            with Image.open(image_path) as image:
                image = image.convert("RGB")
        except Exception as error:
            raise RuntimeError(f"Unable to load image {image_path}: {error}") from error
        if self.transform is not None:
            image = self.transform(image)
        target = torch.tensor(float(row["ri"]), dtype=torch.float32)
        return image, target, row["image_id"]


def load_split_rows(root: Path, dataset_dir: str, split_dir: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for source_folder in SOURCE_FOLDERS:
        path = root / dataset_dir / split_dir / source_folder / "metadata.csv"
        if not path.is_file():
            raise FileNotFoundError(f"Missing split metadata: {path}")
        with path.open("r", newline="", encoding="utf-8-sig") as file:
            folder_rows = list(csv.DictReader(file))
        for row in folder_rows:
            required = {"image_id", "renamed_image", "ri", "source_folder"}
            missing = sorted(required - set(row))
            if missing:
                raise ValueError(f"{path} is missing columns: {missing}")
            if row["source_folder"] != source_folder:
                raise ValueError(f"Source folder mismatch in {path}: {row}")
            expected_path = Path(dataset_dir) / split_dir / source_folder / row["renamed_image"]
            row["copied_image_path"] = expected_path.as_posix()
            if not (root / expected_path).is_file():
                raise FileNotFoundError(f"Missing copied image: {root / expected_path}")
            rows.append(row)
    if not rows:
        raise ValueError(f"No rows found for split {split}")
    return rows


def create_model(config: dict, device: torch.device) -> nn.Module:
    model_name = str(config["model_name"])
    kwargs = {
        "pretrained": bool(config["pretrained"]),
        "num_classes": 1,
        "drop_rate": float(config["dropout"]),
    }
    try:
        model = timm.create_model(model_name, **kwargs)
        print(f"Loaded model: {model_name}, pretrained={kwargs['pretrained']}")
    except Exception as error:
        if not kwargs["pretrained"]:
            raise
        print(f"Pretrained weights unavailable: {error}")
        print("Falling back to random initialization.")
        kwargs["pretrained"] = False
        model = timm.create_model(model_name, **kwargs)
    return model.to(device)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    errors = y_pred - y_true
    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors**2)))
    total = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - np.sum(errors**2) / total) if total > 0 else float("nan")
    return {"mae": mae, "rmse": rmse, "r2": r2}


def collect_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    targets, predictions, image_ids, _ = evaluate_predictions(
        model, loader, device, use_amp, criterion=None
    )
    return targets, predictions, image_ids


def evaluate_predictions(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    criterion: nn.Module | None,
) -> tuple[np.ndarray, np.ndarray, list[str], float]:
    model.eval()
    predictions: list[float] = []
    targets: list[float] = []
    image_ids: list[str] = []
    loss_sum = 0.0
    sample_count = 0
    with torch.no_grad():
        for images, batch_targets, batch_ids in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            batch_targets_device = batch_targets.to(
                device, non_blocking=device.type == "cuda"
            )
            with autocast(device.type, enabled=use_amp):
                outputs = model(images).reshape(-1)
                loss = (
                    criterion(outputs, batch_targets_device)
                    if criterion is not None
                    else None
                )
            if loss is not None:
                batch_size = batch_targets_device.shape[0]
                loss_sum += float(loss.item()) * batch_size
                sample_count += batch_size
            predictions.extend(outputs.float().cpu().numpy().tolist())
            targets.extend(batch_targets.numpy().tolist())
            image_ids.extend(batch_ids)
    average_loss = loss_sum / sample_count if sample_count else float("nan")
    return (
        np.asarray(targets, dtype=float),
        np.asarray(predictions, dtype=float),
        image_ids,
        average_loss,
    )


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    scaler: GradScaler,
    device: torch.device,
    use_amp: bool,
) -> float:
    model.train()
    loss_sum = 0.0
    sample_count = 0
    for images, targets, _ in loader:
        images = images.to(device, non_blocking=device.type == "cuda")
        targets = targets.to(device, non_blocking=device.type == "cuda")
        optimizer.zero_grad(set_to_none=True)
        with autocast(device.type, enabled=use_amp):
            outputs = model(images).reshape(-1)
            loss = criterion(outputs, targets)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        batch_size = targets.shape[0]
        loss_sum += float(loss.item()) * batch_size
        sample_count += batch_size
    return loss_sum / sample_count if sample_count else float("nan")


def save_checkpoint(
    path: Path,
    model: nn.Module,
    optimizer: optim.Optimizer,
    scheduler: optim.lr_scheduler.ReduceLROnPlateau,
    epoch: int,
    config: dict,
    seed: int,
    metrics: dict[str, float],
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "config": config,
            "seed": seed,
            "metrics": metrics,
        },
        path,
    )


def auxiliary_roc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, float]:
    labels = (y_true > threshold).astype(int)
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        return np.array([]), np.array([]), float("nan")
    order = np.argsort(-y_score, kind="stable")
    sorted_labels = labels[order]
    sorted_scores = y_score[order]
    distinct = np.r_[np.where(np.diff(sorted_scores))[0], len(sorted_scores) - 1]
    tps = np.cumsum(sorted_labels)[distinct]
    fps = (distinct + 1) - tps
    tpr = np.r_[0.0, tps / positives, 1.0]
    fpr = np.r_[0.0, fps / negatives, 1.0]
    if hasattr(np, "trapezoid"):
        auc = float(np.trapezoid(tpr, fpr))
    else:
        auc = float(np.trapz(tpr, fpr))
    return fpr, tpr, auc


def plot_regression_results(
    output_dir: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    show_metrics_in_title: bool = True,
) -> None:
    metrics = regression_metrics(y_true, y_pred)
    low = float(min(y_true.min(), y_pred.min()))
    high = float(max(y_true.max(), y_pred.max()))
    plt.figure(figsize=(8, 7))
    plt.scatter(y_true, y_pred, s=24, alpha=0.75, edgecolors="none")
    plt.plot([low, high], [low, high], "k--", label="Ideal y=x")
    plt.xlabel("Measured RI")
    plt.ylabel("Predicted RI")
    if show_metrics_in_title:
        plt.title(f"RI regression: MAE={metrics['mae']:.4f}, RMSE={metrics['rmse']:.4f}")
    else:
        plt.title("RI regression")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "ri_regression_scatter.png", dpi=300)
    plt.close()

    residuals = y_pred - y_true
    plt.figure(figsize=(8, 6))
    plt.scatter(y_pred, residuals, s=24, alpha=0.75, edgecolors="none")
    plt.axhline(0.0, color="black", linestyle="--")
    plt.xlabel("Predicted RI")
    plt.ylabel("Residual (predicted - measured)")
    plt.title("RI regression residuals")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "ri_residuals.png", dpi=300)
    plt.close()


def plot_auxiliary_roc(
    output_dir: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    threshold: float,
) -> dict[str, float]:
    fpr, tpr, auc = auxiliary_roc(y_true, y_pred, threshold)
    if len(fpr) == 0:
        return {"threshold": threshold, "auc": float("nan")}
    plt.figure(figsize=(8, 7))
    plt.plot(fpr, tpr, label=f"AUC={auc:.4f}")
    plt.plot([0, 1], [0, 1], "k--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"Auxiliary ROC from RI threshold ({threshold:g})")
    plt.legend()
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(output_dir / "auxiliary_roc_curve.png", dpi=300)
    plt.close()
    return {"threshold": threshold, "auc": auc}


def evaluate_and_save(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    output_dir: Path,
    prefix: str,
) -> tuple[dict[str, float], np.ndarray, np.ndarray]:
    y_true, y_pred, image_ids = collect_predictions(model, loader, device, use_amp)
    metrics = regression_metrics(y_true, y_pred)
    prediction_path = output_dir / f"{prefix}_predictions.csv"
    with prediction_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["image_id", "measured_ri", "predicted_ri", "residual"])
        for image_id, true_value, pred_value in zip(image_ids, y_true, y_pred):
            writer.writerow([image_id, true_value, pred_value, pred_value - true_value])
    return metrics, y_true, y_pred


def main() -> None:
    args = parse_args()
    root = Path(__file__).resolve().parent
    config_path = (root / args.config).resolve() if not args.config.is_absolute() else args.config.resolve()
    config = load_config(config_path)
    if args.model is not None:
        config["model_name"] = args.model
    if args.seed is not None:
        config["seed"] = args.seed
    seed = set_seed(int(config["seed"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and bool(config["amp"])
    run_timestamp = time.strftime("%Y%m%d-%H%M%S")
    model_tag = str(config.get("run_name", config["model_name"])).replace("/", "_").replace("\\", "_")
    results_root = root / str(config["output_dir"])
    output_dir = results_root / f"{model_tag}_{run_timestamp}"
    output_dir.mkdir(parents=True, exist_ok=False)
    shutil.copy2(config_path, output_dir / "config_used.yaml")

    (output_dir / "run_info.json").write_text(
        json.dumps(
            {
                "model_name": config["model_name"],
                "seed": seed,
                "device": str(device),
                "timestamp": run_timestamp,
                "train_split": "dataset/train",
                "valid_split": "dataset/valid",
                "test_split": "dataset/test",
                "roc_role": "auxiliary only; derived from RI threshold",
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    dataset_dir = str(config["dataset_dir"])
    train_rows = load_split_rows(root, dataset_dir, str(config["train_subdir"]))
    valid_rows = load_split_rows(root, dataset_dir, str(config["valid_subdir"]))
    test_rows = load_split_rows(root, dataset_dir, str(config["test_subdir"]))
    train_dataset = RegressionDataset(train_rows, root, build_transform(config, train=True))
    train_eval_dataset = RegressionDataset(train_rows, root, build_transform(config, train=False))
    valid_dataset = RegressionDataset(valid_rows, root, build_transform(config, train=False))
    test_dataset = RegressionDataset(test_rows, root, build_transform(config, train=False))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(config["batch_size_train"]),
        shuffle=True,
        num_workers=int(config["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    train_eval_loader = DataLoader(
        train_eval_dataset,
        batch_size=int(config["batch_size_val"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=int(config["batch_size_val"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
        pin_memory=device.type == "cuda",
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=int(config["batch_size_val"]),
        shuffle=False,
        num_workers=int(config["num_workers"]),
        pin_memory=device.type == "cuda",
    )

    model = create_model(config, device)
    if str(config["loss"]) == "smooth_l1":
        criterion = nn.SmoothL1Loss(beta=float(config["smooth_l1_beta"]))
    elif str(config["loss"]) == "mse":
        criterion = nn.MSELoss()
    else:
        raise ValueError(f"Unsupported regression loss: {config['loss']}")
    optimizer = optim.AdamW(
        model.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=float(config["scheduler_factor"]),
        patience=int(config["scheduler_patience"]),
        min_lr=float(config["min_lr"]),
    )
    scaler = GradScaler("cuda", enabled=use_amp)
    best_val_mae = math.inf
    wait_count = 0
    history: list[dict[str, object]] = []
    last_epoch = 0
    print(f"device: {device}")
    print(f"samples: train={len(train_dataset)}, valid={len(valid_dataset)}, test={len(test_dataset)}")
    print(f"results: {output_dir}")

    for epoch in range(1, int(config["epochs"]) + 1):
        train_loss = train_epoch(
            model, train_loader, criterion, optimizer, scaler, device, use_amp
        )
        train_true, train_pred, _, train_eval_loss = evaluate_predictions(
            model, train_eval_loader, device, use_amp, criterion
        )
        valid_true, valid_pred, _, valid_loss = evaluate_predictions(
            model, valid_loader, device, use_amp, criterion
        )
        train_metrics = regression_metrics(train_true, train_pred)
        valid_metrics = regression_metrics(valid_true, valid_pred)
        scheduler.step(valid_metrics["mae"])
        current_lr = float(optimizer.param_groups[0]["lr"])
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "train_eval_loss": train_eval_loss,
                "train_mae": train_metrics["mae"],
                "train_rmse": train_metrics["rmse"],
                "train_r2": train_metrics["r2"],
                "valid_loss": valid_loss,
                "valid_mae": valid_metrics["mae"],
                "valid_rmse": valid_metrics["rmse"],
                "valid_r2": valid_metrics["r2"],
                "learning_rate": current_lr,
            }
        )
        last_epoch = epoch
        current_metrics = {
            "loss": valid_loss,
            "mae": valid_metrics["mae"],
            "rmse": valid_metrics["rmse"],
            "r2": valid_metrics["r2"],
        }
        save_checkpoint(
            output_dir / "last_model.pth",
            model,
            optimizer,
            scheduler,
            epoch,
            config,
            seed,
            current_metrics,
        )
        if valid_metrics["mae"] < best_val_mae:
            best_val_mae = valid_metrics["mae"]
            wait_count = 0
            save_checkpoint(
                output_dir / "best_model.pth",
                model,
                optimizer,
                scheduler,
                epoch,
                config,
                seed,
                current_metrics,
            )
            marker = " *best*"
        else:
            wait_count += 1
            marker = ""
        print(
            f"Epoch {epoch:03d} | train loss={train_loss:.5f} | "
            f"valid loss={valid_loss:.5f} | valid MAE={valid_metrics['mae']:.5f} | "
            f"valid R2={valid_metrics['r2']:.5f} | lr={current_lr:.3g}{marker}"
        )
        if wait_count >= int(config["patience"]):
            print(f"Early stopping at epoch {epoch}: no valid MAE improvement for {wait_count} epochs")
            break

    with (output_dir / "training_history.csv").open("w", newline="", encoding="utf-8-sig") as file:
        fieldnames = list(history[0].keys()) if history else []
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(history)

    best_checkpoint = torch.load(
        output_dir / "best_model.pth",
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(best_checkpoint["model_state_dict"])
    best_test_metrics, best_test_true, best_test_pred = evaluate_and_save(
        model, test_loader, device, use_amp, output_dir, "best_test"
    )
    plot_regression_results(output_dir, best_test_true, best_test_pred)
    roc_metrics = plot_auxiliary_roc(
        output_dir,
        best_test_true,
        best_test_pred,
        float(config["ri_threshold"]),
    )

    last_checkpoint = torch.load(
        output_dir / "last_model.pth",
        map_location=device,
        weights_only=True,
    )
    model.load_state_dict(last_checkpoint["model_state_dict"])
    last_test_metrics, _, _ = evaluate_and_save(
        model, test_loader, device, use_amp, output_dir, "last_test"
    )
    summary = {
        "epochs_completed": last_epoch,
        "best_epoch": best_checkpoint["epoch"],
        "best_valid_mae": best_checkpoint["metrics"]["mae"],
        "best_test": best_test_metrics,
        "last_test": last_test_metrics,
        "auxiliary_roc": roc_metrics,
        "ri_threshold": float(config["ri_threshold"]),
    }
    (output_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=True),
        encoding="utf-8",
    )
    print(f"completed epochs: {last_epoch}")
    print(f"best test metrics: {best_test_metrics}")
    print(f"results saved to: {output_dir}")


if __name__ == "__main__":
    main()
