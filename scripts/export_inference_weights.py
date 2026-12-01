"""Export the five regression checkpoints as verified inference-only weights."""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch

from evaluate_real_test_set_5fold_ensemble_uncertainty_20260812 import (
    DEFAULT_MODEL_ROOT,
    INFERENCE_WEIGHTS_MANIFEST,
    PROJECT_ROOT,
    Tee,
    checkpoint_file_info,
    discover_exported_checkpoints,
    discover_original_checkpoints,
    extract_model_state_dict,
    fold_checkpoint_paths,
    inference_checkpoint_directory,
    inference_source_info,
    resolve_project_path,
    timestamp,
)


def verify_state_dict(original: dict, exported: dict) -> None:
    """Check the tensor bytes and the metadata used by load_state_dict."""
    if not isinstance(exported, dict) or list(original) != list(exported):
        raise ValueError("导出权重的参数名称或顺序与原文件不一致。")
    if getattr(original, "_metadata", None) != getattr(exported, "_metadata", None):
        raise ValueError("导出权重的模型元数据与原文件不一致。")

    for name, tensor in original.items():
        restored = exported[name]
        if (
            not isinstance(tensor, torch.Tensor)
            or not isinstance(restored, torch.Tensor)
            or tensor.dtype != restored.dtype
            or tensor.shape != restored.shape
            or tensor.layout != torch.strided
            or restored.layout != torch.strided
        ):
            raise ValueError(f"参数形状、数据类型或存储类型不匹配：{name}")
        before = tensor.contiguous().reshape(-1).view(torch.uint8)
        after = restored.contiguous().reshape(-1).view(torch.uint8)
        if not torch.equal(before, after):
            raise ValueError(f"参数字节与原文件不一致：{name}")


def export_checkpoint(source: Path, output: Path) -> None:
    checkpoint = torch.load(source, map_location="cpu", weights_only=True)
    state = extract_model_state_dict(checkpoint, source)
    del checkpoint
    if not isinstance(state, dict) or not state:
        raise ValueError(f"原文件缺少有效模型参数：{source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, output)
    exported = torch.load(output, map_location="cpu", weights_only=True)
    verify_state_dict(state, exported)


def export_inference_weights(models_dir: Path) -> None:
    originals = discover_original_checkpoints(models_dir)
    source_info = inference_source_info(originals)
    destination = inference_checkpoint_directory(models_dir, source_info)
    print(f"推理权重目录：{destination}")
    if discover_exported_checkpoints(destination, source_info) is not None:
        print("已存在与当前原权重匹配的五折推理专用文件。")
        return

    outputs = fold_checkpoint_paths(destination)
    original_files = {path.resolve() for path in originals}
    if any(path.resolve() in original_files for path in outputs):
        raise ValueError("导出路径与原始权重重叠。")

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".export-", dir=destination.parent) as staging:
        staging_dir = Path(staging)
        staged_files = fold_checkpoint_paths(staging_dir)
        for original, staged in zip(originals, staged_files):
            print(f"正在导出和校验 {original.parent.name} ...")
            export_checkpoint(original, staged)
            print(
                f"{original.parent.name} 校验通过，"
                f"{original.stat().st_size / 1024**2:.1f} MiB → "
                f"{staged.stat().st_size / 1024**2:.1f} MiB"
            )

        if inference_source_info(originals) != source_info:
            raise RuntimeError("导出期间原始权重发生变化，请重新导出。")

        # The regression script selects the new set once its manifest is published.
        for staged, output in zip(staged_files, outputs):
            output.parent.mkdir(parents=True, exist_ok=True)
            staged.replace(output)
        exported_info = checkpoint_file_info(outputs)
        manifest = staging_dir / INFERENCE_WEIGHTS_MANIFEST
        manifest.write_text(
            json.dumps({"source": source_info, "files": exported_info}, indent=2) + "\n",
            encoding="utf-8",
        )
        manifest.replace(destination / INFERENCE_WEIGHTS_MANIFEST)

    size = sum(info["size"] for info in exported_info)
    print(f"五折推理专用权重已全部发布，合计 {size / 1024**2:.1f} MiB。")


def main() -> None:
    parser = argparse.ArgumentParser(description="导出五折推理专用权重并校验每一个参数。")
    parser.add_argument("--models-dir", type=Path, default=DEFAULT_MODEL_ROOT)
    args = parser.parse_args()

    log_dir = PROJECT_ROOT / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"export_inference_weights_{timestamp()}.txt"
    with log_path.open("w", encoding="utf-8") as log_file:
        with redirect_stdout(Tee(sys.stdout, log_file)), redirect_stderr(Tee(sys.stderr, log_file)):
            print(f"导出日志：{log_path}")
            try:
                export_inference_weights(resolve_project_path(args.models_dir))
            except Exception as error:
                print(f"推理权重导出失败：{error!r}")
                raise


if __name__ == "__main__":
    main()
