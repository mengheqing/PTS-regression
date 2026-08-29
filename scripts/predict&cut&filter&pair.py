"""Use YOLO11n-OBB to detect, crop, pair and decode a four-panel PTS image.

This project version intentionally contains one detector only:

    YOLO11n-OBB -> QRcode/PTS detection -> QR/PTS pairing -> ROI crops

The output ``qr_pts_mapping.csv`` is the hand-off file for the RI regression
script. PTS crops sent to regression use OBB four-corner perspective
correction, local illumination correction, and conservative Lab-lightness
normalization to a median L value of 170, followed by removal of 12 pixels
from each side and resizing back to 200x600. The original rotated rectangle
crop, the pre-normalization crop, and the full-width L=170 crop are also
saved for audit and comparison. A QR decoding failure does not discard a
valid PTS crop; the PTS can still be sent to the RI model and the failure is
recorded in the CSV.

Every run creates a timestamped directory under ``D:\\PTS-regression\\runs``
and writes a text log next to the generated results.
"""

from __future__ import annotations

import argparse
import csv
import json
from itertools import combinations, product
import math
import re
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from ultralytics import YOLO


try:
    from pyzbar.pyzbar import decode as zbar_decode

    PYZBAR_OK = True
except Exception:
    zbar_decode = None
    PYZBAR_OK = False


# The script is stored in D:\\PTS-regression\\scripts.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "models" / "detection" / "yolo11n-obb" / "weights" / "best.pt"
)
DEFAULT_SOURCE_PATH = PROJECT_ROOT / "data" / "raw_images"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "runs" / "inference"

CLS_QR = 0
CLS_PTS = 1
EXPECTED_OBJECTS_PER_CLASS = 4

CONF_TH = 0.6
IMGSZ = 1536
PAIR_METHOD = "pca_order_then_center_distance"
DMAX_RATIO = 0.36
PCA_ORDER_WEIGHT = 0.05
MAX_COST = 1.05
CLASS_SIZES = {
    CLS_QR: (900, 900),
    CLS_PTS: (200, 600),
}
QR_MARGIN_RATIO = 0.22
PTS_ILLUMINATION_SIGMA = 35.0
PTS_TARGET_MEDIAN_L = 170.0
PTS_MAX_LIGHTNESS_GAIN = 2.2
PTS_SIDE_TRIM_PIXELS = 12
# QR candidates are already perspective-cropped from an OBB quadrilateral. Keep
# the common upright path cheap, and reserve rotations/upscaling for a bounded
# fallback so an undecodable false positive cannot stall the whole image.
QR_FALLBACK_ROTATION_ANGLES = (0, 180, 90, 270)
QR_FALLBACK_SCALE_FACTORS = (2.0,)
QR_MAX_FALLBACK_ATTEMPTS = 12
QR_DECODE_TIME_BUDGET_SECONDS = 3.0
SAMPLE_NO_PATTERN = re.compile(
    r"sample\s*no\.?\s*[:#\-_]?\s*(\d+)", flags=re.IGNORECASE
)
IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
    ".webp",
}


class Tee:
    """Write console output to both the terminal and a UTF-8 log file."""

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


def timestamp(compact: bool = False) -> str:
    pattern = "%Y%m%d%H%M%S%f" if compact else "%Y%m%d_%H%M%S_%f"
    return datetime.now().strftime(pattern)


def resolve_project_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Detect QRcode and PTS with the single YOLO11n-OBB model, "
            "then crop, pair and decode them."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE_PATH,
        help="One image or a directory of raw photos.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="YOLO11n-OBB best.pt path.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Parent directory for the timestamped inference result.",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Inference device. auto selects CUDA when available.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=CONF_TH,
        help=f"YOLO confidence threshold. Default: {CONF_TH:g}.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=IMGSZ,
        help=f"YOLO inference image size. Default: {IMGSZ}.",
    )
    parser.add_argument(
        "--save-debug",
        action="store_true",
        help="Save intermediate QR decoding images.",
    )
    return parser.parse_args()


def select_device(requested: str):
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but no CUDA device is available.")
        return 0
    if requested == "cpu":
        return "cpu"
    return 0 if torch.cuda.is_available() else "cpu"


def create_unique_run_dir(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    base = output_root / f"predict_{timestamp()}"
    candidate = base
    suffix = 2
    while candidate.exists():
        candidate = output_root / f"{base.name}_{suffix}"
        suffix += 1
    candidate.mkdir(parents=False)
    return candidate


def discover_source_images(source_path: Path) -> list[Path]:
    source_path = resolve_project_path(source_path)
    if source_path.is_file():
        if source_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image extension: {source_path}")
        return [source_path]
    if not source_path.is_dir():
        raise FileNotFoundError(f"Raw image path does not exist: {source_path}")
    paths = sorted(
        (
            path
            for path in source_path.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda path: path.name.casefold(),
    )
    if not paths:
        raise FileNotFoundError(f"No supported raw images found in: {source_path}")
    return paths


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def norm180(angle_deg: float) -> float:
    angle = angle_deg % 180.0
    return angle if angle >= 0 else angle + 180.0


def long_edge_angle_from_rect(rect) -> float:
    (_, _), (width, height), angle = rect
    return norm180(angle + 90.0 if width > height else angle)


def order_quad_points(points) -> np.ndarray:
    points_array = np.asarray(points, dtype=np.float32)
    point_sum = points_array.sum(axis=1)
    point_diff = np.diff(points_array, axis=1).reshape(-1)
    return np.asarray(
        [
            points_array[np.argmin(point_sum)],
            points_array[np.argmin(point_diff)],
            points_array[np.argmax(point_sum)],
            points_array[np.argmax(point_diff)],
        ],
        dtype=np.float32,
    )


def expand_quad_from_center(quad, ratio: float) -> np.ndarray:
    quad_array = np.asarray(quad, dtype=np.float32)
    center = quad_array.mean(axis=0, keepdims=True)
    return (center + (quad_array - center) * (1.0 + ratio)).astype(np.float32)


def perspective_crop(
    image,
    quad_points,
    out_size: tuple[int, int],
    margin_ratio: float = 0.0,
):
    if quad_points is None or len(quad_points) != 4:
        return None
    ordered_quad = order_quad_points(quad_points)
    if margin_ratio > 1e-6:
        ordered_quad = expand_quad_from_center(ordered_quad, margin_ratio)

    image_height, image_width = image.shape[:2]
    ordered_quad[:, 0] = np.clip(ordered_quad[:, 0], -image_width, 2 * image_width)
    ordered_quad[:, 1] = np.clip(ordered_quad[:, 1], -image_height, 2 * image_height)
    output_width, output_height = out_size
    destination = np.asarray(
        [
            [0, 0],
            [output_width - 1, 0],
            [output_width - 1, output_height - 1],
            [0, output_height - 1],
        ],
        dtype=np.float32,
    )
    transform = cv2.getPerspectiveTransform(ordered_quad, destination)
    return cv2.warpPerspective(
        image,
        transform,
        (output_width, output_height),
        flags=cv2.INTER_CUBIC,
    )


def illumination_correct(image):
    """Reduce smooth shadow variation while preserving the BGR image format."""
    if image is None or image.size == 0:
        return None
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0].astype(np.float32)
    background = cv2.GaussianBlur(
        lightness,
        (0, 0),
        sigmaX=PTS_ILLUMINATION_SIGMA,
        sigmaY=PTS_ILLUMINATION_SIGMA,
    )
    scale = float(np.median(background))
    corrected = lightness / np.maximum(background, 1.0) * scale
    lab[:, :, 0] = np.clip(corrected, 0, 255).astype(np.uint8)
    return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def normalize_median_lightness(
    image,
    target_median=PTS_TARGET_MEDIAN_L,
    max_gain=PTS_MAX_LIGHTNESS_GAIN,
):
    """Normalize Lab L brightness and return diagnostics for audit logging."""
    if image is None or image.size == 0:
        return None, {}
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lightness = lab[:, :, 0].astype(np.float32)
    source_median = float(np.median(lightness))
    gain = float(target_median) / max(source_median, 1.0)
    gain = float(np.clip(gain, 0.70, max_gain))
    lab[:, :, 0] = np.clip(lightness * gain, 0, 255).astype(np.uint8)
    normalized = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    return normalized, {
        "source_median_l": source_median,
        "target_median_l": float(target_median),
        "applied_gain": gain,
    }


def trim_side_edges_fixed(image, pixels=PTS_SIDE_TRIM_PIXELS):
    """Remove a fixed number of pixels from both sides and restore 200x600."""
    if image is None or image.size == 0:
        return None, {}
    height, width = image.shape[:2]
    pixels = int(pixels)
    if pixels < 0 or 2 * pixels >= width - 10:
        raise ValueError(f"Invalid side trim {pixels} for image width {width}")
    inner = image[:, pixels : width - pixels]
    output = cv2.resize(
        inner,
        CLASS_SIZES[CLS_PTS],
        interpolation=cv2.INTER_CUBIC,
    )
    return output, {
        "trim_left_px": pixels,
        "trim_right_px": pixels,
        "trim_top_px": 0,
        "trim_bottom_px": 0,
    }


def crop_by_rect_rotated(image, rect):
    (center_x, center_y), (width, height), angle = rect
    if width > height:
        width, height = height, width
        angle += 90.0
    rotation_matrix = cv2.getRotationMatrix2D((center_x, center_y), angle, 1.0)
    rotated = cv2.warpAffine(
        image,
        rotation_matrix,
        (image.shape[1], image.shape[0]),
        flags=cv2.INTER_CUBIC,
    )
    x1 = max(0, int(center_x - width / 2))
    y1 = max(0, int(center_y - height / 2))
    x2 = min(image.shape[1], int(center_x + width / 2))
    y2 = min(image.shape[0], int(center_y + height / 2))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = rotated[y1:y2, x1:x2]
    return crop if crop is not None and crop.size else None


def sanitize_filename(value: str, max_len: int = 80) -> str:
    value = re.sub(r'[\\/:*?"<>|]', "_", str(value).strip())
    value = re.sub(r"\s+", " ", value.replace("\n", " ").replace("\r", " "))
    return value[:max_len] if value[:max_len] else "EMPTY"


def decode_qr_opencv(image) -> str:
    detector = cv2.QRCodeDetector()
    try:
        text, _, _ = detector.detectAndDecode(image)
        if text and text.strip():
            return text.strip()
    except Exception:
        pass
    try:
        result = detector.detectAndDecodeMulti(image)
        if isinstance(result, tuple) and len(result) >= 2:
            detected, texts = result[0], result[1]
            if detected and texts is not None:
                for text in texts:
                    if text and text.strip():
                        return text.strip()
    except Exception:
        pass
    curved_decoder = getattr(detector, "detectAndDecodeCurved", None)
    if callable(curved_decoder):
        try:
            text, _, _ = curved_decoder(image)
            if text and text.strip():
                return text.strip()
        except Exception:
            pass
    return ""


def decode_qr_opencv_basic(image) -> str:
    """Run only the common OpenCV QR decoder for the fast path."""
    detector = cv2.QRCodeDetector()
    try:
        text, _, _ = detector.detectAndDecode(image)
        if text and text.strip():
            return text.strip()
    except Exception:
        pass
    return ""


def decode_qr_pyzbar(image) -> str:
    if not PYZBAR_OK or zbar_decode is None:
        return ""
    try:
        for decoded in zbar_decode(image):
            text = decoded.data.decode("utf-8", errors="ignore").strip()
            if text:
                return text
    except Exception:
        pass
    return ""


def rotate_qr_image(image, angle: int):
    if angle == 0:
        return image
    if angle == 90:
        return cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    if angle == 180:
        return cv2.rotate(image, cv2.ROTATE_180)
    if angle == 270:
        return cv2.rotate(image, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"Unsupported QR rotation angle: {angle}")


def decode_qr_robust(
    qr_image,
    debug_dir: Path | None = None,
    debug_prefix: str = "",
    save_debug: bool = False,
    time_budget_seconds: float = QR_DECODE_TIME_BUDGET_SECONDS,
) -> tuple[str, str]:
    """Decode a QR candidate with a fast path and bounded fallback.

    The previous implementation constructed 60 image/rotation/scale attempts
    for every candidate and called several decoders for each attempt.  That is
    expensive when YOLO produces a false-positive QR candidate that can never
    decode.  This implementation first tries the small set that decodes the
    normal OBB crop, then performs at most ``QR_MAX_FALLBACK_ATTEMPTS`` more
    attempts and stops when the per-candidate time budget is reached.
    """
    if qr_image is None or qr_image.size == 0:
        return "", "empty_image"

    start_time = time.perf_counter()
    try:
        time_budget_seconds = max(float(time_budget_seconds), 0.1)
    except (TypeError, ValueError):
        time_budget_seconds = QR_DECODE_TIME_BUDGET_SECONDS

    def budget_exceeded() -> bool:
        return time.perf_counter() - start_time >= time_budget_seconds

    def try_decode(name: str, image, use_full_opencv: bool = False):
        if budget_exceeded():
            return "", "decode_timeout", True
        image_bgr = (
            image if len(image.shape) == 3 else cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        )
        decoders = (
            ("pyzbar", decode_qr_pyzbar),
            (
                "opencv",
                decode_qr_opencv if use_full_opencv else decode_qr_opencv_basic,
            ),
        )
        for decoder_name, decoder in decoders:
            if budget_exceeded():
                return "", "decode_timeout", True
            text = decoder(image_bgr)
            if text:
                return text, f"{decoder_name}_{name}", False
        if save_debug and debug_dir is not None:
            debug_dir.mkdir(parents=True, exist_ok=True)
            debug_path = debug_dir / f"{debug_prefix}_{name}.png"
            cv2.imwrite(str(debug_path), image)
        return "", "", False

    gray = cv2.cvtColor(qr_image, cv2.COLOR_BGR2GRAY)
    _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    # These variants cover the normal cases observed in the current camera
    # images.  They avoid rotation, CLAHE, adaptive thresholding and upscaling
    # unless the fast path fails.
    fast_variants = [
        ("orig", qr_image),
        ("gray", gray),
        ("otsu", otsu),
    ]

    for name, image in fast_variants:
        text, method, timed_out = try_decode(name, image)
        if text:
            return text, method
        if timed_out:
            return "", method

    # Bounded fallback: use a small number of enhancement/rotation variants,
    # followed by a single 2x upscale.  There is intentionally no 3x upscale.
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    adaptive = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        5,
    )
    fallback_specs = [
        ("clahe", clahe, QR_FALLBACK_ROTATION_ANGLES),
        ("adp", adaptive, QR_FALLBACK_ROTATION_ANGLES),
    ]
    for scale in QR_FALLBACK_SCALE_FACTORS:
        fallback_specs.append(
            (
                f"gray_x{scale:g}",
                cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC),
                (0, 180),
            )
        )

    fallback_attempts = 0
    for base_name, base_image, angles in fallback_specs:
        for angle in angles:
            if fallback_attempts >= QR_MAX_FALLBACK_ATTEMPTS:
                return "", "decode_attempt_limit"
            if budget_exceeded():
                return "", "decode_timeout"
            fallback_attempts += 1
            name = f"{base_name}_rot{angle}"
            rotated = rotate_qr_image(base_image, angle)
            # The full OpenCV fallback is retained only in this bounded phase.
            text, method, timed_out = try_decode(name, rotated, use_full_opencv=True)
            if text:
                return text, method
            if timed_out:
                return "", method
    return "", "decode_failed"


def extract_sample_no(text: str) -> int | None:
    """Extract Sample No. from decoded QR text when the format is recognizable."""
    match = SAMPLE_NO_PATTERN.search(str(text or ""))
    if not match:
        return None
    try:
        return int(match.group(1))
    except (TypeError, ValueError):
        return None


def decode_qr_candidates(
    image,
    qr_list: list[dict],
    image_name: str,
    candidate_dir: Path,
    debug_dir: Path | None = None,
    save_debug: bool = False,
) -> list[dict]:
    """Decode every QR candidate before QR-PTS pairing for candidate filtering."""
    candidate_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for candidate in qr_list:
        record = dict(candidate)
        qr_crop = perspective_crop(
            image,
            candidate["quad"],
            CLASS_SIZES[CLS_QR],
            margin_ratio=QR_MARGIN_RATIO,
        )
        decode_start = time.perf_counter()
        qr_text, decode_method = decode_qr_robust(
            qr_crop,
            debug_dir=debug_dir if save_debug else None,
            debug_prefix=f"{image_name}_candidate_qrIdx{candidate['idx']}",
            save_debug=save_debug,
        )
        record["decode_seconds"] = round(time.perf_counter() - decode_start, 4)
        record["sample_no"] = extract_sample_no(qr_text)
        print(
            f"QR candidate idx={candidate['idx']}: "
            f"method={decode_method}, "
            f"seconds={record['decode_seconds']:.4f}, "
            f"sample_no={record['sample_no'] or ''}"
        )
        record["qr_crop"] = qr_crop
        record["qr_text"] = qr_text
        record["decode_method"] = decode_method
        record["candidate_file"] = ""
        if qr_crop is not None and qr_crop.size:
            safe_text = sanitize_filename(qr_text or "DECODE_FAIL", max_len=40)
            candidate_file = (
                f"{image_name}_QR_candidate_idx{candidate['idx']}_"
                f"{safe_text}.jpg"
            )
            candidate_path = candidate_dir / candidate_file
            if not cv2.imwrite(str(candidate_path), qr_crop):
                raise IOError(f"Failed to save QR candidate crop: {candidate_path}")
            record["candidate_file"] = candidate_file
        records.append(record)
    return records


def common_pca_axis(qr_list: list[dict], pts_list: list[dict]) -> np.ndarray:
    centers = np.asarray(
        [item["center"] for item in qr_list + pts_list], dtype=np.float32
    )
    if len(centers) < 2:
        return np.asarray([1.0, 0.0], dtype=np.float32)
    centered = centers - centers.mean(axis=0, keepdims=True)
    covariance = np.cov(centered, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    axis = eigenvectors[:, int(np.argmax(eigenvalues))].astype(np.float32)
    norm = float(np.linalg.norm(axis))
    return axis / norm if norm >= 1e-6 else np.asarray([1.0, 0.0], dtype=np.float32)


def pca_order_indices(items: list[dict], axis: np.ndarray) -> list[int]:
    projections = [
        (float(np.dot(np.asarray(item["center"], dtype=np.float32), axis)), index)
        for index, item in enumerate(items)
    ]
    return [
        index
        for _, index in sorted(projections, key=lambda value: (value[0], value[1]))
    ]


def pair_qr_pts(
    qr_list: list[dict],
    pts_list: list[dict],
    dmax_ratio: float = DMAX_RATIO,
    pca_order_weight: float = PCA_ORDER_WEIGHT,
    max_cost: float = MAX_COST,
) -> list[tuple[int, int, float]]:
    """Match the four QR and four PTS detections using PCA order and distance."""
    if (
        len(qr_list) != EXPECTED_OBJECTS_PER_CLASS
        or len(pts_list) != EXPECTED_OBJECTS_PER_CLASS
    ):
        return []

    all_centers = np.asarray(
        [item["center"] for item in qr_list + pts_list], dtype=np.float32
    )
    diagonal = float(
        np.linalg.norm(all_centers.max(axis=0) - all_centers.min(axis=0))
    ) + 1e-6
    dmax = dmax_ratio * diagonal
    axis = common_pca_axis(qr_list, pts_list)
    qr_order = pca_order_indices(qr_list, axis)
    pts_order = pca_order_indices(pts_list, axis)
    qr_rank = {index: rank for rank, index in enumerate(qr_order)}
    pts_rank = {index: rank for rank, index in enumerate(pts_order)}

    big = 1e6
    cost_matrix = np.full((len(qr_list), len(pts_list)), big, dtype=np.float32)
    for qr_index, qr in enumerate(qr_list):
        for pts_index, pts in enumerate(pts_list):
            distance = math.hypot(
                qr["center"][0] - pts["center"][0],
                qr["center"][1] - pts["center"][1],
            )
            if distance > dmax:
                continue
            distance_norm = distance / dmax
            rank_norm = abs(qr_rank[qr_index] - pts_rank[pts_index]) / 3.0
            cost_matrix[qr_index, pts_index] = (
                distance_norm + pca_order_weight * rank_norm
            )

    rows, columns = linear_sum_assignment(cost_matrix)
    return [
        (row, column, float(cost_matrix[row, column]))
        for row, column in zip(rows, columns)
        if cost_matrix[row, column] < big and cost_matrix[row, column] <= max_cost
    ]


def linear_layout_score(items: list[dict]) -> float:
    """Score how close item centers are to a four-point evenly spaced line."""
    if len(items) < 2:
        return float("inf")
    centers = np.asarray([item["center"] for item in items], dtype=np.float32)
    axis = common_pca_axis([], items)
    projections = centers @ axis
    ordered = np.sort(projections)
    gaps = np.diff(ordered)
    if len(gaps) == 0 or float(np.min(gaps)) <= 1e-6:
        return float("inf")
    mean_gap = float(np.mean(gaps))
    gap_cv = float(np.std(gaps) / max(mean_gap, 1e-6))
    centroid = centers.mean(axis=0)
    residuals = centers - centroid - np.outer(centers @ axis - centroid @ axis, axis)
    span = float(ordered[-1] - ordered[0])
    residual_score = float(np.mean(np.linalg.norm(residuals, axis=1))) / max(span, 1e-6)
    return gap_cv + residual_score


def select_qr_candidates(qr_records: list[dict]) -> tuple[list[dict], str]:
    """Keep four QR candidates, using decoded Sample No. when QR is over-detected."""
    for record in qr_records:
        record["_selection_selected"] = False
        record["_selection_reason"] = ""
        record["_selection_score"] = ""

    if len(qr_records) < EXPECTED_OBJECTS_PER_CLASS:
        for record in qr_records:
            record["_selection_reason"] = "qr_count_below_expected"
        return [], "qr_count_below_expected"

    if len(qr_records) == EXPECTED_OBJECTS_PER_CLASS:
        for record in qr_records:
            record["_selection_selected"] = True
            record["_selection_reason"] = "exact_qr_count"
        return list(qr_records), "exact_qr_count"

    grouped = {
        sample_no: [
            record
            for record in qr_records
            if record.get("sample_no") == sample_no
        ]
        for sample_no in range(1, EXPECTED_OBJECTS_PER_CLASS + 1)
    }
    missing = [sample_no for sample_no, records in grouped.items() if not records]
    if missing:
        for record in qr_records:
            record["_selection_reason"] = (
                "missing_sample_no_" + ",".join(str(value) for value in missing)
            )
        return [], "qr_extra_without_complete_sample_set"

    scored = []
    for combo in product(*(grouped[sample_no] for sample_no in grouped)):
        combo_list = list(combo)
        layout_score = linear_layout_score(combo_list)
        if not math.isfinite(layout_score):
            continue
        mean_conf = float(np.mean([item["conf"] for item in combo_list]))
        score = layout_score + 0.10 * (1.0 - mean_conf)
        scored.append((score, combo_list))

    if not scored:
        for record in qr_records:
            record["_selection_reason"] = "qr_sample_layout_ambiguous"
        return [], "qr_sample_layout_ambiguous"

    best_score, best_combo = min(scored, key=lambda item: item[0])
    selected_ids = {id(record) for record in best_combo}
    for record in qr_records:
        record["_selection_selected"] = id(record) in selected_ids
        record["_selection_score"] = f"{best_score:.6f}"
        if record["_selection_selected"]:
            record["_selection_reason"] = "selected_unique_sample_no_and_layout"
        elif record.get("sample_no") in grouped:
            record["_selection_reason"] = "duplicate_sample_no_or_layout_rejected"
        else:
            record["_selection_reason"] = "sample_no_not_in_1_to_4"
    return best_combo, "selected_unique_sample_no_and_layout"


def select_pts_candidates(
    pts_list: list[dict], qr_list: list[dict]
) -> tuple[list[dict], str]:
    """Keep four PTS candidates using line uniformity and QR-PTS pairing cost."""
    for record in pts_list:
        record["_selection_selected"] = False
        record["_selection_reason"] = ""
        record["_selection_score"] = ""

    if len(pts_list) < EXPECTED_OBJECTS_PER_CLASS:
        for record in pts_list:
            record["_selection_reason"] = "pts_count_below_expected"
        return [], "pts_count_below_expected"

    if len(pts_list) == EXPECTED_OBJECTS_PER_CLASS:
        for record in pts_list:
            record["_selection_selected"] = True
            record["_selection_reason"] = "exact_pts_count"
        return list(pts_list), "exact_pts_count"

    scored = []
    for combo in combinations(pts_list, EXPECTED_OBJECTS_PER_CLASS):
        combo_list = list(combo)
        layout_score = linear_layout_score(combo_list)
        if not math.isfinite(layout_score):
            continue
        pairs = pair_qr_pts(qr_list, combo_list)
        if len(pairs) != EXPECTED_OBJECTS_PER_CLASS:
            continue
        pair_cost = float(np.mean([pair[2] for pair in pairs]))
        mean_conf = float(np.mean([item["conf"] for item in combo_list]))
        score = layout_score + pair_cost + 0.10 * (1.0 - mean_conf)
        scored.append((score, combo_list))

    if not scored:
        for record in pts_list:
            record["_selection_reason"] = "pts_layout_or_pairing_ambiguous"
        return [], "pts_layout_or_pairing_ambiguous"

    best_score, best_combo = min(scored, key=lambda item: item[0])
    selected_ids = {id(record) for record in best_combo}
    for record in pts_list:
        record["_selection_selected"] = id(record) in selected_ids
        record["_selection_score"] = f"{best_score:.6f}"
        record["_selection_reason"] = (
            "selected_uniform_pts_with_pairing_cost"
            if record["_selection_selected"]
            else "extra_pts_rejected_by_uniformity_or_pairing"
        )
    return best_combo, "selected_uniform_pts_with_pairing_cost"


def build_candidate_audit_rows(
    image_name: str,
    qr_records: list[dict],
    pts_records: list[dict],
    qr_status: str,
    pts_status: str,
) -> list[dict]:
    rows = []
    for stage, records, status in (
        ("qr", qr_records, qr_status),
        ("pts", pts_records, pts_status),
    ):
        for record in records:
            sample_no = record.get("sample_no")
            rows.append(
                {
                    "image": image_name,
                    "stage": stage,
                    "obb_idx": record.get("idx", ""),
                    "class_id": record.get("cls_id", ""),
                    "confidence": f"{float(record.get('conf', 0.0)):.6f}",
                    "center_x": f"{float(record.get('center', ('', ''))[0]):.3f}",
                    "center_y": f"{float(record.get('center', ('', ''))[1]):.3f}",
                    "sample_no": "" if sample_no is None else sample_no,
                    "qr_text": record.get("qr_text", ""),
                    "decode_method": record.get("decode_method", ""),
                    "decode_seconds": f"{float(record.get('decode_seconds', 0.0)):.4f}",
                    "candidate_file": record.get("candidate_file", ""),
                    "selected": bool(record.get("_selection_selected", False)),
                    "selection_reason": record.get("_selection_reason", ""),
                    "selection_score": record.get("_selection_score", ""),
                    "selection_status": status,
                }
            )
    return rows


def get_internal_inference_time(results) -> tuple[float | None, int]:
    values = []
    for result in results or []:
        speed = getattr(result, "speed", None)
        if not isinstance(speed, dict):
            continue
        try:
            value = float(speed.get("inference"))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value >= 0:
            values.append(value)
    if not values:
        return None, 0
    return round(sum(values) / 1000.0, 4), len(values)


def run_pipeline(
    source_path: Path,
    model_path: Path,
    run_dir: Path,
    device,
    conf: float,
    imgsz: int,
    save_debug: bool,
) -> dict:
    source_path = resolve_project_path(source_path)
    model_path = resolve_project_path(model_path)
    run_model_dir = run_dir / "yolo11n-obb"
    run_model_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_model_dir / f"predict_yolo11n_obb_{timestamp()}.txt"
    source_images = discover_source_images(source_path)
    mapping_rows = []
    candidate_selection_rows = []
    image_summary_rows = []
    start = time.perf_counter()

    with log_path.open("w", encoding="utf-8") as log_file:
        stdout_tee = Tee(sys.stdout, log_file)
        stderr_tee = Tee(sys.stderr, log_file)
        with redirect_stdout(stdout_tee), redirect_stderr(stderr_tee):
            print("========== YOLO11n-OBB 检测、裁剪、配对开始 ==========")
            print(f"模型权重：{model_path}")
            print(f"原始照片：{source_path}")
            print(f"照片数量：{len(source_images)}")
            print(f"设备：{device}")
            print(f"conf={conf}, imgsz={imgsz}")
            print(f"pyzbar 可用：{PYZBAR_OK}")
            if not model_path.is_file():
                raise FileNotFoundError(f"YOLO model file does not exist: {model_path}")

            model = None
            try:
                model = YOLO(str(model_path))
                results = model.predict(
                    source=str(source_path),
                    conf=conf,
                    imgsz=imgsz,
                    device=device,
                    batch=1,
                    show=False,
                    save=True,
                    save_txt=True,
                    save_conf=True,
                    project=str(run_model_dir),
                    name="predict",
                    exist_ok=True,
                    verbose=True,
                )
                inference_seconds, timed_images = get_internal_inference_time(results)
                prediction_dir = (
                    Path(results[0].save_dir)
                    if results
                    else run_model_dir / "predict"
                )
                prediction_dir.mkdir(parents=True, exist_ok=True)
                roi_dir = run_model_dir / "roi_results"
                roi_dir.mkdir(parents=True, exist_ok=True)
                debug_dir = roi_dir / "debug_decode"
                qr_candidate_dir = roi_dir / "qr_candidates"

                counters = {
                    "images_with_detections": 0,
                    "images_with_pairs": 0,
                    "pairs": 0,
                    "qr_crops": 0,
                    "pts_crops": 0,
                    "decoded_qr": 0,
                    "decode_failures": 0,
                }

                for result in results:
                    image_path = Path(result.path)
                    image_name = image_path.stem
                    row = {
                        "image": image_name,
                        "image_file": str(image_path),
                        "status": "",
                        "count_issue": "",
                        "match_method": PAIR_METHOD,
                        "qr_detections": 0,
                        "pts_detections": 0,
                        "qr_selected": 0,
                        "pts_selected": 0,
                        "selection_status": "",
                        "matched_pairs": 0,
                        "qr_crops": 0,
                        "pts_crops": 0,
                        "decoded_qr": 0,
                        "decode_failures": 0,
                    }
                    image = getattr(result, "orig_img", None)
                    if image is None:
                        row["status"] = "image_unavailable"
                        row["count_issue"] = "result_orig_img_missing"
                        image_summary_rows.append(row)
                        continue
                    image = image.copy()
                    if result.obb is None or len(result.obb) == 0:
                        row["status"] = "no_detection"
                        row["count_issue"] = "no_detection"
                        image_summary_rows.append(row)
                        print(f"⚠️ {image_name}: 未检测到目标")
                        continue

                    counters["images_with_detections"] += 1
                    obb_infos = []
                    for obb_index, obb in enumerate(result.obb):
                        class_id = int(obb.cls[0].item())
                        if class_id not in (CLS_QR, CLS_PTS):
                            continue
                        quad = (
                            obb.xyxyxyxy[0]
                            .cpu()
                            .numpy()
                            .reshape(4, 2)
                            .astype(np.float32)
                        )
                        rect = cv2.minAreaRect(quad)
                        obb_infos.append(
                            {
                                "idx": obb_index,
                                "cls_id": class_id,
                                "conf": float(obb.conf[0].item()),
                                "quad": quad,
                                "rect": rect,
                                "center": rect[0],
                                "theta": long_edge_angle_from_rect(rect),
                            }
                        )

                    qr_raw_list = [
                        item for item in obb_infos if item["cls_id"] == CLS_QR
                    ]
                    pts_raw_list = [
                        item for item in obb_infos if item["cls_id"] == CLS_PTS
                    ]
                    row["qr_detections"] = len(qr_raw_list)
                    row["pts_detections"] = len(pts_raw_list)

                    count_issues = []
                    for label, count in (
                        ("qr", len(qr_raw_list)),
                        ("pts", len(pts_raw_list)),
                    ):
                        if count < EXPECTED_OBJECTS_PER_CLASS:
                            count_issues.append(
                                f"{label}_missing_{EXPECTED_OBJECTS_PER_CLASS - count}"
                            )
                        elif count > EXPECTED_OBJECTS_PER_CLASS:
                            count_issues.append(
                                f"{label}_extra_{count - EXPECTED_OBJECTS_PER_CLASS}"
                            )

                    if (
                        len(qr_raw_list) < EXPECTED_OBJECTS_PER_CLASS
                        or len(pts_raw_list) < EXPECTED_OBJECTS_PER_CLASS
                    ):
                        qr_audit_records = [dict(item) for item in qr_raw_list]
                        pts_audit_records = [dict(item) for item in pts_raw_list]
                        for record in qr_audit_records:
                            record["_selection_reason"] = "qr_count_below_expected"
                        for record in pts_audit_records:
                            record["_selection_reason"] = "pts_count_below_expected"
                        candidate_selection_rows.extend(
                            build_candidate_audit_rows(
                                image_name,
                                qr_audit_records,
                                pts_audit_records,
                                "qr_count_below_expected",
                                "pts_count_below_expected",
                            )
                        )
                        issues = []
                        row["status"] = "incomplete_detection"
                        row["count_issue"] = ";".join(count_issues)
                        row["selection_status"] = (
                            "qr_count_below_expected;pts_count_below_expected"
                        )
                        image_summary_rows.append(row)
                        print(
                            f"⚠️ {image_name}: QR={len(qr_raw_list)}, "
                            f"PTS={len(pts_raw_list)}，数量不足4，不进入配对"
                        )
                        continue

                    qr_records = decode_qr_candidates(
                        image,
                        qr_raw_list,
                        image_name,
                        qr_candidate_dir,
                        debug_dir=debug_dir if save_debug else None,
                        save_debug=save_debug,
                    )
                    qr_list, qr_selection_status = select_qr_candidates(qr_records)
                    pts_list, pts_selection_status = select_pts_candidates(
                        pts_raw_list, qr_list
                    )
                    row["qr_selected"] = len(qr_list)
                    row["pts_selected"] = len(pts_list)
                    row["selection_status"] = (
                        f"{qr_selection_status};{pts_selection_status}"
                    )
                    candidate_selection_rows.extend(
                        build_candidate_audit_rows(
                            image_name,
                            qr_records,
                            pts_raw_list,
                            qr_selection_status,
                            pts_selection_status,
                        )
                    )
                    if (
                        len(qr_list) != EXPECTED_OBJECTS_PER_CLASS
                        or len(pts_list) != EXPECTED_OBJECTS_PER_CLASS
                    ):
                        row["status"] = "ambiguous_selection"
                        row["count_issue"] = ";".join(
                            count_issues
                            + [qr_selection_status, pts_selection_status]
                        )
                        image_summary_rows.append(row)
                        print(
                            f"⚠️ {image_name}: 候选筛选失败，"
                            f"QR={len(qr_raw_list)}→{len(qr_list)}，"
                            f"PTS={len(pts_raw_list)}→{len(pts_list)}，不进入配对"
                        )
                        continue

                    if count_issues:
                        print(
                            f"ℹ️ {image_name}: 候选筛选，"
                            f"QR={len(qr_raw_list)}→{len(qr_list)}，"
                            f"PTS={len(pts_raw_list)}→{len(pts_list)}，"
                            "继续配对"
                        )

                    pairs = pair_qr_pts(qr_list, pts_list)
                    if not pairs:
                        row["status"] = "no_valid_pair"
                        row["count_issue"] = "count_ok_but_pair_failed"
                        image_summary_rows.append(row)
                        print(f"⚠️ {image_name}: 未得到有效 QR/PTS 配对")
                        continue

                    counters["images_with_pairs"] += 1
                    counters["pairs"] += len(pairs)
                    row["matched_pairs"] = len(pairs)
                    for pair_id, (qr_index, pts_index, cost) in enumerate(pairs, start=1):
                        qr = qr_list[qr_index]
                        pts = pts_list[pts_index]
                        qr_crop = qr.get("qr_crop")
                        pts_crop = crop_by_rect_rotated(image, pts["rect"])
                        pts_perspective = perspective_crop(
                            image,
                            pts["quad"],
                            CLASS_SIZES[CLS_PTS],
                            margin_ratio=0.0,
                        )
                        if (
                            qr_crop is None
                            or qr_crop.size == 0
                            or pts_crop is None
                            or pts_perspective is None
                            or pts_perspective.size == 0
                        ):
                            print(f"⚠️ {image_name} pair={pair_id}: ROI 裁剪失败")
                            continue
                        pts_raw_final = cv2.resize(
                            pts_crop,
                            CLASS_SIZES[CLS_PTS],
                            interpolation=cv2.INTER_CUBIC,
                        )
                        pts_combo = illumination_correct(pts_perspective)
                        if pts_combo is None or pts_combo.size == 0:
                            print(f"⚠️ {image_name} pair={pair_id}: 光照校正失败")
                            continue
                        pts_l170, pts_normalize_info = normalize_median_lightness(
                            pts_combo
                        )
                        if pts_l170 is None or pts_l170.size == 0:
                            print(f"⚠️ {image_name} pair={pair_id}: 亮度归一化失败")
                            continue
                        pts_final, pts_side_trim_info = trim_side_edges_fixed(pts_l170)
                        if pts_final is None or pts_final.size == 0:
                            print(f"⚠️ {image_name} pair={pair_id}: 左右边缘裁剪失败")
                            continue
                        qr_text = qr.get("qr_text", "")
                        decode_method = qr.get("decode_method", "")
                        if qr_text:
                            counters["decoded_qr"] += 1
                            row["decoded_qr"] += 1
                        else:
                            counters["decode_failures"] += 1
                            row["decode_failures"] += 1
                            qr_text = "DECODE_FAIL"

                        safe_text = sanitize_filename(qr_text, max_len=60)
                        qr_file = (
                            f"{image_name}_pair{pair_id}_QR_idx{qr['idx']}_{safe_text}.jpg"
                        )
                        pts_file = f"{image_name}_pair{pair_id}_PTS_QRcode_{safe_text}.jpg"
                        pts_combo_file = (
                            f"{image_name}_pair{pair_id}_PTS_combo_QRcode_{safe_text}.jpg"
                        )
                        pts_l170_file = (
                            f"{image_name}_pair{pair_id}_PTS_l170_full_QRcode_{safe_text}.jpg"
                        )
                        pts_raw_file = (
                            f"{image_name}_pair{pair_id}_PTS_raw_QRcode_{safe_text}.jpg"
                        )
                        qr_path = roi_dir / qr_file
                        pts_path = roi_dir / pts_file
                        pts_combo_path = roi_dir / pts_combo_file
                        pts_l170_path = roi_dir / pts_l170_file
                        pts_raw_path = roi_dir / pts_raw_file
                        if not cv2.imwrite(str(qr_path), qr_crop):
                            raise IOError(f"Failed to save QR crop: {qr_path}")
                        if not cv2.imwrite(str(pts_path), pts_final):
                            raise IOError(f"Failed to save PTS crop: {pts_path}")
                        if not cv2.imwrite(str(pts_combo_path), pts_combo):
                            raise IOError(
                                f"Failed to save pre-normalization PTS crop: {pts_combo_path}"
                            )
                        if not cv2.imwrite(str(pts_l170_path), pts_l170):
                            raise IOError(
                                f"Failed to save full-width L=170 PTS crop: {pts_l170_path}"
                            )
                        if not cv2.imwrite(str(pts_raw_path), pts_raw_final):
                            raise IOError(f"Failed to save raw PTS crop: {pts_raw_path}")

                        counters["qr_crops"] += 1
                        counters["pts_crops"] += 1
                        row["qr_crops"] += 1
                        row["pts_crops"] += 1
                        mapping_rows.append(
                            {
                                "image": image_name,
                                "pair_id": pair_id,
                                "qr_obb_idx": qr["idx"],
                                "pts_obb_idx": pts["idx"],
                                "match_cost": f"{cost:.6f}",
                                "match_method": PAIR_METHOD,
                                "qr_conf": f"{qr['conf']:.6f}",
                                "pts_conf": f"{pts['conf']:.6f}",
                                "qr_text": qr_text,
                                "decode_method": decode_method,
                                "qr_file": qr_file,
                                "pts_file": pts_file,
                                "pts_combo_file": pts_combo_file,
                                "pts_l170_file": pts_l170_file,
                                "pts_raw_file": pts_raw_file,
                                "pts_preprocess": (
                                    "perspective_plus_illumination_plus_median_l_170_plus_side_trim_12px"
                                ),
                                "pts_source_median_l": (
                                    f"{pts_normalize_info['source_median_l']:.6f}"
                                ),
                                "pts_target_median_l": (
                                    f"{pts_normalize_info['target_median_l']:.6f}"
                                ),
                                "pts_brightness_gain": (
                                    f"{pts_normalize_info['applied_gain']:.6f}"
                                ),
                                "pts_side_trim_px": (
                                    f"{pts_side_trim_info['trim_left_px']}"
                                ),
                            }
                        )
                        print(
                            f"✅ {image_name} pair={pair_id}: QR idx={qr['idx']} <-> "
                            f"PTS idx={pts['idx']}, cost={cost:.3f}, "
                            "qr_text="
                            f"{qr_text}, "
                            "pts_preprocess=perspective_plus_illumination_plus_median_l_170_plus_side_trim_12px"
                        )

                    row["status"] = "processed" if row["pts_crops"] else "crop_failed"
                    image_summary_rows.append(row)

                mapping_csv = roi_dir / "qr_pts_mapping.csv"
                write_csv(
                    mapping_csv,
                    [
                        "image",
                        "pair_id",
                        "qr_obb_idx",
                        "pts_obb_idx",
                        "match_cost",
                        "match_method",
                        "qr_conf",
                        "pts_conf",
                        "qr_text",
                        "decode_method",
                        "qr_file",
                        "pts_file",
                        "pts_combo_file",
                        "pts_l170_file",
                        "pts_raw_file",
                        "pts_preprocess",
                        "pts_source_median_l",
                        "pts_target_median_l",
                        "pts_brightness_gain",
                        "pts_side_trim_px",
                    ],
                    mapping_rows,
                )
                candidate_selection_csv = roi_dir / "candidate_selection.csv"
                write_csv(
                    candidate_selection_csv,
                    [
                        "image",
                        "stage",
                        "obb_idx",
                        "class_id",
                        "confidence",
                        "center_x",
                        "center_y",
                        "sample_no",
                        "qr_text",
                        "decode_method",
                        "decode_seconds",
                        "candidate_file",
                        "selected",
                        "selection_reason",
                        "selection_score",
                        "selection_status",
                    ],
                    candidate_selection_rows,
                )
                image_summary_csv = roi_dir / "image_detection_summary.csv"
                write_csv(
                    image_summary_csv,
                    [
                        "image",
                        "image_file",
                        "status",
                        "count_issue",
                        "match_method",
                        "qr_detections",
                        "pts_detections",
                        "qr_selected",
                        "pts_selected",
                        "selection_status",
                        "matched_pairs",
                        "qr_crops",
                        "pts_crops",
                        "decoded_qr",
                        "decode_failures",
                    ],
                    image_summary_rows,
                )
                elapsed = round(time.perf_counter() - start, 2)
                summary = {
                    "status": "completed",
                    "model": "yolo11n-obb",
                    "model_path": str(model_path),
                    "source_path": str(source_path),
                    "run_dir": str(run_dir),
                    "prediction_dir": str(prediction_dir),
                    "roi_dir": str(roi_dir),
                    "mapping_csv": str(mapping_csv),
                    "candidate_selection_csv": str(candidate_selection_csv),
                    "image_summary_csv": str(image_summary_csv),
                    "device": str(device),
                    "confidence": conf,
                    "imgsz": imgsz,
                    "images_total": len(source_images),
                    **counters,
                    "t_inference_seconds": (
                        inference_seconds if inference_seconds is not None else ""
                    ),
                    "inference_timed_images": timed_images,
                    "elapsed_seconds": elapsed,
                    "log_file": str(log_path),
                    "error": "",
                }
                (run_dir / "detection_run_info.json").write_text(
                    json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
                )
                print("========== YOLO11n-OBB 检测、裁剪、配对完成 ==========")
                print(f"ROI 目录：{roi_dir}")
                print(f"配对 CSV：{mapping_csv}")
                print(f"有效 PTS 裁剪图：{counters['pts_crops']}")
                print(
                    f"二维码成功/失败：{counters['decoded_qr']}/"
                    f"{counters['decode_failures']}"
                )
                print(f"本次耗时（秒）：{elapsed}")
                return summary
            except Exception as error:
                print(f"❌ YOLO11n-OBB 流程失败：{error!r}")
                raise
            finally:
                if model is not None:
                    del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()


def main() -> None:
    args = parse_args()
    source_path = resolve_project_path(args.source)
    model_path = resolve_project_path(args.model)
    output_root = resolve_project_path(args.output_root)
    if not 0.0 < args.conf <= 1.0:
        raise ValueError("--conf must be in the interval (0, 1].")
    if args.imgsz < 32:
        raise ValueError("--imgsz must be at least 32.")
    device = select_device(args.device)
    run_dir = create_unique_run_dir(output_root)
    main_log = run_dir / f"predict_pipeline_{timestamp()}.txt"
    with main_log.open("w", encoding="utf-8") as log_file:
        stdout_tee = Tee(sys.stdout, log_file)
        stderr_tee = Tee(sys.stderr, log_file)
        with redirect_stdout(stdout_tee), redirect_stderr(stderr_tee):
            print("========== PTS-regression 检测阶段 ==========")
            print(f"项目目录：{PROJECT_ROOT}")
            print(f"本次目录：{run_dir}")
            result = run_pipeline(
                source_path,
                model_path,
                run_dir,
                device,
                args.conf,
                args.imgsz,
                args.save_debug,
            )
            result["main_log"] = str(main_log)
            (run_dir / "detection_run_info.json").write_text(
                json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8"
            )
            print(f"主日志：{main_log}")


if __name__ == "__main__":
    main()
