"""Single-threaded local Flask web application for the PTS RI/concentration pipeline.

This is intentionally a local-debug server. It does not require the cloud
deployment, TLS certificates, or the old binary classification service. When
GEO_APPCODE is provided, the server also exposes the reverse-geocoding API used
by the mobile page. Each request creates an isolated job directory and launches
the two project inference scripts in sequence:

    uploaded photo -> YOLO11n-OBB -> ConvNeXt-Tiny 5-fold -> RI/CFU results

The upload request runs one job synchronously in the single Flask server
thread. The browser can still read the final job status and artifacts through
the job endpoint. The Flask process and every job also write UTF-8 text logs
under ``D:\\PTS-regression\\logs`` or the job directory.
"""

from __future__ import annotations

import base64
import copy
import csv
import datetime as dt
import json
import logging
import os
import ssl
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from flask import Flask, jsonify, redirect, request, send_from_directory
from werkzeug.utils import secure_filename


PROJECT_ROOT = Path(__file__).resolve().parent
STATIC_DIR = PROJECT_ROOT / "static"
SCRIPTS_DIR = PROJECT_ROOT / "scripts"
DETECTION_SCRIPT = SCRIPTS_DIR / "predict&cut&filter&pair.py"
REGRESSION_SCRIPT = (
    SCRIPTS_DIR / "evaluate_real_test_set_5fold_ensemble_uncertainty_20260812.py"
)
YOLO_MODEL = (
    PROJECT_ROOT / "models" / "detection" / "yolo11n-obb" / "weights" / "best.pt"
)
REGRESSION_MODEL_DIR = (
    PROJECT_ROOT
    / "models"
    / "regression"
    / "ri_model"
    / "ConvNeXt-Tiny_5fold_seed37"
)
WEB_RUNS_DIR = PROJECT_ROOT / "runs" / "web_jobs"
LOG_DIR = PROJECT_ROOT / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
WEB_RUNS_DIR.mkdir(parents=True, exist_ok=True)

APP_LOG_PATH = LOG_DIR / f"flask_local_{dt.datetime.now():%Y%m%d_%H%M%S}.txt"
logger = logging.getLogger("pts_regression_local_web")
logger.setLevel(logging.INFO)
if not logger.handlers:
    file_handler = logging.FileHandler(APP_LOG_PATH, encoding="utf-8")
    file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    )
    logger.addHandler(file_handler)


app = Flask(__name__, static_folder=str(STATIC_DIR), static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024

_JOBS: Dict[str, Dict[str, Any]] = {}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
GEO_APPCODE = os.getenv("GEO_APPCODE", "").strip()
GEO_API_URL = os.getenv(
    "GEO_API_URL", "https://dizhi.market.alicloudapi.com/location_address"
)
_geo_ssl_context = None


def _get_geo_ssl_context() -> ssl.SSLContext:
    global _geo_ssl_context
    if _geo_ssl_context is None:
        _geo_ssl_context = ssl.create_default_context()
    return _geo_ssl_context
SINGLE_THREAD_ENV_VARS = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BLIS_NUM_THREADS",
)


def now_text() -> str:
    return dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def new_job_id() -> str:
    return f"{dt.datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"


def job_directory(job_id: str) -> Path:
    return WEB_RUNS_DIR / job_id


def append_job_message(job_id: str, text: str) -> None:
    message = str(text).strip()
    if not message:
        return
    item = {"time": now_text(), "text": message}
    job = _JOBS.get(job_id)
    if job is None:
        return
    job.setdefault("messages", []).append(item)
    job["messages"] = job["messages"][-300:]
    job["updated_at"] = now_text()
    job_log_path = Path(job["job_log"])
    with job_log_path.open("a", encoding="utf-8") as log_file:
        log_file.write(f"[{item['time']}] {message}\n")


def append_job_timing(job_id: str, text: str) -> None:
    try:
        append_job_message(job_id, f"[耗时] {text}")
    except OSError:
        logger.exception("Cannot write timing log for job %s", job_id)


def update_job(job_id: str, **changes: Any) -> None:
    job = _JOBS.get(job_id)
    if job is None:
        return
    job.update(changes)
    job["updated_at"] = now_text()


def snapshot_job(job_id: str) -> Optional[Dict[str, Any]]:
    job = _JOBS.get(job_id)
    return copy.deepcopy(job) if job is not None else None


def artifact_url(job_id: str, path: Path) -> str:
    relative = path.resolve().relative_to(job_directory(job_id).resolve())
    return f"/api/jobs/{job_id}/files/{relative.as_posix()}"


def find_latest_file(root: Path, filename: str) -> Optional[Path]:
    if not root.is_dir():
        return None
    candidates = list(root.rglob(filename))
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def read_json(path: Optional[Path]) -> Dict[str, Any]:
    if path is None or not path.is_file():
        return {}
    try:
        with path.open("r", encoding="utf-8") as file:
            value = json.load(file)
        return value if isinstance(value, dict) else {}
    except Exception:
        logger.exception("Cannot read JSON result: %s", path)
        return {}


def read_prediction_rows(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        return list(csv.DictReader(file))


def run_command(job_id: str, command: List[str], stage: str) -> None:
    """Run one inference script and stream each output line into the job log."""
    append_job_message(job_id, f"开始{stage}：{' '.join(command[1:])}")
    logger.info("Job %s starts %s", job_id, stage)
    child_env = os.environ.copy()
    # Match the UTF-8 decoder used for the subprocess output below.
    child_env["PYTHONIOENCODING"] = "utf-8"
    for variable in SINGLE_THREAD_ENV_VARS:
        child_env[variable] = "1"
    started_at = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=str(PROJECT_ROOT),
        env=child_env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
    )
    assert process.stdout is not None
    first_output_at = None
    last_output_at = None
    try:
        for line in process.stdout:
            line = line.rstrip("\r\n")
            if line.strip():
                last_output_at = time.perf_counter()
                if first_output_at is None:
                    first_output_at = last_output_at
            append_job_message(job_id, line)
    finally:
        process.stdout.close()
    return_code = process.wait()
    finished_at = time.perf_counter()
    output_timing = "首条输出=无"
    if first_output_at is not None and last_output_at is not None:
        output_timing = (
            f"启动到首条输出={first_output_at - started_at:.3f} 秒 | "
            f"首条到末条输出={last_output_at - first_output_at:.3f} 秒 | "
            f"末条输出到退出={finished_at - last_output_at:.3f} 秒"
        )
    append_job_timing(
        job_id,
        f"{stage} | 子进程合计={finished_at - started_at:.3f} 秒 | {output_timing}",
    )
    if return_code != 0:
        raise RuntimeError(f"{stage} 进程退出，return code={return_code}")
    append_job_message(job_id, f"{stage}完成。")
    logger.info("Job %s completed %s", job_id, stage)


def select_detection_summary(info: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "model",
        "images_total",
        "images_with_detections",
        "images_with_pairs",
        "pairs",
        "qr_crops",
        "pts_crops",
        "decoded_qr",
        "decode_failures",
        "device",
    )
    return {key: info.get(key, "") for key in keys}


def select_regression_summary(info: Dict[str, Any]) -> Dict[str, Any]:
    keys = (
        "model",
        "ensemble",
        "input_count",
        "device",
        "batch_size",
        "work_curve",
        "uncertainty",
    )
    return {key: info.get(key, "") for key in keys}


def run_detection_stage(
    job_id: str, input_path: Path, detection_root: Path
) -> tuple[Path, Dict[str, Any]]:
    """Run detection and return the mapping CSV and run information."""
    run_command(
        job_id,
        [
            sys.executable,
            "-u",
            str(DETECTION_SCRIPT),
            "--source",
            str(input_path),
            "--model",
            str(YOLO_MODEL),
            "--output-root",
            str(detection_root),
            "--device",
            "auto",
        ],
        "YOLO11n-OBB 检测、裁剪和配对",
    )
    mapping_csv = find_latest_file(detection_root, "qr_pts_mapping.csv")
    if mapping_csv is None:
        raise RuntimeError("检测阶段没有生成 qr_pts_mapping.csv。")
    detection_info_path = find_latest_file(
        detection_root, "detection_run_info.json"
    )
    detection_info = read_json(detection_info_path)
    return mapping_csv, detection_info


def run_regression_stage(
    job_id: str, mapping_csv: Path, regression_root: Path
) -> tuple[Path, Dict[str, Any]]:
    """Run regression on mapped crops and return the prediction CSV and run information."""
    roi_dir = mapping_csv.parent
    run_command(
        job_id,
        [
            sys.executable,
            "-u",
            str(REGRESSION_SCRIPT),
            "--roi-dir",
            str(roi_dir),
            "--mapping-csv",
            str(mapping_csv),
            "--models-dir",
            str(REGRESSION_MODEL_DIR),
            "--output-root",
            str(regression_root),
            "--device",
            "auto",
        ],
        "ConvNeXt-Tiny 五折 RI 和浓度反推",
    )
    result_csv = find_latest_file(regression_root, "ri_cfu_predictions.csv")
    if result_csv is None:
        raise RuntimeError("回归阶段没有生成 ri_cfu_predictions.csv。")
    regression_info_path = find_latest_file(
        regression_root, "inference_run_info.json"
    )
    regression_info = read_json(regression_info_path)
    return result_csv, regression_info


def run_job(job_id: str) -> None:
    job = snapshot_job(job_id)
    if job is None:
        return
    job_dir = Path(job["job_dir"])
    input_path = Path(job["input_path"])
    detection_root = job_dir / "inference"
    regression_root = job_dir / "regression"
    job_started_at = time.perf_counter()
    try:
        update_job(job_id, status="running", stage="detection", progress=5)
        append_job_message(job_id, "本地任务已启动，准备进行 YOLO11n-OBB 检测。")
        mapping_csv, detection_info = run_detection_stage(
            job_id, input_path, detection_root
        )
        update_job(
            job_id,
            progress=52,
            stage="regression",
            detection=select_detection_summary(detection_info),
        )
        append_job_message(job_id, f"已找到 {mapping_csv.name}，开始 ConvNeXt-Tiny 五折 RI 推理。")

        result_csv, regression_info = run_regression_stage(
            job_id, mapping_csv, regression_root
        )
        rows = read_prediction_rows(result_csv)
        result = {
            "detection": select_detection_summary(detection_info),
            "regression": select_regression_summary(regression_info),
            "predictions": rows,
            "artifacts": {
                "input_image": artifact_url(job_id, input_path),
                "mapping_csv": artifact_url(job_id, mapping_csv),
                "prediction_csv": artifact_url(job_id, result_csv),
                "job_log": artifact_url(job_id, Path(job["job_log"])),
            },
        }
        update_job(
            job_id,
            status="completed",
            stage="completed",
            progress=100,
            result=result,
        )
        append_job_message(job_id, "全部流程完成，网页可以读取 RI 和 CFU/mL 结果。")
    except Exception as error:
        logger.exception("Job %s failed", job_id)
        append_job_message(job_id, f"任务失败：{error}")
        update_job(
            job_id,
            status="failed",
            stage="failed",
            progress=100,
            error=str(error),
        )
    finally:
        append_job_timing(
            job_id, f"任务合计={time.perf_counter() - job_started_at:.3f} 秒"
        )


def create_job(input_bytes: bytes, original_name: str) -> Dict[str, Any]:
    if not input_bytes:
        raise ValueError("上传图片为空。")
    safe_name = secure_filename(original_name or "input.jpg") or "input.jpg"
    extension = Path(safe_name).suffix.lower()
    if extension not in IMAGE_EXTENSIONS:
        extension = ".jpg"
    job_id = new_job_id()
    root = job_directory(job_id)
    input_dir = root / "input"
    input_dir.mkdir(parents=True, exist_ok=False)
    input_path = input_dir / f"input{extension}"
    input_path.write_bytes(input_bytes)
    job_log = root / "web_job.txt"
    job_log.write_text("PTS-regression local web job\n", encoding="utf-8")
    job = {
        "job_id": job_id,
        "status": "queued",
        "stage": "queued",
        "progress": 0,
        "created_at": now_text(),
        "updated_at": now_text(),
        "original_name": safe_name,
        "job_dir": str(root),
        "input_path": str(input_path),
        "job_log": str(job_log),
        "messages": [],
        "result": None,
        "error": "",
    }
    _JOBS[job_id] = job
    logger.info("Created local web job %s for %s", job_id, safe_name)
    run_job(job_id)
    logger.info("Completed local web job %s synchronously", job_id)
    return job


def decode_json_image(data: Dict[str, Any]) -> tuple[bytes, str]:
    image_value = data.get("image")
    if not isinstance(image_value, str) or not image_value.strip():
        raise ValueError("缺少 image 字段。")
    encoded = image_value.split(",", 1)[1] if "," in image_value else image_value
    try:
        return base64.b64decode(encoded, validate=True), "input.jpg"
    except Exception as error:
        raise ValueError("base64 图片解码失败。") from error


@app.route("/")
def index():
    """Use the mobile Chinese app as the default web entry point."""
    return redirect("/cn/")


@app.route("/cn")
@app.route("/cn/")
def index_cn():
    """Serve the mobile Chinese app."""
    return send_from_directory(str(STATIC_DIR), "mobile-test.html")


@app.route("/en")
@app.route("/en/")
def index_en():
    """Serve the mobile English app."""
    return send_from_directory(str(STATIC_DIR), "mobile-test.html")


@app.route("/api/reverse-geocode", methods=["GET"])
def api_reverse_geocode():
    """Convert browser coordinates to a province-and-city display string."""
    lat = request.args.get("lat", "").strip()
    lng = request.args.get("lng", "").strip()
    if not lat or not lng:
        return jsonify({"success": False, "error": "缺少 lat 或 lng 参数。"}), 400

    try:
        lat_value = float(lat)
        lng_value = float(lng)
    except ValueError:
        return jsonify({"success": False, "error": "lat 或 lng 不是有效数字。"}), 400

    if not -90 <= lat_value <= 90 or not -180 <= lng_value <= 180:
        return jsonify({"success": False, "error": "lat 或 lng 超出有效范围。"}), 400

    if not GEO_APPCODE:
        logger.error("Reverse geocoding is unavailable: GEO_APPCODE is not configured")
        return (
            jsonify({"success": False, "error": "服务器尚未配置逆地理编码服务。"}),
            503,
        )

    query = urllib.parse.urlencode({"lng": lng, "lat": lat, "from": "1"})
    url = f"{GEO_API_URL}?{query}"
    req = urllib.request.Request(
        url,
        headers={"Authorization": f"APPCODE {GEO_APPCODE}"},
    )

    try:
        with urllib.request.urlopen(
            req, timeout=10, context=_get_geo_ssl_context()
        ) as response:
            data = json.loads(response.read().decode("utf-8"))
    except Exception:
        logger.exception("Reverse geocoding request failed for lat=%s lng=%s", lat, lng)
        return jsonify({"success": False, "error": "逆地理编码请求失败。"}), 502

    body = data.get("showapi_res_body", {})
    if body.get("ret_code") != 0:
        message = str(body.get("msg") or "查询失败")
        logger.error(
            "Reverse geocoding service returned failure for lat=%s lng=%s: %s",
            lat,
            lng,
            message,
        )
        return jsonify({"success": False, "error": f"逆地理编码服务返回失败：{message}"}), 502

    address_component = body.get("addressComponent", {})
    province = str(address_component.get("province") or "")
    city = str(address_component.get("city") or "")
    address = (province + city).strip() or "Unknown"
    logger.info("Reverse geocoding succeeded for lat=%s lng=%s: %s", lat, lng, address)
    return jsonify({"success": True, "address": address})


@app.route("/mobile-test")
@app.route("/mobile-test/")
def mobile_test():
    """Keep the former mobile test URL as an alias for the Chinese app."""
    return redirect("/cn/")


@app.route("/mobile-test/en")
@app.route("/mobile-test/en/")
def mobile_test_en():
    """Keep the former English mobile test URL as an alias."""
    return redirect("/en/")


@app.route("/api/health", methods=["GET"])
def api_health():
    checks = {
        "detection_script": DETECTION_SCRIPT.is_file(),
        "regression_script": REGRESSION_SCRIPT.is_file(),
        "yolo_model": YOLO_MODEL.is_file(),
        "regression_model_dir": REGRESSION_MODEL_DIR.is_dir(),
        "work_curve_fit": (PROJECT_ROOT / "data" / "work_curve" / "work_curve_fit.json").is_file(),
    }
    return jsonify(
        {
            "success": all(checks.values()),
            "mode": "local",
            "checks": checks,
            "app_log": str(APP_LOG_PATH),
        }
    )


def submit_prediction_job():
    try:
        uploaded = request.files.get("image") or request.files.get("file")
        if uploaded is not None:
            input_bytes = uploaded.read()
            original_name = uploaded.filename or "input.jpg"
        else:
            data = request.get_json(silent=True) or {}
            input_bytes, original_name = decode_json_image(data)
        job = create_job(input_bytes, original_name)
    except ValueError as error:
        return jsonify({"success": False, "error": str(error)}), 400
    except Exception as error:
        logger.exception("Cannot create prediction job")
        return jsonify({"success": False, "error": str(error)}), 500

    return (
        jsonify(
            {
                "success": True,
                "job_id": job["job_id"],
                "status": job["status"],
                "status_url": f"/api/jobs/{job['job_id']}",
            }
        ),
        202,
    )


@app.route("/api/predict-ri", methods=["POST"])
def api_predict_ri():
    return submit_prediction_job()


@app.route("/api/recognize", methods=["POST"])
def api_recognize_compatibility():
    """Compatibility alias for the old page; it now starts the RI job."""
    return submit_prediction_job()


@app.route("/api/jobs/<job_id>", methods=["GET"])
def api_job_status(job_id: str):
    job = snapshot_job(job_id)
    if job is None:
        return jsonify({"success": False, "error": "任务不存在。"}), 404
    return jsonify({"success": True, **job})


@app.route("/api/jobs/<job_id>/files/<path:filename>", methods=["GET"])
def api_job_file(job_id: str, filename: str):
    root = job_directory(job_id)
    if not root.is_dir():
        return jsonify({"success": False, "error": "任务不存在。"}), 404
    return send_from_directory(str(root), filename, as_attachment=False)


@app.errorhandler(413)
def request_too_large(_error):
    return jsonify({"success": False, "error": "图片不能超过 50 MB。"}), 413


if __name__ == "__main__":
    host = os.getenv("PTS_LOCAL_HOST", "0.0.0.0")
    port = int(os.getenv("PTS_LOCAL_PORT", "10086"))
    cert_file = os.getenv("PTS_SSL_CERT_FILE")
    key_file = os.getenv("PTS_SSL_KEY_FILE")
    ssl_context = None
    scheme = "http"

    if cert_file or key_file:
        if not cert_file or not key_file:
            raise RuntimeError(
                "PTS_SSL_CERT_FILE and PTS_SSL_KEY_FILE must be set together."
            )

        cert_path = Path(cert_file).expanduser()
        key_path = Path(key_file).expanduser()
        if not cert_path.is_file():
            raise FileNotFoundError(f"TLS certificate file not found: {cert_path}")
        if not key_path.is_file():
            raise FileNotFoundError(f"TLS private key file not found: {key_path}")

        ssl_context = (str(cert_path), str(key_path))
        scheme = "https"

    logger.info("Starting local Flask server at %s://%s:%s", scheme, host, port)
    app.run(
        host=host,
        port=port,
        debug=False,
        threaded=False,
        processes=1,
        ssl_context=ssl_context,
    )
