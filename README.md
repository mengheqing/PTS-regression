# PTS-regression

STRIP-Q 的四联卡盒照片推理服务。YOLO11n-OBB 定位二维码和试纸条（PTS），按卡盒方向同列配对。ConvNeXt-Tiny 对校正后的试纸条做五折 RI 预测，再由工作曲线换算浓度。二维码用于识别样本和辅助筛选，浓度由图像预测值计算。

> 2026-12-12 对照本地 `main` 的 `801023f` 核查。下文描述仓库默认行为。实际部署需另核对服务版本、运行配置、模型和曲线文件。

| 要查什么 | 从哪里看 |
| --- | --- |
| 结果解读、评估数据、历史取舍 | [项目说明文档](./项目说明文档.md) |
| 请求流程、接口、配对条件、异常与日志 | [项目架构](./项目架构.md) |
| 所需文件和可选推理权重 | [模型放置说明](./docs/模型放置说明.md) |
| 原始曲线、SD 和外推 | [工作曲线说明](./docs/工作曲线说明.md) |
| 2026 年 8 月的设计目标 | [项目规划](./docs/项目规划.md) |

## 准备环境和模型

以下命令适用于 Windows PowerShell。在项目目录使用同一个 Python 环境安装依赖和运行程序。

```powershell
Set-Location -LiteralPath 'D:\PTS-regression'
python -m pip install -r requirements.txt
```

[requirements.txt](./requirements.txt) 留有 Python 3.9 的历史环境说明，未固定 torch 和 torchvision 版本。旧环境遇到 `check_hostname requires server_hostname` 时，可用 `python -m pip --isolated install --index-url https://pypi.org/simple -r requirements.txt` 排查用户级 pip 配置。`requirements_reference.txt` 仅供追溯。

当前 Git 版本未跟踪 `models/` 下的权重和配置。新检出需另行准备以下文件。

- 检测使用 `models/detection/yolo11n-obb/weights/best.pt`。
- 回归使用 `models/regression/ri_model/ConvNeXt-Tiny_5fold_seed37/` 下的 `config_used.yaml` 和 `fold_1` 至 `fold_5` 各自的 `best_model.pth`。使用推理专用权重时也要保留原件。
- 仓库已包含 [拟合参数](./data/work_curve/work_curve_fit.json) 和 [九个标定点](./data/work_curve/work_curve_points.csv)。[样本元数据模板](./data/metadata/sample_metadata_template.csv) 用于整理标签，推理无需填写。

## 启动网页

```powershell
python .\app.py
```

默认监听 `0.0.0.0:10086`。本机打开 `http://127.0.0.1:10086/cn/` 或 `http://127.0.0.1:10086/en/`。根地址跳转到中文页。两种语言都使用 [mobile-test.html](./static/mobile-test.html)。按 `Ctrl+C` 停止。

| 环境变量 | [app.py](./app.py) 的行为 |
| --- | --- |
| `PTS_LOCAL_HOST`、`PTS_LOCAL_PORT` | 覆盖监听地址和端口。仅在本机调试时，可在启动前设置 `$env:PTS_LOCAL_HOST = '127.0.0.1'` |
| `PTS_SSL_CERT_FILE`、`PTS_SSL_KEY_FILE` | 均未设置时使用 HTTP。开启 HTTPS 需同时提供有效证书和私钥文件，缺一项或文件不存在会中止启动 |
| `GEO_APPCODE`、`GEO_API_URL` | 可选的坐标转地址服务及其接口地址。缺少授权码时，有效坐标请求返回 503，照片推理可独立运行 |

上传一张照片后，内置服务同步执行检测和回归，其他请求需等待。网页结果表显示**样本编号和预测细菌浓度**。复核 RI、SD、外推状态和缺失行时，请查任务 CSV。`GET /api/health` 仅核查部分路径，不能确认五折齐全或推理成功。

## 命令行推理

### 从卡盒照片开始

```powershell
python '.\scripts\predict&cut&filter&pair.py' --source '.\data\raw_images'
python '.\scripts\evaluate_real_test_set_5fold_ensemble_uncertainty_20260812.py'
```

检测脚本名含 `&`，请保留引号。`--source` 接受单张图片或目录，只扫描目录第一层。默认 `--conf 0.6`、`--imgsz 1024`。两阶段默认 `--device auto`，优先使用可用的 CUDA，否则用 CPU。

第二条命令会在 `runs/inference/` 递归查找**修改时间最新**的 `qr_pts_mapping.csv`。先确认本次检测成功，避免误读旧批次。指定批次时把下面的 `predict_时间戳` 换成实际目录名，或直接使用检测日志中的目录。

```powershell
$roi = '.\runs\inference\predict_时间戳\yolo11n-obb\roi_results'
python '.\scripts\evaluate_real_test_set_5fold_ensemble_uncertainty_20260812.py' --roi-dir $roi --mapping-csv "$roi\qr_pts_mapping.csv"
```

### 已有单根试纸条图像

只运行回归脚本，将 `--roi-dir` 指向仅含目标裁剪图的文件夹。该路径跳过卡盒检测、配对和光照校正，仍执行模型输入变换。

```powershell
python '.\scripts\evaluate_real_test_set_5fold_ensemble_uncertainty_20260812.py' --roi-dir 'D:\已准备的试纸条'
```

若该目录存在 `qr_pts_mapping.csv`，程序优先读取其中的 `pts_file`。无映射时仅扫描当前层，有文件名主体含 `_pts_` 的图片时只选这些图（忽略大小写），否则选全部支持的图片。混放中间图会导致重复或选错输入。独立的 `D:\回归算法` 项目有自己的入口和输出定义。

## 找到结果

| 入口 | 默认产物 |
| --- | --- |
| 网页 | `runs/web_jobs/<job_id>/` 内有 `input/`、`inference/`、`regression/` 和 `web_job.txt`。服务日志为 `logs/flask_local_*.txt` |
| 命令行检测 | `runs/inference/predict_*/yolo11n-obb/roi_results/` 内有逐图摘要、候选记录、配对映射和裁剪图 |
| 命令行回归 | `runs/regression/RI_CFU_inference_*/` 内有 `ri_cfu_predictions.csv`、`inference_run_info.json`、曲线快照和 `run_log.txt` |

当前原始曲线为 $RI=0.01596+0.0567x$，其中 $x$ 是以 CFU/mL 表示的浓度数值的常用对数。先看 `ri_cfu_status` 和 `is_cfu_extrapolated`。仅在 $3\le x\le7$ 内合成五折与标定两项 SD。重查旧结果时，优先核对对应任务的曲线快照。

`src/`、`static/reference/`、`docs/reference/` 和 `experiments/` 保留旧代码、历史说明与离线对照。正式网页入口及脚本调用关系见[项目架构](./项目架构.md)。
