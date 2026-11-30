# PTS-regression

本项目用于完成以下流程：

```text
原始照片
    ↓
YOLO11n-OBB 检测 QRcode 和 PTS
    ↓
QRcode 与 PTS 配对
    ↓
二维码解码
    ↓
PTS 试纸条裁剪和标准化
    ↓
回归模型预测 RI
    ↓
根据 RI-浓度工作曲线反推浓度
    ↓
输出 xxx CFU/mL
```

当前项目先实现“图像预测 RI，再通过工作曲线反推浓度”。二维码主要用于样本识别和 QR/PTS 配对，不应在没有明确实验设计的情况下直接作为浓度输入，以免产生标签泄漏。

## 模型放置位置

### YOLO11n-OBB 检测模型

将训练好的 YOLO11n-OBB 权重放在：

```text
D:\PTS-regression\models\detection\yolo11n-obb\weights\best.pt
```

推荐文件名为 `best.pt`。如果保留原文件名，后续配置文件中的模型路径需要同步修改。

### RI 回归模型

当前已复制的 RI 回归模型是 `ConvNeXt-Tiny` 的 seed37 五折集成模型，完整目录位于：

```text
D:\PTS-regression\models\regression\ri_model\ConvNeXt-Tiny_5fold_seed37\
```

五个 fold 的最佳权重分别位于：

```text
D:\PTS-regression\models\regression\ri_model\ConvNeXt-Tiny_5fold_seed37\fold_1\best_model.pth
D:\PTS-regression\models\regression\ri_model\ConvNeXt-Tiny_5fold_seed37\fold_2\best_model.pth
D:\PTS-regression\models\regression\ri_model\ConvNeXt-Tiny_5fold_seed37\fold_3\best_model.pth
D:\PTS-regression\models\regression\ri_model\ConvNeXt-Tiny_5fold_seed37\fold_4\best_model.pth
D:\PTS-regression\models\regression\ri_model\ConvNeXt-Tiny_5fold_seed37\fold_5\best_model.pth
```

同时已经复制了 `config_used.yaml`、`run_info.json`、五个 fold 的训练摘要和测试预测、集成评估结果及训练日志。五个 `last_model.pth` 没有复制，因为当前推理只需要五个 `best_model.pth`。

该模型的训练配置显示：模型为 `convnext_tiny`，输入尺寸为 `256 × 256`，试纸条在推理前使用 `600 × 200` 的尺寸变换，两侧各填充 28 像素，最终采用五个 fold 预测 RI 的均值作为集成 RI，并可使用五个 fold 预测的样本标准差表示模型间波动。

## 工作曲线和标签位置

样本元数据放在：

```text
D:\PTS-regression\data\metadata\sample_metadata.csv
```

建议字段包括：

```text
image_name,qr_text,sample_id,ri,cfu_ml,log10_cfu_ml,batch_id,split
```

工作曲线数据和拟合参数放在：

```text
D:\PTS-regression\data\work_curve\
```

例如：

```text
work_curve_points.csv
work_curve_fit.json
```

## 运行结果和日志

```text
D:\PTS-regression\runs\detection\
D:\PTS-regression\runs\regression\
D:\PTS-regression\runs\inference\
D:\PTS-regression\logs\
```

以后每个 Python 程序都应把运行日志保存为 `.txt` 文件，并放在对应实验目录或 `logs` 目录中。

## 当前正式推理脚本

两个正式脚本位于：

```text
D:\PTS-regression\scripts\predict&cut&filter&pair.py
D:\PTS-regression\scripts\evaluate_real_test_set_5fold_ensemble_uncertainty_20260812.py
```

### 第一步：检测、裁剪、配对和二维码解码

默认读取：

```text
D:\PTS-regression\data\raw_images
```

默认加载：

```text
D:\PTS-regression\models\detection\yolo11n-obb\weights\best.pt
```

PowerShell 中可使用：

```powershell
py -3 "D:\PTS-regression\scripts\predict&cut&filter&pair.py"
```

结果会保存到一个新的时间戳目录，例如：

```text
D:\PTS-regression\runs\inference\predict_时间戳\yolo11n-obb\roi_results\
```

其中的 `qr_pts_mapping.csv` 是第二步的输入；`pts_file` 列指向标准化后的 PTS 裁剪图。即使二维码解码失败，只要 PTS 裁剪成功，该 PTS 仍会进入 RI 推理，二维码失败会记录为 `DECODE_FAIL`。

### 第二步：五折 RI 推理和浓度反推

如果不指定 `--roi-dir`，脚本会自动寻找 `runs\inference` 下最新的 `qr_pts_mapping.csv`：

```powershell
py -3 "D:\PTS-regression\scripts\evaluate_real_test_set_5fold_ensemble_uncertainty_20260812.py"
```

也可以明确指定第一步的 ROI 目录：

```powershell
py -3 "D:\PTS-regression\scripts\evaluate_real_test_set_5fold_ensemble_uncertainty_20260812.py" `
  --roi-dir "D:\PTS-regression\runs\inference\predict_时间戳\yolo11n-obb\roi_results"
```

该脚本只加载以下五个权重：

```text
D:\PTS-regression\models\regression\ri_model\ConvNeXt-Tiny_5fold_seed37\fold_1\best_model.pth
D:\PTS-regression\models\regression\ri_model\ConvNeXt-Tiny_5fold_seed37\fold_2\best_model.pth
D:\PTS-regression\models\regression\ri_model\ConvNeXt-Tiny_5fold_seed37\fold_3\best_model.pth
D:\PTS-regression\models\regression\ri_model\ConvNeXt-Tiny_5fold_seed37\fold_4\best_model.pth
D:\PTS-regression\models\regression\ri_model\ConvNeXt-Tiny_5fold_seed37\fold_5\best_model.pth
```

浓度按 2026-11-30 版工作曲线反算 `CFU/mL = 10^((RI - 0.004111037488404) / 0.061846124999556)`。结果保存到：

```text
D:\PTS-regression\runs\regression\RI_CFU_inference_时间戳\ri_cfu_predictions.csv
```

结果 CSV 同时保存 `ri_predicted`、五折 RI、`ri_model_sd`、工作曲线不确定性、`cfu_ml`、`cfu_display`、95% 区间以及 `ri_cfu_status`。`below_linear_range` 或 `above_linear_range` 表示结果落在当前工作曲线的 `10^3` 到 `10^7 CFU/mL` 线性范围之外，不能当作范围内的可靠定量结果。

脚本运行日志分别写入检测运行目录的 `*.txt` 和回归运行目录的 `run_log.txt`。模型推理脚本要求 Python 环境中具备 PyTorch、TorchVision、timm、PyYAML、Ultralytics、OpenCV、SciPy 和 pyzbar；依赖清单见 `requirements.txt`。

## 本地 Flask 调试网页

### Python 依赖安装说明

当前本机使用 Python 3.9。如果普通的 `pip install -r requirements.txt` 出现 `check_hostname requires server_hostname`，请使用下面这条命令。`--isolated` 只让本次 pip 安装忽略旧的代理配置，不会关闭或修改系统代理：

```powershell
py -3 -m pip --isolated install --user --index-url https://pypi.org/simple --disable-pip-version-check -r "D:\PTS-regression\requirements.txt"
```

当前环境检查结果为 CPU 版 PyTorch（`torch=2.8.0+cpu`），因此本地推理会使用 CPU。CPU 运行较慢是正常现象，不代表程序出错。

服务器端使用 `opencv-python-headless`，因为正式流程只进行图像处理和文件读写，不需要 OpenCV 的图形界面组件；这样可以避免 Linux 服务器缺少 `libGL.so.1` 导致 `import cv2` 失败。

当前阶段使用 Flask 服务运行完整流程。入口文件为：

```text
D:\PTS-regression\app.py
```

启动方式：

```powershell
py -3 "D:\PTS-regression\app.py"
```

网页入口：

```text
中文：http://服务器地址:10086/cn/
英文：http://服务器地址:10086/en/
```

根地址 `http://服务器地址:10086/` 会跳转到中文移动端入口。旧的
`/mobile-test/` 和 `/mobile-test/en/` 地址仍然保留为兼容入口，并分别跳转到 `/cn/` 和 `/en/`。

网页提交图片后，后端会在单一服务线程中同步完成整条推理流程；请求返回后，页面读取任务最终状态和结果。相关接口为：

```text
POST /api/predict-ri       提交图片并创建任务
GET  /api/jobs/<job_id>    查看阶段、进度、后端日志和结果
GET  /api/health           检查本地脚本和模型路径
```

单线程服务的处理顺序为：

```text
上传图片
    ↓
YOLO11n-OBB 检测、裁剪、QR/PTS 配对和二维码解码
    ↓
ConvNeXt-Tiny 五折 RI 推理
    ↓
RI-浓度工作曲线反推
    ↓
网页显示 RI、CFU/mL、五折波动和工作曲线范围状态
```

当前本地服务明确使用单进程、单线程模式（`threaded=False`、`processes=1`）。一次只处理一个 HTTP 请求；如果同时提交多个请求，后到的请求会等待前一个请求完成。YOLO 和回归脚本也会以串行方式依次运行，常见数值计算库的线程数被限制为 1。

本地网页的后台任务目录位于：

```text
D:\PTS-regression\runs\web_jobs\<job_id>\
```

每个任务会保存上传图片、完整任务日志、配对 CSV 和 RI/浓度 CSV。Flask 自身的日志位于 `D:\PTS-regression\logs\flask_local_时间戳.txt`。本地模式不读取 `GEO_APPCODE`，不使用原项目的云端逆地理编码，也不需要 TLS 证书。

原项目网页已保留为参考备份：

```text
D:\PTS-regression\static\reference\index.html
D:\PTS-regression\static\reference\index-EN-US.html
```

### 手机端网页

当前网页默认使用移动端布局。中文和英文入口分别为：

```text
http://服务器地址:10086/cn/
http://服务器地址:10086/en/
```

该页面保留原页面的首页、拍照、选择图片、保存照片、定位、历史记录、详情、导出和权限引导功能，但上传后调用当前的 `/api/predict-ri` 任务接口。结果项和历史记录中的结果统一显示为 `5.0*10^5 CFU/mL` 形式；手机端测试历史使用独立的浏览器本地存储空间，不会覆盖旧二分类页面的历史记录。

## 当前复制的参考文件

从 `D:\pts-pn-recognize` 复制来的文件位于：

```text
D:\PTS-regression\src\detection\reference_yolo_recognize.py
D:\PTS-regression\src\regression\reference_classification_recognize.py
D:\PTS-regression\src\service\reference_app.py
D:\PTS-regression\static\
D:\PTS-regression\docs\reference\
```

这些文件用于保留原项目的检测、裁剪、二维码解码、前端接口和模型集成思路。`reference_classification_recognize.py` 是原来的阴阳性分类代码，不是 RI 回归代码，后续不会直接作为回归模型使用。
