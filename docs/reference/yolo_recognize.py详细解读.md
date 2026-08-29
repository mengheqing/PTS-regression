# yolo_recognize.py 详细解读

这份文档用于解释项目根目录下的 `yolo_recognize.py`。我会尽量用编程小白能理解的方式来讲：这个文件负责什么、每个函数做什么、YOLO 检测结果是怎样一步步变成“二维码-PTS 配对结果”和“PTS 裁剪图”的。

## 1. yolo_recognize.py 在整个项目中的角色

`yolo_recognize.py` 是这个项目里的“大图检测、配对、裁剪模块”。

整个识别流程可以分成两大步：

1. `yolo_recognize.py`：从用户拍摄的大图中找到二维码和 PTS 试纸，并判断哪个二维码对应哪个 PTS。
2. `recognize.py`：对每个裁剪出来的 PTS 小图做 `negative` / `positive` 分类。

所以 `yolo_recognize.py` 不直接判断阴性或阳性。

它主要负责：

1. 加载 YOLO 模型。
2. 检测图片中的二维码和 PTS。
3. 处理旋转框，也就是目标倾斜时也能识别。
4. 把二维码和 PTS 试纸进行配对。
5. 裁剪二维码图像。
6. 解码二维码内容，得到样本编号。
7. 裁剪 PTS 图像。
8. 保存 PTS 裁剪图。
9. 返回给前端后续分类需要的信息。

如果说 `recognize.py` 是“阴阳性判读员”，那 `yolo_recognize.py` 就是“样本定位和裁剪员”。

## 2. 这个文件最终输出什么

主函数是：

```python
yolo_recognize(image_path)
```

它接收一张原始大图路径，返回 JSON 字符串。

返回内容大概长这样：

```json
{
  "success": true,
  "total_detections": 4,
  "qr_count": 2,
  "pts_count": 2,
  "pairs": [
    {
      "pair_id": 1,
      "qr_text": "No. 1",
      "qr_decode_success": true,
      "qr_confidence": 0.9342,
      "pts_confidence": 0.9123,
      "match_cost": 0.1834,
      "pts_image_path": "C:/.../temp_crops/PTS_pair1_No.1_20260702120000.jpg",
      "pts_image_url": "/api/crops/PTS_pair1_No.1_20260702120000.jpg",
      "qr_center": [123.45, 678.9],
      "pts_center": [222.22, 700.01]
    }
  ],
  "unpaired_qr": [],
  "unpaired_pts": [],
  "message": ""
}
```

前端拿到这个结果后，会通过 `pts_image_url` 去读取裁剪出来的 PTS 图片，再送给 `recognize.py` 分类。

## 3. 导入模块

文件开头是：

```python
import os
import re
import json
import math
import time
```

这些是 Python 标准库。

| 模块 | 作用 |
|---|---|
| `os` | 处理路径、创建目录、判断文件是否存在、删除文件 |
| `re` | 正则表达式，用来清理文件名 |
| `json` | 把结果转换成 JSON 字符串 |
| `math` | 做数学计算，比如两点距离 |
| `time` | 生成时间戳、判断文件过期时间 |

接着是：

```python
import numpy as np
import cv2
from ultralytics import YOLO
from scipy.optimize import linear_sum_assignment
```

这些是图像处理、YOLO 和匹配算法相关库。

| 模块 | 作用 |
|---|---|
| `numpy` | 处理坐标点、矩阵、数组 |
| `cv2` | OpenCV 图像处理库，用于读取图片、旋转裁剪、二维码检测等 |
| `YOLO` | Ultralytics YOLO 模型，用于目标检测 |
| `linear_sum_assignment` | 匈牙利算法，用来做二维码和 PTS 的最优配对 |

## 4. pyzbar 二维码解码库

```python
try:
    from pyzbar.pyzbar import decode as zbar_decode
    PYZBAR_OK = True
except Exception:
    PYZBAR_OK = False
    print("pyzbar 不可用，将仅使用 OpenCV QRCodeDetector。")
```

这段代码尝试导入 `pyzbar`。

`pyzbar` 是一个常见的二维码/条形码解码库。

如果导入成功：

```python
PYZBAR_OK = True
```

说明可以使用 `pyzbar` 解码二维码。

如果导入失败：

```python
PYZBAR_OK = False
```

程序不会崩溃，而是退回只使用 OpenCV 自带的 `QRCodeDetector`。

这是一种容错设计：有 `pyzbar` 就多一种解码方式，没有也能继续运行。

## 5. 基础配置

### 5.1 类别编号

```python
CLS_QR = 0
CLS_PTS = 1
```

YOLO 模型检测到目标后，会给每个目标一个类别编号。

这里约定：

| 类别编号 | 含义 |
|---|---|
| `0` | 二维码 QR |
| `1` | PTS 试纸 |

这必须和 YOLO 训练时的数据类别顺序一致。

### 5.2 配对参数

```python
PARALLEL_TH = 10.0
DMAX_RATIO = 0.30
ALPHA = 0.72
BETA = 0.28
MAX_COST = 1.35
```

这些参数用于判断哪个二维码应该和哪个 PTS 配成一对。

程序认为一对 QR 和 PTS 应该满足两个直觉：

1. 它们距离不能太远。
2. 它们方向应该比较接近，也就是大致平行。

参数解释：

| 参数 | 含义 |
|---|---|
| `PARALLEL_TH = 10.0` | 最大允许角度差，超过 10 度就认为不够平行 |
| `DMAX_RATIO = 0.30` | 最大允许距离，按整张检测范围对角线的一定比例计算 |
| `ALPHA = 0.72` | 距离在匹配成本中的权重 |
| `BETA = 0.28` | 角度差在匹配成本中的权重 |
| `MAX_COST = 1.35` | 最大匹配成本，超过就不要这个配对 |

简单理解：配对时距离更重要，所以 `ALPHA` 比 `BETA` 大。

### 5.3 YOLO 检测参数

```python
CONF_TH = 0.6
IMGSZ = 1536
```

| 参数 | 含义 |
|---|---|
| `CONF_TH = 0.6` | 检测置信度阈值，低于 0.6 的目标不要 |
| `IMGSZ = 1536` | YOLO 推理时使用的图像尺寸 |

置信度可以理解成 YOLO 对某个框的“把握程度”。

如果置信度低于 0.6，就过滤掉，避免误检。

### 5.4 裁剪图尺寸

```python
CLASS_SIZES = {
    CLS_QR: (900, 900),
    CLS_PTS: (200, 600),
}
```

这个字典指定不同类别裁剪后的输出尺寸。

| 类别 | 输出尺寸 |
|---|---|
| QR | `900 x 900` |
| PTS | `200 x 600` |

注意 OpenCV 里常用尺寸写法是 `(width, height)`。

所以 PTS 最终保存为宽 200、高 600 的长条图片。

### 5.5 QR 裁剪外扩比例

```python
QR_MARGIN_RATIO = 0.22
```

二维码裁剪时会额外扩大一点范围。

为什么？

因为二维码如果裁得太紧，边缘定位点可能不完整，解码容易失败。

`0.22` 表示在原二维码框基础上向外扩一些，让二维码周围留出余量。

### 5.6 临时裁剪目录

```python
TEMP_CROPS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "temp_crops")
TEMP_FILE_MAX_AGE = 3600
```

`TEMP_CROPS_DIR` 是保存 PTS 裁剪图的临时目录。

路径大概是：

```text
项目目录/temp_crops
```

`TEMP_FILE_MAX_AGE = 3600` 表示临时文件最大保留 3600 秒，也就是 1 小时。

### 5.7 默认 YOLO 模型路径

```python
DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "yolo-script-and-model", "train-yolo11n-obb", "weights", "best.pt"
)
```

这里指定默认使用的 YOLO 模型文件。

项目中实际路径是：

```text
yolo-script-and-model/train-yolo11n-obb/weights/best.pt
```

`best.pt` 是训练过程中保存的最佳权重。

## 6. YOLO 模型管理

### 6.1 全局模型变量

```python
_yolo_model = None
```

这个变量用于保存已经加载好的 YOLO 模型。

初始值是 `None`，表示还没有加载。

### 6.2 init_yolo_model：初始化模型

```python
def init_yolo_model(model_path=None):
    global _yolo_model
    if model_path is None:
        model_path = DEFAULT_MODEL_PATH
    if _yolo_model is None:
        _yolo_model = YOLO(model_path)
        os.makedirs(TEMP_CROPS_DIR, exist_ok=True)
```

这个函数负责加载 YOLO 模型。

逐行解释：

```python
global _yolo_model
```

表示函数内部要修改外面的 `_yolo_model` 变量。

```python
if model_path is None:
    model_path = DEFAULT_MODEL_PATH
```

如果调用时没有指定模型路径，就使用默认的 `best.pt`。

```python
if _yolo_model is None:
```

只有模型还没加载时才加载。

这样可以避免重复加载模型。

```python
_yolo_model = YOLO(model_path)
```

真正加载 YOLO 模型。

```python
os.makedirs(TEMP_CROPS_DIR, exist_ok=True)
```

创建临时裁剪目录。如果目录已经存在，也不会报错。

### 6.3 get_yolo_model：获取模型

```python
def get_yolo_model():
    if _yolo_model is None:
        raise RuntimeError("YOLO 模型未初始化，请先调用 init_yolo_model()")
    return _yolo_model
```

这个函数用于获取已经加载好的 YOLO 模型。

如果还没有调用 `init_yolo_model()`，就报错。

在本项目中，`app.py` 启动时会调用：

```python
init_yolo_model(yolo_model_path)
```

所以网页运行时一般不会出现未初始化问题。

## 7. 角度处理工具函数

YOLO OBB 模型输出的是旋转框。旋转框比普通矩形框复杂，因为它有角度。

下面几个函数就是用来处理角度的。

### 7.1 norm180：把角度归一化到 0 到 180 度

```python
def norm180(angle_deg):
    a = angle_deg % 180.0
    if a < 0:
        a += 180.0
    return a
```

这个函数把任意角度变成 `0 <= angle < 180` 的范围。

为什么不是 360 度？

因为一个长条方向转 180 度后，看起来还是同一个方向。

例如：

```text
10 度 和 190 度 对于长条方向来说是平行的
```

所以这里使用 180 度周期。

### 7.2 parallel_diff_deg：计算两个方向的平行角度差

```python
def parallel_diff_deg(a_deg, b_deg):
    a = norm180(a_deg)
    b = norm180(b_deg)
    d = abs(a - b)
    return min(d, 180.0 - d)
```

这个函数计算两个角度之间的“平行差异”。

举例：

```text
角度 A = 5 度
角度 B = 175 度
```

普通相减差 170 度，但从平行角度看，它们只差 10 度。

所以函数返回：

```text
min(170, 180 - 170) = 10
```

这对判断 QR 和 PTS 是否大致平行很重要。

### 7.3 long_edge_angle_from_rect：获取旋转框长边方向

```python
def long_edge_angle_from_rect(rect):
    (_, _), (w, h), angle = rect
    if w > h:
        theta = angle + 90.0
    else:
        theta = angle
    return norm180(theta)
```

OpenCV 的 `minAreaRect()` 会返回一个旋转矩形：

```text
中心点、宽高、角度
```

但它的角度定义比较绕。

这个函数的目标是：得到目标长边的方向。

为什么要长边方向？

因为 PTS 是长条状，二维码也可以根据框方向估计摆放方向。配对时需要判断 QR 和 PTS 是否大致平行。

## 8. 点排序和透视裁剪函数

### 8.1 order_quad_points：把四个点按固定顺序排列

```python
def order_quad_points(pts):
    pts = np.array(pts, dtype=np.float32)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(-1)

    tl = pts[np.argmin(s)]
    br = pts[np.argmax(s)]
    tr = pts[np.argmin(diff)]
    bl = pts[np.argmax(diff)]
    return np.array([tl, tr, br, bl], dtype=np.float32)
```

YOLO OBB 输出一个旋转框的 4 个角点，但这些点的顺序不一定符合我们裁剪需要。

透视裁剪需要知道：

```text
左上、右上、右下、左下
```

这个函数就是把 4 个点排成固定顺序。

判断方法：

- `x + y` 最小的点通常是左上角。
- `x + y` 最大的点通常是右下角。
- `x - y` 或 `y - x` 可以帮助区分右上和左下。

最后返回：

```python
[tl, tr, br, bl]
```

也就是：

```text
top-left, top-right, bottom-right, bottom-left
```

### 8.2 expand_quad_from_center：从中心向外扩展四边形

```python
def expand_quad_from_center(quad, ratio=0.2):
    q = np.array(quad, dtype=np.float32)
    c = q.mean(axis=0, keepdims=True)
    q_exp = c + (q - c) * (1.0 + ratio)
    return q_exp.astype(np.float32)
```

这个函数把一个四边形从中心向外放大。

举例：

如果 `ratio=0.2`，就是把四边形尺寸扩大约 20%。

二维码裁剪时使用这个函数，是为了避免裁得太紧导致解码失败。

### 8.3 perspective_crop：透视裁剪

```python
def perspective_crop(img, quad_pts, out_size=(900, 900), margin_ratio=0.0):
```

这个函数用于把一个倾斜的四边形目标，拉正裁剪成固定大小图片。

它主要用于二维码。

为什么二维码需要透视裁剪？

因为拍照时二维码可能倾斜、旋转，甚至有轻微透视变形。普通矩形裁剪可能导致二维码仍然歪斜。透视裁剪可以把它拉正成正方形。

核心步骤：

1. 检查输入是不是 4 个点。
2. 把 4 个点排序成左上、右上、右下、左下。
3. 如果需要，向外扩大一点。
4. 构造目标正方形的 4 个点。
5. 计算透视变换矩阵。
6. 用 OpenCV 把原图中的四边形区域拉正。

关键代码：

```python
M = cv2.getPerspectiveTransform(q, dst)
warped = cv2.warpPerspective(img, M, (ow, oh), flags=cv2.INTER_CUBIC)
```

`warped` 就是裁剪拉正后的图片。

## 9. PTS 旋转裁剪函数

```python
def crop_by_rect_rotated(img, rect):
```

这个函数用于裁剪 PTS 试纸。

PTS 是长条形。如果它在照片中是倾斜的，不能直接按水平矩形裁剪，否则会裁歪、裁不完整。

这个函数做的事情是：

1. 读取旋转矩形的中心点、宽高、角度。
2. 如果宽比高大，调整宽高和角度，让长边方向统一。
3. 围绕中心点旋转整张图。
4. 在旋转后的图里按水平矩形裁出 PTS。
5. 返回裁剪结果。

关键代码：

```python
M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
rotated = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]), flags=cv2.INTER_CUBIC)
```

这两行是把图片旋转。

然后：

```python
crop = rotated[y1:y2, x1:x2]
```

从旋转后的图像中裁剪出目标区域。

如果裁剪区域无效，就返回 `None`。

## 10. sanitize_filename：清理文件名

```python
def sanitize_filename(s, max_len=80):
    s = s.strip()
    s = re.sub(r'[\\/:*?"<>|]', "_", s)
    s = s.replace("\n", " ").replace("\r", " ")
    s = re.sub(r"\s+", " ", s)
    if len(s) > max_len:
        s = s[:max_len]
    return s if s else "EMPTY"
```

二维码解码出来的内容会被用于生成 PTS 裁剪图文件名。

但是文件名不能包含某些特殊字符，比如：

```text
\ / : * ? " < > |
```

这些字符在 Windows 或其他系统中可能导致文件保存失败。

所以这个函数会：

1. 去掉前后空格。
2. 把非法字符替换成 `_`。
3. 把换行变成空格。
4. 把多个空格压缩成一个空格。
5. 限制最大长度。
6. 如果最后为空，就用 `EMPTY`。

## 11. 二维码解码函数

### 11.1 decode_qr_opencv：用 OpenCV 解码

```python
def decode_qr_opencv(img):
    detector = cv2.QRCodeDetector()
    txt, pts, _ = detector.detectAndDecode(img)
    if txt is not None and txt.strip() != "":
        return txt.strip()
    return ""
```

这个函数使用 OpenCV 自带的二维码检测器。

如果成功解码，就返回二维码文本。

如果失败，就返回空字符串 `""`。

### 11.2 decode_qr_pyzbar：用 pyzbar 解码

```python
def decode_qr_pyzbar(img):
    if not PYZBAR_OK:
        return ""
    try:
        rs = zbar_decode(img)
        for r in rs:
            t = r.data.decode("utf-8", errors="ignore").strip()
            if t:
                return t
        return ""
    except Exception:
        return ""
```

这个函数使用 `pyzbar` 解码二维码。

如果 `pyzbar` 不可用，直接返回空。

如果可用：

1. 调用 `zbar_decode(img)`。
2. 遍历解码结果。
3. 把二维码数据按 UTF-8 解码成文本。
4. 返回第一个非空文本。

如果中间报错，也返回空字符串，而不是让程序崩溃。

### 11.3 decode_qr_robust：更稳健的二维码解码

```python
def decode_qr_robust(qr_img):
```

这个函数是二维码解码的主函数。

它的思路是：不要只试一次，而是把二维码图片变成多个版本，逐个尝试解码。

为什么要这样？

因为实际拍照时二维码可能：

- 模糊
- 太小
- 光照不均
- 对比度低
- 有噪声
- 裁剪边缘不理想

所以它会准备多种图像版本：

```python
attempts.append(("orig", qr_img))
```

原图。

```python
gray = cv2.cvtColor(qr_img, cv2.COLOR_BGR2GRAY)
attempts.append(("gray", gray))
```

灰度图。

```python
clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
gray_clahe = clahe.apply(gray)
attempts.append(("clahe", gray_clahe))
```

增强局部对比度后的图。

```python
_, bw_otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
attempts.append(("otsu", bw_otsu))
```

Otsu 自动阈值二值图。

```python
bw_adp = cv2.adaptiveThreshold(...)
attempts.append(("adp", bw_adp))
```

自适应阈值二值图。

然后它还会把这些版本放大：

```python
up2 = cv2.resize(im, None, fx=2.0, fy=2.0, interpolation=cv2.INTER_CUBIC)
up3 = cv2.resize(im, None, fx=3.0, fy=3.0, interpolation=cv2.INTER_CUBIC)
```

也就是放大 2 倍和 3 倍。

最后逐个尝试：

```python
txt = decode_qr_opencv(im_bgr)
if txt:
    return txt
txt2 = decode_qr_pyzbar(im_bgr)
if txt2:
    return txt2
```

先用 OpenCV 解码，如果失败，再用 pyzbar 解码。

如果所有尝试都失败，返回空字符串。

这就是所谓的 robust，也就是更稳健。

## 12. pair_qr_pts：二维码和 PTS 配对

```python
def pair_qr_pts(qr_list, pts_list, parallel_th=PARALLEL_TH, dmax_ratio=DMAX_RATIO,
                alpha=ALPHA, beta=BETA, max_cost=MAX_COST):
```

这个函数是整个文件里最关键的算法之一。

它负责判断：

```text
哪个二维码应该对应哪个 PTS 试纸？
```

### 12.1 为什么需要配对？

一张照片里可能有多个二维码和多个 PTS。

例如：

```text
二维码 A + PTS A
二维码 B + PTS B
二维码 C + PTS C
```

YOLO 只会告诉你：

```text
我找到了 3 个二维码、3 个 PTS
```

但 YOLO 不会直接告诉你哪个二维码对应哪个 PTS。

所以程序要自己配对。

### 12.2 空列表直接返回

```python
if len(qr_list) == 0 or len(pts_list) == 0:
    return []
```

如果没有二维码或没有 PTS，就无法配对。

### 12.3 根据检测范围计算最大允许距离

```python
all_centers = np.array([q["center"] for q in qr_list] + [p["center"] for p in pts_list], dtype=np.float32)
min_xy = all_centers.min(axis=0)
max_xy = all_centers.max(axis=0)
diag = np.linalg.norm(max_xy - min_xy) + 1e-6
dmax = dmax_ratio * diag
```

这里先取出所有二维码和 PTS 的中心点。

然后计算这些目标整体范围的对角线长度 `diag`。

最大允许距离：

```python
dmax = dmax_ratio * diag
```

因为 `DMAX_RATIO = 0.30`，所以最大距离是整体范围对角线的 30%。

这样比写死一个像素距离更灵活：大图、小图都能适应。

### 12.4 创建成本矩阵

```python
n, m = len(qr_list), len(pts_list)
BIG = 1e6
C = np.full((n, m), BIG, dtype=np.float32)
```

如果有 `n` 个 QR 和 `m` 个 PTS，就创建一个 `n x m` 的矩阵。

矩阵里的每个值表示：

```text
某个 QR 和某个 PTS 配对的成本
```

成本越小，越适合配对。

一开始全部填成一个很大的数 `BIG`，表示默认都不适合。

### 12.5 计算每一对 QR-PTS 的成本

```python
for i, q in enumerate(qr_list):
    qx, qy = q["center"]
    for j, p in enumerate(pts_list):
        px, py = p["center"]
        dist = math.hypot(qx - px, qy - py)
        ad = parallel_diff_deg(q["theta"], p["theta"])
```

这里遍历每一个二维码和每一个 PTS 组合。

计算两个指标：

| 指标 | 含义 |
|---|---|
| `dist` | 中心点距离 |
| `ad` | 方向角度差 |

### 12.6 过滤不合格配对

```python
if ad > parallel_th:
    continue
if dist > dmax:
    continue
```

如果角度差超过 10 度，就跳过。

如果距离太远，也跳过。

### 12.7 计算配对成本

```python
d_norm = dist / dmax
a_norm = ad / parallel_th
C[i, j] = alpha * d_norm + beta * a_norm
```

把距离和角度差都归一化，然后加权求和。

成本公式是：

```text
成本 = 0.72 × 距离成本 + 0.28 × 角度成本
```

成本越小，说明越可能是一对。

### 12.8 用匈牙利算法找到整体最优配对

```python
rows, cols = linear_sum_assignment(C)
```

这里使用的是匈牙利算法。

它不是简单地给每个 QR 找最近的 PTS，而是找“整体最优”的一组配对。

举个例子：

如果有 3 个 QR 和 3 个 PTS，算法会尽量让总成本最小，并且保证一个 QR 不会重复配多个 PTS，一个 PTS 也不会重复配多个 QR。

### 12.9 过滤高成本配对

```python
pairs = []
for r, c in zip(rows, cols):
    cost = float(C[r, c])
    if cost >= BIG:
        continue
    if cost > max_cost:
        continue
    pairs.append((r, c, cost))
return pairs
```

即使匈牙利算法给出了配对，也要再检查：

- 成本是不是有效。
- 成本有没有超过 `MAX_COST`。

最后返回：

```python
[(qr_index, pts_index, cost), ...]
```

## 13. yolo_recognize：主业务函数

```python
def yolo_recognize(image_path, temp_dir=None):
```

这是整个文件最重要的函数。

它接收一张大图路径，完成：

```text
读图 -> YOLO 检测 -> 整理检测结果 -> QR/PTS 配对 -> 裁剪 -> 二维码解码 -> 保存 PTS 图 -> 返回 JSON
```

## 14. 检查图片文件是否存在

```python
if not os.path.isfile(image_path):
    return json.dumps({'success': False, 'error': f'图片文件不存在: {image_path}'}, ensure_ascii=False)
```

如果图片路径不存在，直接返回错误。

## 15. 确定临时目录

```python
if temp_dir is None:
    temp_dir = TEMP_CROPS_DIR
os.makedirs(temp_dir, exist_ok=True)
```

如果调用时没有指定临时目录，就用默认的 `temp_crops`。

然后确保这个目录存在。

## 16. 用 OpenCV 读取图片

```python
img = cv2.imread(image_path)
if img is None:
    return json.dumps({'success': False, 'error': '图片读取失败'}, ensure_ascii=False)
```

OpenCV 读取图片后，得到的是一个数组。

如果读不到图片，返回错误。

## 17. 获取 YOLO 模型并预测

```python
model = get_yolo_model()
results = model.predict(source=img, conf=CONF_TH, imgsz=IMGSZ, verbose=False)
```

先拿到已经初始化好的 YOLO 模型。

然后调用 `model.predict()` 进行检测。

参数解释：

| 参数 | 含义 |
|---|---|
| `source=img` | 输入图片 |
| `conf=CONF_TH` | 置信度阈值，当前是 0.6 |
| `imgsz=IMGSZ` | 推理尺寸，当前是 1536 |
| `verbose=False` | 不打印详细日志 |

返回的 `results` 是 YOLO 检测结果列表。

因为这里只传了一张图片，所以取：

```python
result = results[0]
```

## 18. 没有检测到目标的情况

```python
if result.obb is None or len(result.obb) == 0:
    return json.dumps({
        'success': True,
        'total_detections': 0,
        'qr_count': 0,
        'pts_count': 0,
        'pairs': [],
        'unpaired_qr': [],
        'unpaired_pts': [],
        'message': '未检测到任何目标'
    }, ensure_ascii=False)
```

这里的 `obb` 指 oriented bounding box，也就是旋转框。

如果没有任何旋转框，说明 YOLO 没检测到二维码或 PTS。

注意这里 `success` 仍然是 `True`。

为什么？

因为程序运行成功了，只是图片中没有检测到目标。

## 19. 整理 YOLO 检测结果

```python
obb_infos = []
for idx, obb in enumerate(result.obb):
    quad = obb.xyxyxyxy[0].cpu().numpy().reshape(4, 2).astype(np.float32)
    rect = cv2.minAreaRect(quad)
    (cx, cy), _, _ = rect
    theta = long_edge_angle_from_rect(rect)
    cls_id = int(obb.cls[0].item())
    conf = float(obb.conf[0].item())

    obb_infos.append({
        "idx": idx,
        "cls_id": cls_id,
        "conf": conf,
        "quad": quad,
        "rect": rect,
        "center": (cx, cy),
        "theta": theta
    })
```

YOLO 的原始输出比较复杂。这段代码把每个目标整理成更容易使用的字典。

字段解释：

| 字段 | 含义 |
|---|---|
| `idx` | 目标编号 |
| `cls_id` | 类别编号，0 是 QR，1 是 PTS |
| `conf` | YOLO 检测置信度 |
| `quad` | 旋转框四个角点 |
| `rect` | OpenCV 最小外接旋转矩形 |
| `center` | 目标中心点 |
| `theta` | 目标长边方向角度 |

### 19.1 quad 是什么？

```python
quad = obb.xyxyxyxy[0].cpu().numpy().reshape(4, 2).astype(np.float32)
```

`quad` 是一个四边形的 4 个角点。

格式大概是：

```python
[
  [x1, y1],
  [x2, y2],
  [x3, y3],
  [x4, y4]
]
```

### 19.2 rect 是什么？

```python
rect = cv2.minAreaRect(quad)
```

OpenCV 根据四个角点计算一个旋转矩形。

它包含：

```text
中心点、宽高、角度
```

后续 PTS 旋转裁剪会用到它。

## 20. 分离 QR 和 PTS

```python
qr_list = [x for x in obb_infos if x["cls_id"] == CLS_QR]
pts_list = [x for x in obb_infos if x["cls_id"] == CLS_PTS]
```

这两行把所有检测目标分成两类：

- `qr_list`：所有二维码。
- `pts_list`：所有 PTS。

## 21. QR 或 PTS 缺失的情况

```python
if len(qr_list) == 0 or len(pts_list) == 0:
    return json.dumps({
        'success': True,
        'total_detections': len(obb_infos),
        'qr_count': len(qr_list),
        'pts_count': len(pts_list),
        'pairs': [],
        'unpaired_qr': list(range(len(qr_list))),
        'unpaired_pts': list(range(len(pts_list))),
        'message': 'QR或PTS缺失，无法匹配'
    }, ensure_ascii=False)
```

如果只检测到二维码，没有 PTS，无法配对。

如果只检测到 PTS，没有二维码，也无法配对。

这时返回检测数量，但配对结果为空。

## 22. 调用配对算法

```python
pairs = pair_qr_pts(qr_list, pts_list)
```

这一步得到 QR 和 PTS 的配对关系。

返回格式类似：

```python
[
  (0, 0, 0.1834),
  (1, 1, 0.2451)
]
```

意思是：

| 元素 | 含义 |
|---|---|
| 第一个数字 | QR 在 `qr_list` 里的索引 |
| 第二个数字 | PTS 在 `pts_list` 里的索引 |
| 第三个数字 | 匹配成本，越小越好 |

## 23. 初始化配对记录

```python
paired_qr_indices = set()
paired_pts_indices = set()
pair_results = []
now_ts = time.strftime("%Y%m%d%H%M%S")
```

| 变量 | 作用 |
|---|---|
| `paired_qr_indices` | 记录哪些 QR 已经成功配对 |
| `paired_pts_indices` | 记录哪些 PTS 已经成功配对 |
| `pair_results` | 保存最终配对结果 |
| `now_ts` | 当前时间戳，用于生成文件名 |

时间戳格式是：

```text
年月日时分秒
```

例如：

```text
20260702123045
```

## 24. 遍历每一对 QR-PTS

```python
for k, (qi, pi, cost) in enumerate(pairs, start=1):
    q = qr_list[qi]
    p = pts_list[pi]
    paired_qr_indices.add(qi)
    paired_pts_indices.add(pi)
```

`k` 是第几对，从 1 开始。

`qi` 是 QR 的索引。

`pi` 是 PTS 的索引。

`cost` 是匹配成本。

这几行代码把当前 QR 和 PTS 取出来，并记录它们已经被配对。

## 25. 裁剪二维码

```python
qr_w, qr_h = CLASS_SIZES.get(CLS_QR, (900, 900))
qr_crop = perspective_crop(img, q["quad"], out_size=(qr_w, qr_h), margin_ratio=QR_MARGIN_RATIO)
if qr_crop is None or qr_crop.size == 0:
    continue
```

这里先得到二维码输出尺寸：

```text
900 x 900
```

然后调用 `perspective_crop()` 对二维码做透视裁剪。

如果裁剪失败，就跳过这一对。

## 26. 裁剪 PTS

```python
pts_crop = crop_by_rect_rotated(img, p["rect"])
if pts_crop is None:
    continue
```

这里对 PTS 做旋转裁剪。

如果裁剪失败，就跳过这一对。

然后：

```python
pts_w, pts_h = CLASS_SIZES.get(CLS_PTS, (200, 600))
pts_final = cv2.resize(pts_crop, (pts_w, pts_h), interpolation=cv2.INTER_CUBIC)
```

把 PTS 裁剪图统一缩放为：

```text
宽 200，高 600
```

这个尺寸和 `recognize.py` 的预处理逻辑有关。后续分类模型会基于这样的长条 PTS 图继续处理。

## 27. 解码二维码

```python
qr_text = decode_qr_robust(qr_crop)
qr_decode_success = qr_text != ""
if not qr_decode_success:
    qr_text = "DECODE_FAIL"
```

这里尝试从二维码裁剪图中解出文本。

如果成功：

```python
qr_text = "No. 1"
qr_decode_success = True
```

如果失败：

```python
qr_text = "DECODE_FAIL"
qr_decode_success = False
```

这个 `qr_text` 后续会显示成样本 ID。

## 28. 生成安全文件名

```python
safe_text = sanitize_filename(qr_text, max_len=60)
```

二维码内容可能包含不适合文件名的字符，所以先清理。

例如：

```text
No. 1/ABC
```

可能变成：

```text
No. 1_ABC
```

## 29. 保存 PTS 裁剪图

```python
pts_filename = f"PTS_pair{k}_{safe_text}_{now_ts}.jpg"
pts_save_path = os.path.join(temp_dir, pts_filename)
cv2.imwrite(pts_save_path, pts_final)
```

这里生成一个文件名，例如：

```text
PTS_pair1_No.1_20260702123045.jpg
```

然后保存到临时目录。

`cv2.imwrite()` 负责真正写入图片文件。

保存这张 PTS 裁剪图的目的：

前端接下来要把它传给 `/api/recognize`，让分类模型判断 positive/negative。

## 30. 保存当前配对结果

```python
pair_results.append({
    'pair_id': k,
    'qr_text': qr_text,
    'qr_decode_success': qr_decode_success,
    'qr_confidence': round(q["conf"], 4),
    'pts_confidence': round(p["conf"], 4),
    'match_cost': round(cost, 4),
    'pts_image_path': pts_save_path,
    'pts_image_url': f"/api/crops/{pts_filename}",
    'qr_center': [round(q["center"][0], 2), round(q["center"][1], 2)],
    'pts_center': [round(p["center"][0], 2), round(p["center"][1], 2)]
})
```

字段解释：

| 字段 | 含义 |
|---|---|
| `pair_id` | 第几对 |
| `qr_text` | 二维码解码文本 |
| `qr_decode_success` | 二维码是否解码成功 |
| `qr_confidence` | YOLO 检测二维码的置信度 |
| `pts_confidence` | YOLO 检测 PTS 的置信度 |
| `match_cost` | QR 和 PTS 的匹配成本，越小越好 |
| `pts_image_path` | PTS 裁剪图在服务器上的实际路径 |
| `pts_image_url` | 前端访问 PTS 裁剪图的 URL |
| `qr_center` | 二维码中心点坐标 |
| `pts_center` | PTS 中心点坐标 |

其中最重要的是：

```python
pts_image_url
```

前端会用这个 URL 获取裁剪图。

## 31. 找出未配对目标

```python
unpaired_qr = [i for i in range(len(qr_list)) if i not in paired_qr_indices]
unpaired_pts = [i for i in range(len(pts_list)) if i not in paired_pts_indices]
```

这些代码找出没有成功配对的 QR 和 PTS。

例如：

```python
unpaired_qr = [2]
unpaired_pts = []
```

表示第 3 个二维码没有配到 PTS。

## 32. 设置提示信息

```python
message = ""
if len(pairs) == 0:
    message = "未得到有效匹配"
elif len(pair_results) == 0:
    message = "配对存在但裁剪失败"
```

如果根本没有配对，提示：

```text
未得到有效匹配
```

如果配对算法找到了配对，但裁剪失败，提示：

```text
配对存在但裁剪失败
```

如果一切正常，`message` 就是空字符串。

## 33. 返回最终 YOLO 结果

```python
return json.dumps({
    'success': True,
    'total_detections': len(obb_infos),
    'qr_count': len(qr_list),
    'pts_count': len(pts_list),
    'pairs': pair_results,
    'unpaired_qr': unpaired_qr,
    'unpaired_pts': unpaired_pts,
    'message': message
}, ensure_ascii=False)
```

最终返回一个 JSON 字符串。

字段解释：

| 字段 | 含义 |
|---|---|
| `success` | 本次处理是否成功 |
| `total_detections` | YOLO 总共检测到多少目标 |
| `qr_count` | 检测到多少二维码 |
| `pts_count` | 检测到多少 PTS |
| `pairs` | 成功配对并裁剪的结果 |
| `unpaired_qr` | 未配对的二维码索引 |
| `unpaired_pts` | 未配对的 PTS 索引 |
| `message` | 额外提示信息 |

## 34. cleanup_temp_crops：清理临时裁剪图

```python
def cleanup_temp_crops(temp_dir=None):
```

这个函数负责删除过期的临时裁剪图片。

### 34.1 确定目录

```python
if temp_dir is None:
    temp_dir = TEMP_CROPS_DIR
if not os.path.exists(temp_dir):
    return
```

如果没有指定目录，就使用默认 `temp_crops`。

如果目录不存在，直接返回。

### 34.2 遍历目录中文件

```python
now = time.time()
for f in os.listdir(temp_dir):
    fp = os.path.join(temp_dir, f)
```

取当前时间，然后遍历临时目录中的文件。

### 34.3 判断文件是否过期

```python
if os.path.isfile(fp) and (now - os.path.getmtime(fp)) > TEMP_FILE_MAX_AGE:
```

这里判断：

1. 它是不是文件。
2. 它的最后修改时间距离现在是否超过 3600 秒。

超过 1 小时就认为过期。

### 34.4 删除文件

```python
try:
    os.unlink(fp)
except OSError:
    pass
```

尝试删除文件。

如果删除失败，比如文件正在被占用，就忽略错误，不让程序崩溃。

在 `app.py` 中，服务会在每个请求开始前同步调用这个函数，不再启动后台清理线程。

## 35. 一张大图从输入到输出的完整流程

下面用流程串起来：

### 第一步：前端上传图片

用户拍照或选择图片后，前端把图片发给：

```text
POST /api/yolo-recognize
```

### 第二步：app.py 临时保存图片

`app.py` 把 base64 图片写成临时 jpg 文件。

### 第三步：调用 yolo_recognize

```python
yolo_recognize(tmp.name)
```

### 第四步：读取原图

`cv2.imread()` 读取图片。

### 第五步：YOLO 检测

YOLO 找出：

- 二维码旋转框
- PTS 旋转框

### 第六步：整理检测框

把 YOLO 输出转换成：

- 类别
- 置信度
- 四个角点
- 中心点
- 角度

### 第七步：分成 QR 和 PTS

把检测目标分成：

- `qr_list`
- `pts_list`

### 第八步：QR 和 PTS 配对

根据距离和角度，用匈牙利算法找到最优配对。

### 第九步：裁剪二维码

对二维码做透视裁剪，得到更容易解码的二维码图。

### 第十步：解码二维码

尝试用 OpenCV 和 pyzbar 解码二维码。

### 第十一步：裁剪 PTS

对 PTS 做旋转裁剪，并统一缩放成 `200 x 600`。

### 第十二步：保存 PTS 裁剪图

保存到 `temp_crops` 目录。

### 第十三步：返回结果

返回每一对样本的信息，包括：

- 样本 ID
- PTS 裁剪图 URL
- 检测置信度
- 匹配成本
- 中心点坐标

### 第十四步：前端继续分类

前端拿着 PTS 裁剪图 URL，继续调用 `/api/recognize` 做 positive/negative 分类。

## 36. 用简单语言总结主要算法

这个文件的核心逻辑可以用一句话概括：

```text
先用 YOLO 找出二维码和 PTS，再根据位置和角度把它们配成对，最后裁剪出 PTS 小图交给分类模型。
```

配对依据是：

1. 二维码和 PTS 的中心距离不能太远。
2. 二维码和 PTS 的方向要大致平行。
3. 多个目标同时存在时，使用匈牙利算法做整体最优匹配。

二维码解码依据是：

1. 先把二维码裁剪拉正。
2. 尝试原图、灰度图、增强图、二值图、放大图等多个版本。
3. 先用 OpenCV 解码，再尝试 pyzbar。

PTS 裁剪依据是：

1. 根据旋转矩形把图像转正。
2. 从转正后的图像中裁出长条 PTS。
3. 缩放到固定尺寸 `200 x 600`。

## 37. 对编程小白最重要的几个概念

### 37.1 YOLO 是什么？

YOLO 是一种目标检测模型。

它能告诉程序：

```text
图片里有什么目标、目标在哪里、目标属于什么类别、模型有多确定
```

在这个项目中，YOLO 负责检测：

- QR 二维码
- PTS 试纸

### 37.2 OBB 是什么？

OBB 是 oriented bounding box，意思是旋转框。

普通检测框是横平竖直的矩形。

旋转框可以跟着目标一起倾斜，更适合检测拍照场景里的二维码和长条试纸。

### 37.3 为什么需要配对？

因为一张图片里可能有多个二维码和多个 PTS。

程序必须知道：

```text
哪个二维码对应哪个 PTS
```

否则样本编号和检测结果会对不上。

### 37.4 为什么要裁剪？

YOLO 只负责找到位置。

后续分类模型 `recognize.py` 需要的是单张 PTS 小图。

所以必须把大图中的 PTS 区域裁剪出来。

### 37.5 为什么要解码二维码？

二维码里包含样本编号或样本信息。

检测结果表格中的 `Sample ID` 就来自二维码内容。

## 38. 当前文件中值得注意的点

### 38.1 YOLO 模型只加载一次

`_yolo_model` 是全局变量。

`init_yolo_model()` 只在 `_yolo_model is None` 时加载模型。

这比每次识别都重新加载模型更快。

### 38.2 PTS 裁剪图会临时保存

PTS 裁剪图保存到：

```text
temp_crops
```

前端需要通过 `/api/crops/...` 读取这些图，再交给分类接口。

### 38.3 临时文件 1 小时后清理

`TEMP_FILE_MAX_AGE = 3600`

表示裁剪图超过 1 小时后会被清理。

### 38.4 二维码解码失败不一定导致整对失败

如果二维码解码失败，代码会设置：

```python
qr_text = "DECODE_FAIL"
qr_decode_success = False
```

但仍然会保存 PTS 裁剪图，并把配对结果返回。

不过前端代码里会跳过二维码解码失败的 pair，不继续分类。

### 38.5 `pts_image_path` 暴露了服务器本地路径

返回结果中包含：

```python
pts_image_path
```

这是服务器本地文件路径。

前端真正需要的是：

```python
pts_image_url
```

用于论文演示一般看不到这个字段；但如果做正式线上产品，通常不建议把服务器真实路径返回给前端。

## 39. 如果以后要修改功能，通常改哪里

| 需求 | 主要修改位置 |
|---|---|
| 更换 YOLO 模型文件 | `DEFAULT_MODEL_PATH` 或 `app.py` 中传入的模型路径 |
| 调整检测置信度 | `CONF_TH` |
| 调整 YOLO 推理尺寸 | `IMGSZ` |
| 修改类别编号 | `CLS_QR`、`CLS_PTS` |
| 修改二维码裁剪尺寸 | `CLASS_SIZES[CLS_QR]` |
| 修改 PTS 裁剪尺寸 | `CLASS_SIZES[CLS_PTS]` |
| 调整二维码裁剪外扩 | `QR_MARGIN_RATIO` |
| 调整配对距离限制 | `DMAX_RATIO` |
| 调整配对角度限制 | `PARALLEL_TH` |
| 调整距离和角度权重 | `ALPHA`、`BETA` |
| 调整最大匹配成本 | `MAX_COST` |
| 修改临时文件保存目录 | `TEMP_CROPS_DIR` |
| 修改临时文件保留时间 | `TEMP_FILE_MAX_AGE` |
| 增强二维码解码 | `decode_qr_robust()` |
| 修改 PTS 裁剪方式 | `crop_by_rect_rotated()` |

## 40. 小结

`yolo_recognize.py` 是这个项目中负责“从大图中找样本并裁剪”的核心文件。

它完成的工作非常关键：

1. 找到二维码。
2. 找到 PTS。
3. 判断二维码和 PTS 的对应关系。
4. 解码二维码，得到样本 ID。
5. 裁剪 PTS，生成分类模型需要的小图。
6. 返回前端可以继续处理的结构化结果。

它本身不负责判断 positive/negative，但没有它，后面的分类模型就不知道该识别哪一段 PTS，也不知道结果应该对应哪个样本编号。

一句话总结：

```text
yolo_recognize.py 负责把一张复杂的大图，拆成一组可以继续分类的“样本编号 + PTS 小图”。
```
