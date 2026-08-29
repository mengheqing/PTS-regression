# recognize.py 详细解读

这份文档用于解释项目根目录下的 `recognize.py`。我会尽量用编程小白能理解的方式来讲：这个文件负责什么、每个函数做什么、图片是怎样一步步变成 `positive` 或 `negative` 结果的。

## 1. recognize.py 在整个项目中的角色

`recognize.py` 是这个项目里的“PTS 阴阳性分类模块”。

整个网页程序有两步 AI 识别：

1. `yolo_recognize.py`：先从原始大图里找到二维码和 PTS 试纸，并把 PTS 区域裁剪出来。
2. `recognize.py`：再对裁剪出来的单张 PTS 图片进行分类，判断它是 `negative` 还是 `positive`。

所以 `recognize.py` 不是用来检测大图里有哪些物体的，它只处理“已经裁剪好的 PTS 小图”。

可以把它理解成一个专门做二分类的判断器：

```text
输入：一张 PTS 裁剪图
输出：negative 或 positive，以及对应概率
```

在网页识别流程里，`app.py` 会调用它：

```python
result_json = recognize(tmp.name)
```

这里的 `tmp.name` 就是一张临时保存的 PTS 图片路径。

## 2. 这个文件最终输出什么

`recognize.py` 最终会返回一个 JSON 字符串。

大致格式如下：

```json
{
  "success": true,
  "image_path": "xxx.jpg",
  "predicted_class": "positive",
  "predicted_label": 1,
  "confidence": 0.982341,
  "probabilities": {
    "negative": 0.017659,
    "positive": 0.982341
  },
  "models": [
    {
      "model_name": "model_densenet121",
      "seed": 788455529,
      "predicted_class": "positive",
      "fold_predictions": ["positive", "positive", "positive", "positive", "positive"]
    }
  ]
}
```

网页前端主要关心：

- `success`：识别是否成功。
- `predicted_class`：最终类别，`negative` 或 `positive`。
- `confidence`：置信度，可以理解成模型对结果的把握程度。
- `probabilities`：两个类别各自的概率。

## 3. 导入模块

文件开头是：

```python
import os
import re
import json
import glob
from collections import defaultdict
```

这些是 Python 标准库。

| 模块 | 作用 |
|---|---|
| `os` | 处理路径、判断文件是否存在、取文件名等 |
| `re` | 正则表达式，用来从模型文件名中提取信息 |
| `json` | 把 Python 字典转换成 JSON 字符串 |
| `glob` | 扫描文件夹中的 `.pth` 模型文件 |
| `defaultdict` | 更方便地把模型文件按组分类 |

接着是：

```python
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.amp import autocast
import torchvision.transforms as transforms
import timm
```

这些是深度学习和图像处理相关库。

| 模块 | 作用 |
|---|---|
| `numpy` | 做一些数组和数学计算，比如统计平均概率 |
| `PIL.Image` | 读取图片 |
| `torch` | PyTorch 深度学习框架 |
| `torch.nn` | PyTorch 神经网络模块 |
| `autocast` | 自动混合精度推理，用于 GPU 加速 |
| `torchvision.transforms` | 图片预处理工具 |
| `timm` | 一个常用的图像模型库，用来创建 DenseNet、ResNet、EfficientNet 等模型 |

## 4. 类别名称

```python
CLASS_NAMES = ['negative', 'positive']
```

这行定义了模型输出数字和类别名称之间的对应关系。

| 模型输出编号 | 类别名称 |
|---|---|
| `0` | `negative` |
| `1` | `positive` |

神经网络最终通常输出的是数字编号，不是文字。这里用 `CLASS_NAMES` 把数字转成人能读懂的类别。

例如：

```python
CLASS_NAMES[0]  # negative
CLASS_NAMES[1]  # positive
```

## 5. parse_model_path：解析模型文件名

函数代码：

```python
def parse_model_path(model_path):
    filename = os.path.basename(model_path)
    pattern = r'best_(.+)_fold(\d+)_seed(\d+)_(\d+_\d+)\.pth'
    match = re.search(pattern, filename)
    if not match:
        return None
    return {
        'model_name': match.group(1),
        'fold': int(match.group(2)),
        'seed': int(match.group(3)),
        'timestamp': match.group(4),
        'path': model_path
    }
```

这个函数的作用是：从模型文件名中提取模型信息。

当前 `model` 文件夹里有 5 个模型文件，名字类似：

```text
best_model_densenet121_fold1_seed788455529_20260626_145109.pth
best_model_densenet121_fold2_seed788455529_20260626_145109.pth
best_model_densenet121_fold3_seed788455529_20260626_145109.pth
best_model_densenet121_fold4_seed788455529_20260626_145109.pth
best_model_densenet121_fold5_seed788455529_20260626_145109.pth
```

这个文件名不是随便起的，它包含很多信息：

| 文件名片段 | 含义 |
|---|---|
| `best_` | 表示这是训练过程中保存的最佳模型 |
| `model_densenet121` | 模型架构名称 |
| `fold1` | 第几个 fold，也就是第几折模型 |
| `seed788455529` | 随机种子 |
| `20260626_145109` | 时间戳 |
| `.pth` | PyTorch 模型权重文件 |

正则表达式：

```python
pattern = r'best_(.+)_fold(\d+)_seed(\d+)_(\d+_\d+)\.pth'
```

可以把这个文件名拆成：

```python
{
    "model_name": "model_densenet121",
    "fold": 1,
    "seed": 788455529,
    "timestamp": "20260626_145109",
    "path": "model/xxx.pth"
}
```

如果文件名不符合这个规则，就返回 `None`，表示这个文件不参与识别。

## 6. normalize_model_name：规范化模型名称

函数代码：

```python
def normalize_model_name(model_name):
    if model_name.startswith('model_'):
        model_name = model_name[6:]
    name_map = {
        'mobilenetv3_large': 'mobilenetv3_large_100',
        'mobilenetv3_small': 'mobilenetv3_small_100',
        'densenet121': 'densenet121',
        'resnet50': 'resnet50',
        'efficientnet_b0': 'efficientnet_b0',
        'swin_tiny_patch4_window7_224': 'swin_tiny_patch4_window7_224',
    }
    return name_map.get(model_name, model_name)
```

这个函数的作用是：把训练时保存的模型名称转换成 `timm` 能识别的模型名称。

当前模型文件名里写的是：

```text
model_densenet121
```

但是 `timm.create_model()` 认识的是：

```text
densenet121
```

所以这里先去掉开头的 `model_`：

```python
if model_name.startswith('model_'):
    model_name = model_name[6:]
```

`model_name[6:]` 的意思是从第 6 个字符之后开始取，也就是去掉 `model_`。

举例：

```text
model_densenet121 -> densenet121
```

然后通过 `name_map` 做进一步映射。

比如：

```text
mobilenetv3_large -> mobilenetv3_large_100
```

这是因为某些模型在训练脚本里可能叫一个名字，但在 `timm` 库里叫另一个更标准的名字。

## 7. get_input_size：确定模型输入图片尺寸

函数代码：

```python
def get_input_size(model_name):
    model_name = normalize_model_name(model_name)
    model_lower = model_name.lower()
    if 'swin' in model_lower:
        if '224' in model_name:
            return 224
        elif '256' in model_name:
            return 256
        elif '384' in model_name:
            return 384
    if 'vit' in model_lower:
        if '224' in model_name:
            return 224
        elif '384' in model_name:
            return 384
        elif '512' in model_name:
            return 512
    if 'beit' in model_lower or 'deit' in model_lower:
        if '224' in model_name:
            return 224
        elif '384' in model_name:
            return 384
    return 256
```

神经网络通常要求输入图片是固定大小。

例如：

- 有些模型需要 `224 x 224`。
- 有些模型需要 `256 x 256`。
- 有些模型需要 `384 x 384`。

这个函数就是根据模型名称推测应该把图片缩放成多大。

当前项目里的模型是：

```text
model_densenet121
```

它不属于 Swin、ViT、BEiT、DeiT 这些 Transformer 模型，所以最后会走默认：

```python
return 256
```

也就是说，当前 PTS 图片最终会被处理成：

```text
256 x 256
```

再送进 DenseNet121 模型。

## 8. create_model：创建模型结构

函数代码：

```python
def create_model(model_name, device, img_size, state_dict=None):
```

这个函数负责创建神经网络模型。

要理解这一点，需要先知道：`.pth` 文件一般只保存模型参数，也就是权重，不一定完整保存模型结构。

可以类比成：

- 模型结构：一台机器的设计图。
- 模型权重：机器每个零件调到什么参数。

运行时需要先创建一台同样结构的机器，然后把训练好的权重装进去。

### 8.1 规范化模型名称

```python
model_name = normalize_model_name(model_name)
```

例如：

```text
model_densenet121 -> densenet121
```

### 8.2 设置模型参数

```python
model_kwargs = {
    'pretrained': False,
    'num_classes': 2,
    'drop_rate': 0.0,
}
```

解释如下：

| 参数 | 含义 |
|---|---|
| `pretrained=False` | 不加载网上预训练权重，因为我们后面会加载自己的 `.pth` |
| `num_classes=2` | 输出类别数是 2，即 negative 和 positive |
| `drop_rate=0.0` | 推理时不使用额外 dropout 设置 |

### 8.3 某些模型需要额外传入图片尺寸

```python
if any(x in model_name.lower() for x in ['swin', 'vit', 'beit', 'deit']):
    model_kwargs['img_size'] = img_size
```

Swin、ViT、BEiT、DeiT 这类模型对输入图片尺寸更敏感，所以创建模型时要告诉它图片大小。

当前 DenseNet121 不走这一步。

### 8.4 用 timm 创建模型

```python
model = timm.create_model(model_name, **model_kwargs)
```

这行真正创建模型结构。

对于当前项目，相当于创建：

```python
densenet121
```

并设置输出类别数为 2。

### 8.5 适配训练时可能包了一层 Dropout 的分类头

后面这一大段代码比较专业：

```python
if state_dict is not None:
    has_wrapped_fc = any('fc.1.weight' in k for k in state_dict.keys())
    has_wrapped_classifier = any('classifier.1.weight' in k for k in state_dict.keys())
    has_wrapped_head = any('head.1.weight' in k for k in state_dict.keys())

    if has_wrapped_fc and hasattr(model, 'fc'):
        in_features = model.fc.in_features
        model.fc = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(in_features, 2))
    elif has_wrapped_classifier and hasattr(model, 'classifier'):
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(in_features, 2))
    elif has_wrapped_head and hasattr(model, 'head'):
        in_features = model.head.in_features
        model.head = nn.Sequential(nn.Dropout(p=0.5), nn.Linear(in_features, 2))
```

小白可以这样理解：

不同模型的“最后分类层”名字可能不同。

有的叫：

- `fc`
- `classifier`
- `head`

而训练时，你朋友可能把最后分类层改成了这种结构：

```text
Dropout + Linear
```

也就是先随机丢弃一部分特征，再输出 2 个类别。

如果现在创建出来的模型结构和训练时保存的结构不一致，加载 `.pth` 权重会失败。

所以这段代码会检查 `.pth` 里的参数名字：

- 如果看到 `fc.1.weight`，说明训练时的 `fc` 是一个包含多层的结构。
- 如果看到 `classifier.1.weight`，说明训练时的 `classifier` 是一个包含多层的结构。
- 如果看到 `head.1.weight`，说明训练时的 `head` 是一个包含多层的结构。

然后它会把当前模型的最后分类头改成一样的结构：

```python
nn.Sequential(nn.Dropout(p=0.5), nn.Linear(in_features, 2))
```

这样才能顺利加载训练好的权重。

### 8.6 把模型放到计算设备上

```python
return model.to(device)
```

`device` 可能是：

- CPU
- GPU，也就是 CUDA

如果电脑或服务器有可用显卡，模型会放到 GPU 上，速度更快。

## 9. build_inference_transform：图片预处理

函数代码：

```python
def build_inference_transform(img_size):
    return transforms.Compose([
        transforms.Resize((600, 200)),
        transforms.Pad((28, 0, 28, 0), fill=0),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
```

这个函数定义了图片送进模型前要做的处理。

神经网络不能直接理解普通图片文件。图片需要先变成模型训练时熟悉的格式。

这段处理流程按顺序执行：

### 9.1 第一次缩放

```python
transforms.Resize((600, 200))
```

把图片缩放成：

```text
高度 600，宽度 200
```

注意 PyTorch 这里的写法是 `(height, width)`。

这说明模型训练时很可能是按照 PTS 试纸的长条形状来处理图片的。

### 9.2 左右补黑边

```python
transforms.Pad((28, 0, 28, 0), fill=0)
```

给图片加边框。

`(28, 0, 28, 0)` 的意思通常是：

```text
左边补 28 像素
上边补 0 像素
右边补 28 像素
下边补 0 像素
```

`fill=0` 表示用黑色填充。

原来宽度是 200，左右各加 28 后，宽度变成：

```text
200 + 28 + 28 = 256
```

高度仍然是 600。

### 9.3 第二次缩放成模型输入尺寸

```python
transforms.Resize((img_size, img_size))
```

当前 DenseNet121 的 `img_size` 是 256，所以这一步会把图片变成：

```text
256 x 256
```

### 9.4 转成张量

```python
transforms.ToTensor()
```

把图片从 PIL 图片格式转换成 PyTorch 可以处理的 Tensor。

Tensor 可以简单理解成多维数字数组。

图片对模型来说，本质上就是一堆像素数字。

### 9.5 标准化

```python
transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
```

这一步是图像模型中非常常见的操作。

它会对 RGB 三个通道分别做标准化。

简单理解：把图片像素调整到模型更熟悉的数值范围。

这组 `mean` 和 `std` 是 ImageNet 常用标准化参数，很多预训练图像模型都用它。

## 10. _scan_model_dir：扫描模型目录

函数代码：

```python
def _scan_model_dir(model_dir):
    all_pth = glob.glob(os.path.join(model_dir, '**', '*.pth'), recursive=True)
    groups = defaultdict(list)
    for pth_path in all_pth:
        info = parse_model_path(pth_path)
        if info is None:
            continue
        key = (info['model_name'], info['seed'])
        groups[key].append(info['path'])

    for key in groups:
        groups[key] = sorted(groups[key])

    complete_groups = {}
    for key, fold_list in groups.items():
        if len(fold_list) == 5:
            complete_groups[key] = fold_list

    return complete_groups
```

这个函数负责在 `model` 文件夹里找模型文件，并按 5-fold 分组。

### 10.1 找出所有 .pth 文件

```python
all_pth = glob.glob(os.path.join(model_dir, '**', '*.pth'), recursive=True)
```

这行代码会递归扫描 `model_dir` 下所有 `.pth` 文件。

`recursive=True` 表示不仅看当前文件夹，也看子文件夹。

### 10.2 创建分组容器

```python
groups = defaultdict(list)
```

这个变量用于保存模型分组。

当前模型文件会被分到同一组：

```python
('model_densenet121', 788455529)
```

其中：

- `model_densenet121` 是模型名。
- `788455529` 是随机种子。

### 10.3 逐个解析模型文件

```python
for pth_path in all_pth:
    info = parse_model_path(pth_path)
    if info is None:
        continue
    key = (info['model_name'], info['seed'])
    groups[key].append(info['path'])
```

这段代码会：

1. 拿到一个 `.pth` 文件路径。
2. 用 `parse_model_path()` 解析文件名。
3. 如果解析失败，就跳过。
4. 如果解析成功，就按 `(model_name, seed)` 分组。

为什么不按 `fold` 分组？

因为一个完整的模型组应该包含：

```text
fold1, fold2, fold3, fold4, fold5
```

这些 fold 属于同一个模型名和同一个 seed。

### 10.4 排序

```python
for key in groups:
    groups[key] = sorted(groups[key])
```

这一步把每组里的模型路径排序。

这样 fold1 到 fold5 的顺序更稳定。

### 10.5 只保留完整的 5-fold 模型组

```python
complete_groups = {}
for key, fold_list in groups.items():
    if len(fold_list) == 5:
        complete_groups[key] = fold_list
```

这一步非常关键。

代码只接受“刚好有 5 个模型文件”的分组。

如果某个模型只找到 4 个 fold，或者文件名不规范导致识别不到某个 fold，它就不会被用于识别。

当前项目的 `model` 文件夹中正好有 5 个模型文件：

```text
fold1
fold2
fold3
fold4
fold5
```

所以它能组成一个完整模型组。

## 11. recognize：主识别函数

函数定义：

```python
def recognize(image_path, model_dir='model', device=None, ensemble_mode='soft'):
```

这是整个文件最重要的函数。

它的作用是：

```text
读取一张图片 -> 加载模型 -> 预处理图片 -> 5 个模型分别预测 -> 集成结果 -> 返回 JSON
```

参数解释：

| 参数 | 默认值 | 含义 |
|---|---|---|
| `image_path` | 无 | 要识别的图片路径 |
| `model_dir` | `model` | 模型权重文件夹 |
| `device` | `None` | 用 CPU 还是 GPU，默认自动判断 |
| `ensemble_mode` | `soft` | 集成方式，默认用概率平均 |

## 12. 检查图片是否存在

```python
if not os.path.isfile(image_path):
    return json.dumps({
        'success': False,
        'error': f'图片文件不存在: {image_path}'
    }, ensure_ascii=False, indent=2)
```

如果传进来的图片路径不存在，就直接返回错误。

例如：

```json
{
  "success": false,
  "error": "图片文件不存在: xxx.jpg"
}
```

这样可以避免后面读取图片时报更难懂的错误。

## 13. 自动选择 CPU 或 GPU

```python
if device is None:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
```

这行代码会自动判断当前电脑有没有可用 GPU。

如果有：

```text
device = cuda
```

如果没有：

```text
device = cpu
```

通俗理解：

- GPU 速度更快，适合深度学习推理。
- CPU 也能运行，只是可能慢一些。

## 14. 扫描模型目录

```python
model_groups = _scan_model_dir(model_dir)
if not model_groups:
    return json.dumps({
        'success': False,
        'error': f'未在 {model_dir} 中找到完整的 5-fold 模型'
    }, ensure_ascii=False, indent=2)
```

这里调用 `_scan_model_dir()` 找完整的 5-fold 模型组。

如果找不到，说明 `model` 文件夹里没有符合命名规则、且数量完整的模型文件，就返回错误。

这也是为什么模型文件名很重要。

## 15. 加载图片

```python
try:
    image = Image.open(image_path).convert('RGB')
except Exception as e:
    return json.dumps({
        'success': False,
        'error': f'图片加载失败: {str(e)}'
    }, ensure_ascii=False, indent=2)
```

这一步用 PIL 打开图片。

`.convert('RGB')` 表示把图片统一转换成 RGB 三通道。

为什么要这样？

因为有些图片可能是：

- 灰度图
- 带透明通道的 PNG
- 其他颜色格式

而大多数图像分类模型期望输入是 RGB 三通道。

如果图片打不开，就返回“图片加载失败”。

## 16. all_results：保存每个模型组结果

```python
all_results = []
```

这个列表用于保存每个模型组的识别结果。

当前项目只有一组 DenseNet121 的 5-fold 模型，所以一般只会有一个结果。

但代码写得更通用：如果以后 `model` 文件夹里放了多组完整 5-fold 模型，它也能处理多组。

## 17. 遍历每个 5-fold 模型组

```python
for (model_name, seed), model_paths in model_groups.items():
```

这里开始对每个模型组做识别。

当前项目相当于：

```python
model_name = "model_densenet121"
seed = 788455529
model_paths = [
    "fold1.pth",
    "fold2.pth",
    "fold3.pth",
    "fold4.pth",
    "fold5.pth"
]
```

## 18. 确定输入尺寸并预处理图片

```python
img_size = get_input_size(model_name)
transform = build_inference_transform(img_size)
input_tensor = transform(image).unsqueeze(0).to(device)
```

逐行解释：

```python
img_size = get_input_size(model_name)
```

当前 DenseNet121 得到 `img_size = 256`。

```python
transform = build_inference_transform(img_size)
```

创建图片预处理流程。

```python
input_tensor = transform(image)
```

对图片执行预处理。

```python
.unsqueeze(0)
```

增加一个 batch 维度。

模型通常不直接吃“一张图片”，而是吃“一批图片”。即使只有一张，也要包装成一批。

可以理解成：

```text
原来：图片
现在：包含 1 张图片的小批次
```

```python
.to(device)
```

把图片数据放到 CPU 或 GPU 上，和模型所在设备一致。

## 19. 判断是否使用 CUDA

```python
use_cuda = device.type == 'cuda'
amp_device_type = 'cuda' if use_cuda else 'cpu'
```

这里判断当前是否使用 GPU。

后面 `autocast` 会用到这个信息。

## 20. 加载 5 个 fold 模型

```python
models_list = []
for pth_path in model_paths:
    state_dict = torch.load(pth_path, map_location=device, weights_only=True)
    model = create_model(model_name, device, img_size, state_dict)
    model.load_state_dict(state_dict)
    model.eval()
    models_list.append(model)
```

这是加载模型的核心。

### 20.1 创建空列表

```python
models_list = []
```

用于保存 5 个模型。

### 20.2 读取 .pth 权重文件

```python
state_dict = torch.load(pth_path, map_location=device, weights_only=True)
```

`torch.load()` 读取模型权重。

参数解释：

| 参数 | 含义 |
|---|---|
| `pth_path` | 模型文件路径 |
| `map_location=device` | 把模型权重加载到 CPU 或 GPU |
| `weights_only=True` | 只加载权重，安全性和清晰度更好 |

### 20.3 创建模型结构

```python
model = create_model(model_name, device, img_size, state_dict)
```

先创建模型结构，例如 DenseNet121。

### 20.4 加载训练好的参数

```python
model.load_state_dict(state_dict)
```

把 `.pth` 里的权重装进模型。

### 20.5 设置成推理模式

```python
model.eval()
```

这行非常重要。

神经网络有两种常见模式：

- 训练模式：用于训练，会启用一些随机机制。
- 推理模式：用于预测，结果更稳定。

这里是识别图片，所以必须用推理模式。

### 20.6 加入模型列表

```python
models_list.append(model)
```

把加载好的模型加入列表。

最后 `models_list` 里会有 5 个模型。

## 21. 让 5 个模型分别预测

```python
fold_probs = []
fold_preds = []

with torch.no_grad():
    for model in models_list:
        with autocast(amp_device_type, enabled=use_cuda):
            outputs = model(input_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            prediction = torch.argmax(probabilities, dim=1)
        fold_probs.append(probabilities)
        fold_preds.append(prediction.item())
```

这段代码负责真正预测。

### 21.1 保存概率和预测类别

```python
fold_probs = []
fold_preds = []
```

这两个列表分别保存：

- 每个 fold 模型输出的概率。
- 每个 fold 模型最终判断的类别。

### 21.2 不计算梯度

```python
with torch.no_grad():
```

训练模型时需要计算梯度，但推理时不需要。

关闭梯度计算的好处：

- 速度更快。
- 占用显存更少。

### 21.3 自动混合精度

```python
with autocast(amp_device_type, enabled=use_cuda):
```

如果使用 GPU，这里会启用自动混合精度。

简单理解：在保证结果基本不变的情况下，用更高效的数据格式加速计算。

如果是 CPU，则 `enabled=False`，不会真正启用。

### 21.4 模型输出原始分数

```python
outputs = model(input_tensor)
```

模型输出的是两个数字，分别对应：

```text
negative 的原始分数
positive 的原始分数
```

这些数字还不是概率。

### 21.5 softmax 转成概率

```python
probabilities = torch.softmax(outputs, dim=1)
```

`softmax` 会把两个原始分数转换成概率。

例如：

```text
negative: 0.03
positive: 0.97
```

两个概率加起来约等于 1。

### 21.6 选择概率最大的类别

```python
prediction = torch.argmax(probabilities, dim=1)
```

`argmax` 的意思是找到最大值的位置。

如果：

```text
negative = 0.03
positive = 0.97
```

最大的是 `positive`，位置是 1，所以预测类别编号就是 1。

### 21.7 保存每个 fold 的结果

```python
fold_probs.append(probabilities)
fold_preds.append(prediction.item())
```

保存当前 fold 的概率和预测类别。

如果 5 个模型都预测完了，可能得到：

```python
fold_preds = [1, 1, 1, 1, 0]
```

表示 4 个模型认为 positive，1 个模型认为 negative。

## 22. 集成 5 个模型的结果

```python
stacked_probs = torch.cat(fold_probs, dim=0)
mean_probs = torch.mean(stacked_probs, dim=0)
```

这里把 5 个模型的概率合在一起，然后求平均。

比如 5 个模型给出：

| fold | negative | positive |
|---|---:|---:|
| fold1 | 0.02 | 0.98 |
| fold2 | 0.04 | 0.96 |
| fold3 | 0.01 | 0.99 |
| fold4 | 0.10 | 0.90 |
| fold5 | 0.03 | 0.97 |

平均后：

```text
negative = 0.04
positive = 0.96
```

这就是 soft ensemble，也就是“概率平均集成”。

## 23. soft 和 hard 两种集成方式

```python
if ensemble_mode == 'soft':
    final_pred = int(torch.argmax(mean_probs).item())
else:
    vote_count = np.bincount(fold_preds, minlength=2)
    final_pred = int(np.argmax(vote_count))
```

代码支持两种集成方式：

### 23.1 soft 集成

默认是：

```python
ensemble_mode='soft'
```

soft 集成看的是平均概率。

例如：

```text
negative 平均概率 = 0.04
positive 平均概率 = 0.96
```

最终选择 `positive`。

### 23.2 hard 集成

hard 集成看的是投票。

例如：

```python
fold_preds = [1, 1, 1, 1, 0]
```

4 个模型投 `positive`，1 个模型投 `negative`，所以最终选择 `positive`。

当前项目默认用 soft 集成。

一般来说，soft 集成会利用更多概率信息，结果可能更细腻。

## 24. 计算 negative 和 positive 概率

```python
prob_negative = round(float(mean_probs[0].item()), 6)
prob_positive = round(float(mean_probs[1].item()), 6)
```

这两行取出平均概率。

`round(..., 6)` 表示保留 6 位小数。

例如：

```text
negative = 0.017659
positive = 0.982341
```

## 25. 保存这个模型组的结果

```python
all_results.append({
    'model_name': model_name,
    'seed': seed,
    'predicted_class': CLASS_NAMES[final_pred],
    'predicted_label': final_pred,
    'confidence': round(max(prob_negative, prob_positive), 6),
    'probabilities': {
        'negative': prob_negative,
        'positive': prob_positive
    },
    'fold_predictions': [CLASS_NAMES[p] for p in fold_preds],
    'ensemble_mode': ensemble_mode
})
```

这里把当前模型组的识别结果保存起来。

字段解释：

| 字段 | 含义 |
|---|---|
| `model_name` | 模型名称，比如 `model_densenet121` |
| `seed` | 训练时使用的随机种子 |
| `predicted_class` | 预测类别文字，`negative` 或 `positive` |
| `predicted_label` | 预测类别编号，0 或 1 |
| `confidence` | 最大类别概率，也就是置信度 |
| `probabilities` | negative 和 positive 的平均概率 |
| `fold_predictions` | 5 个 fold 各自的预测类别 |
| `ensemble_mode` | 集成方式，默认 `soft` |

## 26. 如果有多组模型，如何再汇总

```python
primary = all_results[0]
if len(all_results) > 1:
    final_pred_label = max(set(r['predicted_label'] for r in all_results),
                          key=lambda l: sum(1 for r in all_results if r['predicted_label'] == l))
    final_pred_class = CLASS_NAMES[final_pred_label]
    avg_prob_neg = round(float(np.mean([r['probabilities']['negative'] for r in all_results])), 6)
    avg_prob_pos = round(float(np.mean([r['probabilities']['positive'] for r in all_results])), 6)
else:
    final_pred_label = primary['predicted_label']
    final_pred_class = primary['predicted_class']
    avg_prob_neg = primary['probabilities']['negative']
    avg_prob_pos = primary['probabilities']['positive']
```

当前项目一般只有一组模型，所以通常走 `else`。

也就是直接使用第一组模型的结果：

```python
final_pred_label = primary['predicted_label']
final_pred_class = primary['predicted_class']
```

但如果以后你放了多组完整模型，比如：

- DenseNet121 五折模型
- ResNet50 五折模型
- EfficientNet 五折模型

那么 `all_results` 里会有多个模型组结果。

这时代码会：

1. 对多个模型组的最终类别再投票。
2. 对多个模型组的概率再求平均。

也就是说，它支持“两层集成”：

```text
第一层：每个模型组内部 5-fold 集成
第二层：多个模型组之间再集成
```

当前实际使用的是第一层。

## 27. 组织最终返回结果

```python
result = {
    'success': True,
    'image_path': image_path,
    'predicted_class': final_pred_class,
    'predicted_label': final_pred_label,
    'confidence': round(max(avg_prob_neg, avg_prob_pos), 6),
    'probabilities': {
        'negative': avg_prob_neg,
        'positive': avg_prob_pos
    },
    'models': all_results
}
```

这是最终返回给 `app.py` 的结果。

字段解释：

| 字段 | 含义 |
|---|---|
| `success` | 是否识别成功 |
| `image_path` | 被识别图片的路径 |
| `predicted_class` | 最终类别 |
| `predicted_label` | 最终类别编号 |
| `confidence` | 最终置信度 |
| `probabilities` | 最终 negative/positive 概率 |
| `models` | 每个模型组的详细结果 |

## 28. 转成 JSON 字符串返回

```python
return json.dumps(result, ensure_ascii=False, indent=2)
```

这行把 Python 字典转换成 JSON 字符串。

参数解释：

| 参数 | 作用 |
|---|---|
| `ensure_ascii=False` | 允许中文正常显示，不强制转义 |
| `indent=2` | JSON 格式缩进 2 个空格，更容易阅读 |

`app.py` 收到这个 JSON 字符串后，会再转换成前端可接收的 HTTP JSON 响应。

## 29. 文件最后的测试代码

```python
if __name__ == '__main__':
    # import sys
    #
    # if len(sys.argv) < 2:
    #     print('用法: python recognize.py <图片路径> [模型目录]')
    #     sys.exit(1)
    #
    # img_path = sys.argv[1]
    # m_dir = sys.argv[2] if len(sys.argv) > 2 else 'model'
    img_path = "/Users/mengheqing/PycharmProjects/pts-pn-recognize/dataset/test/negative/0007.png"
    # 换用相对路径
    m_dir = "./model/"

    output = recognize(img_path, model_dir=m_dir)
    print(output)
```

这一段只有在直接运行 `recognize.py` 时才会执行。

例如：

```bash
python recognize.py
```

它原本可能设计成从命令行接收图片路径：

```bash
python recognize.py <图片路径> [模型目录]
```

但现在命令行部分被注释掉了。

当前写死了一个测试图片路径：

```python
img_path = "/Users/mengheqing/PycharmProjects/pts-pn-recognize/dataset/test/negative/0007.png"
```

这个路径看起来是另一台电脑上的 macOS 路径，不一定适合当前 Windows 项目。

不过这不会影响网页程序正常运行，因为网页程序不是直接执行这个测试部分，而是由 `app.py` 导入并调用：

```python
from recognize import recognize
```

导入时，`if __name__ == '__main__':` 下面的代码不会执行。

## 30. 当前项目实际使用的模型

当前 `model` 文件夹里有 5 个模型文件：

```text
best_model_densenet121_fold1_seed788455529_20260626_145109.pth
best_model_densenet121_fold2_seed788455529_20260626_145109.pth
best_model_densenet121_fold3_seed788455529_20260626_145109.pth
best_model_densenet121_fold4_seed788455529_20260626_145109.pth
best_model_densenet121_fold5_seed788455529_20260626_145109.pth
```

从文件名可以看出：

| 信息 | 当前值 |
|---|---|
| 模型架构 | DenseNet121 |
| fold 数量 | 5 |
| 随机种子 | 788455529 |
| 时间戳 | 20260626_145109 |
| 类别数 | 2，negative/positive |

这 5 个模型会被当作一组 5-fold 集成模型。

## 31. 一张图片从输入到输出的完整流程

下面把整个流程串起来：

### 第一步：收到图片路径

`app.py` 调用：

```python
recognize(tmp.name)
```

`tmp.name` 是临时 PTS 图片路径。

### 第二步：检查图片是否存在

如果不存在，返回错误。

### 第三步：选择设备

如果有 GPU，用 GPU；否则用 CPU。

### 第四步：扫描模型

在 `model` 文件夹里找 `.pth` 文件。

只使用完整的 5-fold 模型组。

### 第五步：打开图片

用 PIL 打开图片，并转换成 RGB。

### 第六步：预处理图片

图片会依次经过：

```text
Resize 到 600 x 200
左右补黑边
Resize 到 256 x 256
转成 Tensor
Normalize 标准化
增加 batch 维度
```

### 第七步：加载 5 个模型

分别加载：

```text
fold1
fold2
fold3
fold4
fold5
```

### 第八步：5 个模型分别预测

每个模型输出：

```text
negative 概率
positive 概率
```

### 第九步：平均概率

把 5 个模型的概率求平均。

### 第十步：得到最终类别

哪个类别平均概率更高，就选哪个。

### 第十一步：返回 JSON

返回最终分类、置信度、两个类别概率、每个 fold 的预测结果。

## 32. 用非常简单的话总结

`recognize.py` 做的事情可以概括为：

```text
找到 5 个训练好的 DenseNet121 模型
把 PTS 图片处理成模型能看懂的格式
让 5 个模型分别判断 negative/positive
把 5 个模型的概率取平均
输出最终判断结果
```

它是整个项目中负责“阴阳性分类”的核心文件。

## 33. 对编程小白最重要的几个概念

### 33.1 `.pth` 是什么？

`.pth` 是 PyTorch 保存模型权重的文件。

可以理解成“训练好的模型参数”。

### 33.2 5-fold 是什么？

5-fold 可以理解成训练了 5 个相似但不完全一样的模型。

预测时让 5 个模型一起判断，比只让 1 个模型判断更稳。

### 33.3 soft 集成是什么？

soft 集成就是平均概率。

例如 5 个模型都给出 positive 的概率，最后取平均。

### 33.4 confidence 是什么？

`confidence` 是最终预测类别的概率。

例如：

```json
{
  "negative": 0.02,
  "positive": 0.98
}
```

最终类别是 `positive`，置信度就是 `0.98`。

### 33.5 为什么要预处理图片？

模型训练时看到的是固定格式的图片。

所以预测时也必须把图片处理成类似格式，否则模型可能判断不准。

## 34. 这个文件中值得注意的点

### 34.1 每次识别都会重新加载模型

当前 `recognize()` 每调用一次，都会从硬盘加载 5 个 `.pth` 模型。

这写法比较简单，但速度可能不是最优。

如果以后并发量变大，可以考虑像 YOLO 那样，在程序启动时就加载分类模型，并缓存起来。

### 34.2 只接受完整 5-fold 模型组

如果 `model` 目录里少了一个 fold，比如只有 4 个 `.pth`，这个模型组就不会被使用。

### 34.3 模型文件名必须符合规则

文件名必须匹配：

```text
best_{model_name}_fold{数字}_seed{数字}_{时间戳}.pth
```

否则 `parse_model_path()` 解析不到，就会跳过。

### 34.4 测试路径可能不适合当前电脑

文件末尾写死的测试图片路径是：

```text
/Users/mengheqing/PycharmProjects/pts-pn-recognize/dataset/test/negative/0007.png
```

这是 macOS 风格路径。当前 Windows 项目里直接运行 `python recognize.py` 时，这个路径可能不存在。

但这不影响网页系统通过 `app.py` 调用 `recognize()`。

## 35. 如果以后要修改功能，通常改哪里

| 需求 | 主要修改位置 |
|---|---|
| 更换模型文件夹 | 调用 `recognize()` 时的 `model_dir` 参数，或默认值 `model` |
| 更改类别名称 | `CLASS_NAMES` |
| 更改模型文件命名规则 | `parse_model_path()` |
| 支持不同模型名称 | `normalize_model_name()` |
| 更改输入图片尺寸规则 | `get_input_size()` |
| 更改图片预处理流程 | `build_inference_transform()` |
| 改成 hard voting | 调用 `recognize(..., ensemble_mode='hard')` |
| 提高推理速度 | 考虑缓存模型，不要每次识别都重新加载 |
| 直接命令行测试 | 修改文件末尾 `if __name__ == '__main__':` 部分 |

## 36. 小结

`recognize.py` 是这个项目的二分类识别核心。

它围绕一个目标工作：

```text
判断一张 PTS 裁剪图是 negative 还是 positive
```

为了得到更稳的结果，它不是只用一个模型，而是用 5 个 fold 模型一起判断。每个模型都会给出 negative 和 positive 的概率，最后程序把这些概率平均，得到最终类别和置信度。

如果说 `app.py` 是“后端调度员”，`yolo_recognize.py` 是“目标检测和裁剪员”，那么 `recognize.py` 就是“阴阳性判读员”。
