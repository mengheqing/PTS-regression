# app.py 详细解读

这份文档用于解释项目根目录下的 `app.py`。我会尽量用编程小白也能理解的方式来讲：这个文件在整个程序里负责什么、每段代码是什么意思、用户在网页上点按钮后后端发生了什么。

## 1. app.py 在整个项目中的角色

`app.py` 是这个网页程序的后端入口文件。

可以把整个项目想象成一个小型餐厅：

- 前端网页 `static/index.html` 或 `static/index-EN-US.html` 像是顾客看到的菜单和点餐界面。
- `app.py` 像是服务员和前台，负责接收网页发来的请求，再把请求转交给厨房。
- `recognize.py` 像是负责判断 PTS 阴性/阳性的厨师。
- `yolo_recognize.py` 像是负责从大图里找二维码和 PTS 试纸、裁剪图片、配对样本的厨师。
- `model` 和 `yolo-script-and-model` 里的模型文件就是厨师用的工具。

所以 `app.py` 本身不直接训练模型，也不直接做复杂的 AI 判断。它主要负责：

1. 启动一个 Flask 网页服务器。
2. 把网页文件发给浏览器。
3. 接收前端上传的图片。
4. 把图片交给 YOLO 检测模块。
5. 把裁剪出来的 PTS 图片交给分类识别模块。
6. 给前端返回 JSON 格式的识别结果。
7. 提供裁剪图片访问接口。
8. 调用外部地图接口，把经纬度转换成城市地址。
9. 启动时加载 YOLO 模型。
10. 定期清理临时裁剪图片。

## 2. 导入模块

文件开头是这些代码：

```python
import os
import json
import base64
import tempfile
import threading
import time
import urllib.request
import urllib.parse
import ssl
```

这些是 Python 自带的标准库。

| 模块 | 作用 |
|---|---|
| `os` | 处理文件路径、删除文件、获取当前文件夹等 |
| `json` | 处理 JSON 数据，也就是前后端传递的结构化数据 |
| `base64` | 把前端传来的 base64 图片字符串还原成真正的图片二进制数据 |
| `tempfile` | 创建临时文件，用来临时保存上传的图片 |
| `threading` | 开启后台线程，用于定时清理临时裁剪图片 |
| `time` | 控制时间间隔，比如每 600 秒清理一次 |
| `urllib.request` | 向外部网址发送 HTTP 请求 |
| `urllib.parse` | 拼接网址参数，比如经纬度参数 |
| `ssl` | 处理 HTTPS 安全连接证书 |

接着是：

```python
from flask import Flask, request, jsonify, send_from_directory
```

这是从 Flask 框架里导入几个关键工具。

| 名称 | 作用 |
|---|---|
| `Flask` | 创建后端 Web 应用 |
| `request` | 获取前端发来的请求内容 |
| `jsonify` | 把 Python 字典转换成前端能读的 JSON 响应 |
| `send_from_directory` | 从某个文件夹中返回一个文件给浏览器 |

然后是：

```python
from recognize import recognize
from yolo_recognize import init_yolo_model, yolo_recognize, cleanup_temp_crops, TEMP_CROPS_DIR
```

这两行是从项目里的其他 Python 文件导入功能。

| 导入内容 | 来自文件 | 作用 |
|---|---|---|
| `recognize` | `recognize.py` | 对单张 PTS 图片做 positive/negative 分类 |
| `init_yolo_model` | `yolo_recognize.py` | 初始化 YOLO 模型 |
| `yolo_recognize` | `yolo_recognize.py` | 对大图做二维码和 PTS 检测、配对、裁剪 |
| `cleanup_temp_crops` | `yolo_recognize.py` | 清理临时裁剪图片 |
| `TEMP_CROPS_DIR` | `yolo_recognize.py` | 临时裁剪图片保存目录 |

## 3. 创建 Flask 应用

```python
app = Flask(__name__, static_folder='static', static_url_path='')
```

这行代码创建了一个 Flask 应用对象，名字叫 `app`。

你可以把 `app` 理解成整个后端网站本体。后面所有接口都是挂在这个 `app` 上的。

参数解释：

| 参数 | 含义 |
|---|---|
| `__name__` | 告诉 Flask 当前应用从哪个 Python 文件启动 |
| `static_folder='static'` | 静态网页文件放在 `static` 文件夹中 |
| `static_url_path=''` | 让 `static` 文件夹里的文件可以直接通过根路径访问 |

因为设置了 `static_url_path=''`，所以浏览器可以直接访问：

```text
/index.html
/index-EN-US.html
```

而不是必须写成：

```text
/static/index.html
```

## 4. 首页接口 `/`

```python
@app.route('/')
def index():
    return send_from_directory('static', 'index.html')
```

这段代码定义了网站首页。

`@app.route('/')` 的意思是：当用户访问网站根路径 `/` 时，执行下面的 `index()` 函数。

举例：

```text
https://服务器地址:10086/
```

访问这个地址时，Flask 会返回：

```text
static/index.html
```

也就是说，当前默认首页仍然是中文版 `index.html`。如果你希望英文版作为默认首页，可以把这里改成：

```python
return send_from_directory('static', 'index-EN-US.html')
```

不过这份文档只做解读，不修改代码。

## 5. PTS 分类接口 `/api/recognize`

代码如下：

```python
@app.route('/api/recognize', methods=['POST'])
def api_recognize():
```

这个接口用于识别单张 PTS 裁剪图是 `positive` 还是 `negative`。

### 5.1 为什么是 POST？

`methods=['POST']` 表示这个接口只接受 POST 请求。

简单理解：

- GET 请求通常用于“我要读取一些东西”。
- POST 请求通常用于“我要提交一些东西”。

这里前端要把图片上传给后端，所以用 POST。

### 5.2 读取前端传来的 JSON

```python
data = request.get_json(silent=True)
if not data or 'image' not in data:
    return jsonify({'success': False, 'error': '缺少 image 字段'}), 400
```

前端上传图片时，会发来类似这样的 JSON：

```json
{
  "image": "data:image/jpeg;base64,/9j/4AAQSk..."
}
```

`request.get_json(silent=True)` 的作用是读取这份 JSON。

如果前端没有传 JSON，或者 JSON 里没有 `image` 字段，后端就返回错误：

```json
{
  "success": false,
  "error": "缺少 image 字段"
}
```

后面的 `400` 是 HTTP 状态码，表示“客户端请求有问题”。

### 5.3 取出 base64 图片字符串

```python
image_b64 = data['image']
```

这行代码把图片字符串取出来。

前端不能直接把一张图片文件塞进 JSON，所以会先把图片转换成 base64 字符串。base64 可以理解成“把图片二进制内容编码成一长串文本”。

### 5.4 去掉 base64 前缀

```python
if ',' in image_b64:
    image_b64 = image_b64.split(',', 1)[1]
```

前端传来的 base64 图片经常长这样：

```text
data:image/jpeg;base64,/9j/4AAQSk...
```

真正的图片内容是逗号后面的部分：

```text
/9j/4AAQSk...
```

所以这段代码的作用是：

如果字符串里有逗号，就只保留逗号后面的内容。

### 5.5 把 base64 转回图片二进制

```python
try:
    image_bytes = base64.b64decode(image_b64)
except Exception:
    return jsonify({'success': False, 'error': 'base64 解码失败'}), 400
```

这一步把 base64 文本还原成真正的图片二进制数据。

如果转换失败，说明前端传来的图片格式不对，于是返回：

```json
{
  "success": false,
  "error": "base64 解码失败"
}
```

### 5.6 创建临时图片文件

```python
tmp = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
```

这行代码创建一个临时文件，后缀是 `.jpg`。

为什么要创建临时文件？

因为 `recognize(tmp.name)` 这个识别函数需要的是“图片文件路径”，不是直接的图片二进制内容。

所以后端会做一个中转：

1. 前端上传 base64 图片。
2. 后端把 base64 转成二进制。
3. 后端把二进制写入一个临时 `.jpg` 文件。
4. 后端把这个临时文件路径交给 `recognize()`。
5. 识别完成后删除临时文件。

### 5.7 写入临时文件并调用分类模型

```python
try:
    tmp.write(image_bytes)
    tmp.close()
    result_json = recognize(tmp.name)
finally:
    os.unlink(tmp.name)
```

这段非常重要。

逐行解释：

```python
tmp.write(image_bytes)
```

把图片内容写进临时文件。

```python
tmp.close()
```

关闭文件。关闭后，其他函数才能稳定读取这个文件。

```python
result_json = recognize(tmp.name)
```

调用 `recognize.py` 中的 `recognize()` 函数，对这张 PTS 图片做分类。

`tmp.name` 是临时图片文件的路径。

```python
finally:
    os.unlink(tmp.name)
```

无论识别成功还是中途报错，最后都删除临时文件。

`finally` 的意思是“最后一定执行”。这可以避免服务器上堆积大量上传图片。

### 5.8 返回识别结果

```python
return jsonify(json.loads(result_json))
```

`recognize()` 返回的是 JSON 字符串，比如：

```json
{
  "success": true,
  "predicted_class": "positive",
  "predicted_label": 1,
  "confidence": 0.982341
}
```

但 Flask 的 `jsonify()` 更适合接收 Python 字典，所以这里先用：

```python
json.loads(result_json)
```

把 JSON 字符串转换成 Python 字典，再用 `jsonify()` 返回给前端。

## 6. YOLO 检测接口 `/api/yolo-recognize`

代码如下：

```python
@app.route('/api/yolo-recognize', methods=['POST'])
def api_yolo_recognize():
```

这个接口用于处理用户拍摄或上传的原始大图。

它和 `/api/recognize` 很像，也接收 base64 图片，但它做的事情不同：

- `/api/yolo-recognize`：从大图里找二维码和 PTS，并裁剪 PTS。
- `/api/recognize`：判断裁剪后的单张 PTS 是 positive 还是 negative。

### 6.1 读取图片

这一部分和 `/api/recognize` 基本一样：

```python
data = request.get_json(silent=True)
if not data or 'image' not in data:
    return jsonify({'success': False, 'error': '缺少 image 字段'}), 400

image_b64 = data['image']

if ',' in image_b64:
    image_b64 = image_b64.split(',', 1)[1]

try:
    image_bytes = base64.b64decode(image_b64)
except Exception:
    return jsonify({'success': False, 'error': 'base64 解码失败'}), 400
```

这部分的作用仍然是：

1. 获取前端上传的 JSON。
2. 检查有没有 `image` 字段。
3. 去掉 base64 前缀。
4. 把 base64 转成图片二进制。

### 6.2 保存临时大图并调用 YOLO

```python
tmp = tempfile.NamedTemporaryFile(suffix='.jpg', delete=False)
try:
    tmp.write(image_bytes)
    tmp.close()
    result_json = yolo_recognize(tmp.name)
finally:
    os.unlink(tmp.name)
```

这段和分类接口的思路一样：

1. 创建临时 `.jpg` 文件。
2. 把用户上传的大图写进去。
3. 调用 `yolo_recognize(tmp.name)`。
4. 删除临时大图。

`yolo_recognize()` 会做更复杂的事情：

1. 用 YOLO 模型检测图片中的二维码和 PTS。
2. 判断每个二维码和哪个 PTS 是一组。
3. 裁剪二维码区域。
4. 尝试解码二维码内容。
5. 裁剪 PTS 区域。
6. 把 PTS 裁剪图保存到临时目录。
7. 返回每个样本的二维码文本、PTS 图片地址、检测置信度等信息。

### 6.3 返回 YOLO 结果

```python
return jsonify(json.loads(result_json))
```

返回给前端的内容大概包括：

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
      "pts_image_url": "/api/crops/PTS_pair1_No.1_20260702093000.jpg"
    }
  ]
}
```

前端拿到 `pts_image_url` 后，会再请求 `/api/recognize` 对每张 PTS 裁剪图做 positive/negative 分类。

## 7. 裁剪图片访问接口 `/api/crops/<path:filename>`

```python
@app.route('/api/crops/<path:filename>')
def serve_crop(filename):
    return send_from_directory(TEMP_CROPS_DIR, filename)
```

这个接口用于让前端访问 YOLO 裁剪出来的 PTS 图片。

举例：

如果 YOLO 裁剪出一张 PTS 图片，保存为：

```text
temp_crops/PTS_pair1_No.1_20260702093000.jpg
```

后端会给前端一个地址：

```text
/api/crops/PTS_pair1_No.1_20260702093000.jpg
```

前端访问这个地址时，就会触发：

```python
serve_crop(filename)
```

然后 Flask 从 `TEMP_CROPS_DIR` 文件夹中把对应图片返回给浏览器。

`<path:filename>` 的意思是：这个 URL 后面跟着的内容会被当成 `filename` 参数传入函数。

## 8. 逆地理编码配置

```python
GEO_APPCODE = '64269fbca2f643c5bd390e45a66dd075'
GEO_API_URL = 'https://dizhi.market.alicloudapi.com/location_address'
```

这两行和定位功能有关。

前端浏览器可以获取用户设备的经纬度，比如：

```text
lat = 31.2304
lng = 121.4737
```

但是经纬度对普通用户不直观，所以程序会调用一个外部地图接口，把经纬度转换成省市信息，比如：

```text
上海市
```

这里：

| 变量 | 含义 |
|---|---|
| `GEO_APPCODE` | 阿里云 API 的认证码 |
| `GEO_API_URL` | 阿里云逆地理编码接口地址 |

注意：`GEO_APPCODE` 是敏感信息。正式项目中通常不建议直接写在代码里，更推荐放到环境变量中。

## 9. SSL 上下文缓存

```python
_geo_ssl_context = None
```

这个变量用于缓存 SSL 配置。

SSL 可以简单理解成 HTTPS 安全连接需要用到的证书验证机制。

接着是：

```python
def _get_geo_ssl_context():
    global _geo_ssl_context
    if _geo_ssl_context is not None:
        return _geo_ssl_context
    try:
        import certifi
        _geo_ssl_context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        _geo_ssl_context = ssl.create_default_context()
    return _geo_ssl_context
```

这个函数的作用是：创建一个用于访问外部 HTTPS 接口的 SSL 配置。

逐步解释：

```python
global _geo_ssl_context
```

表示函数内部要使用外面的 `_geo_ssl_context` 变量。

```python
if _geo_ssl_context is not None:
    return _geo_ssl_context
```

如果之前已经创建过 SSL 配置，就直接复用，不重复创建。

```python
try:
    import certifi
    _geo_ssl_context = ssl.create_default_context(cafile=certifi.where())
```

如果系统安装了 `certifi`，就使用 `certifi` 提供的证书路径。`certifi` 通常能提供更稳定的 CA 证书列表。

```python
except ImportError:
    _geo_ssl_context = ssl.create_default_context()
```

如果没有安装 `certifi`，就使用系统默认 SSL 配置。

最后：

```python
return _geo_ssl_context
```

返回 SSL 配置。

## 10. 逆地理编码接口 `/api/reverse-geocode`

```python
@app.route('/api/reverse-geocode')
def api_reverse_geocode():
```

这个接口用于把经纬度转换成城市地址。

前端会这样请求：

```text
/api/reverse-geocode?lat=31.2304&lng=121.4737
```

### 10.1 读取经纬度参数

```python
lat = request.args.get('lat', '').strip()
lng = request.args.get('lng', '').strip()
if not lat or not lng:
    return jsonify({'success': False, 'error': '缺少 lat 或 lng 参数'}), 400
```

`request.args` 用来读取 URL 问号后面的参数。

例如：

```text
/api/reverse-geocode?lat=31.2304&lng=121.4737
```

这里：

- `lat` 是纬度。
- `lng` 是经度。

如果缺少任何一个参数，就返回错误。

### 10.2 拼接外部 API 请求地址

```python
qs = urllib.parse.urlencode({'lng': lng, 'lat': lat, 'from': '1'})
url = GEO_API_URL + '?' + qs
```

这段代码把参数拼成 URL 查询字符串。

比如：

```python
{'lng': '121.4737', 'lat': '31.2304', 'from': '1'}
```

会被转换成：

```text
lng=121.4737&lat=31.2304&from=1
```

最终拼出来的请求地址类似：

```text
https://dizhi.market.alicloudapi.com/location_address?lng=121.4737&lat=31.2304&from=1
```

### 10.3 添加认证头

```python
req = urllib.request.Request(url, headers={'Authorization': 'APPCODE ' + GEO_APPCODE})
```

外部地图接口不是随便访问的，需要认证。

这里通过 HTTP 请求头传入：

```text
Authorization: APPCODE 你的认证码
```

这样阿里云接口才知道这个请求是谁发来的。

### 10.4 请求外部地图接口

```python
try:
    with urllib.request.urlopen(req, timeout=10, context=_get_geo_ssl_context()) as resp:
        data = json.loads(resp.read().decode('utf-8'))
except Exception as e:
    return jsonify({'success': False, 'error': '逆地理编码请求失败: ' + str(e)})
```

这段代码真正向阿里云接口发送请求。

重点解释：

```python
urllib.request.urlopen(req, timeout=10, context=_get_geo_ssl_context())
```

表示打开这个网址，请求最多等待 10 秒。

```python
resp.read().decode('utf-8')
```

读取返回内容，并按 UTF-8 解码成文本。

```python
json.loads(...)
```

把返回的 JSON 文本转换成 Python 字典。

如果请求失败，比如网络不通、API 过期、证书异常、超时，就返回：

```json
{
  "success": false,
  "error": "逆地理编码请求失败: 具体错误信息"
}
```

### 10.5 检查外部接口返回是否成功

```python
body = data.get('showapi_res_body', {})
if body.get('ret_code') != 0:
    return jsonify({'success': False, 'error': body.get('msg', '查询失败')})
```

阿里云接口返回的数据结构里，真正有用的信息在 `showapi_res_body` 里面。

`ret_code` 等于 `0` 通常表示查询成功。

如果不是 `0`，说明查询失败，后端把失败原因返回给前端。

### 10.6 取出省市信息

```python
addr = body.get('addressComponent', {})
province = addr.get('province', '')
city = addr.get('city', '')
address = (province + city).strip() or 'Unknown'
```

这段代码从接口返回结果里取出：

- 省份 `province`
- 城市 `city`

然后拼成一个地址：

```text
浙江省杭州市
```

如果省市都为空，就使用：

```text
Unknown
```

### 10.7 返回地址给前端

```python
return jsonify({'success': True, 'address': address})
```

前端收到后，会把地址显示在首页的城市位置。

## 11. 临时文件清理循环

```python
def _cleanup_loop():
    while True:
        time.sleep(600)
        cleanup_temp_crops()
```

这个函数是后台清理任务。

含义是：

1. 永远循环。
2. 每次先睡眠 600 秒。
3. 600 秒后调用 `cleanup_temp_crops()`。
4. 清理过期的 PTS 裁剪图片。
5. 再继续下一轮。

600 秒就是 10 分钟。

为什么要清理？

因为 YOLO 每次识别都会把裁剪出来的 PTS 小图保存到临时目录。如果不清理，服务器磁盘里会越积越多。

## 12. 程序启动入口

```python
if __name__ == '__main__':
```

这句话是 Python 常见写法。

意思是：

只有当你直接运行这个文件时，下面的代码才会执行。

比如：

```bash
python app.py
```

此时下面的启动逻辑会执行。

但如果别的文件只是导入 `app.py`，下面这段不会自动运行。

## 13. 获取项目根目录

```python
base_dir = os.path.dirname(os.path.abspath(__file__))
```

这行代码获取 `app.py` 所在文件夹的绝对路径。

例如当前项目路径是：

```text
C:\Users\parag\PycharmProjects\pts-pn-recognize
```

那么 `base_dir` 就是这个路径。

这样做的好处是：后面拼接模型路径、证书路径时，不容易受当前命令行所在位置影响。

## 14. 拼接 YOLO 模型路径

```python
yolo_model_path = os.path.join(
    base_dir, 'yolo-script-and-model', 'train-yolo11n-obb', 'weights', 'best.pt'
)
```

这段代码拼出 YOLO 模型文件路径。

最终路径大概是：

```text
C:\Users\parag\PycharmProjects\pts-pn-recognize\yolo-script-and-model\train-yolo11n-obb\weights\best.pt
```

`best.pt` 是训练好的 YOLO 模型权重文件。

它用于检测大图里的二维码和 PTS。

## 15. 初始化 YOLO 模型

```python
init_yolo_model(yolo_model_path)
```

这行代码把 YOLO 模型加载到程序里。

为什么启动时加载，而不是每次识别时加载？

因为模型文件通常比较大，加载模型很耗时。如果每个用户每次上传图片都重新加载模型，速度会很慢。

所以程序启动时先加载一次，后面每次识别直接复用已经加载好的模型。

## 16. 启动后台清理线程

```python
cleanup_thread = threading.Thread(target=_cleanup_loop, daemon=True)
cleanup_thread.start()
```

这两行代码启动一个后台线程。

简单理解：

- 主线程负责运行 Flask 网站，接收用户请求。
- 后台线程负责每 10 分钟清理一次临时裁剪图片。

`target=_cleanup_loop` 表示这个线程要运行 `_cleanup_loop()` 函数。

`daemon=True` 表示这是守护线程。主程序退出时，这个后台线程也会跟着退出。

`cleanup_thread.start()` 表示正式启动这个线程。

## 17. 配置 HTTPS 证书

```python
ssl_context = (
    os.path.join(base_dir, 'cert.pem'),
    os.path.join(base_dir, 'key.pem'),
)
```

这段代码指定 HTTPS 证书文件。

项目目录里有：

```text
cert.pem
key.pem
```

它们用于让 Flask 以 HTTPS 方式运行。

为什么需要 HTTPS？

浏览器调用摄像头和定位功能时，通常要求页面是安全来源。HTTPS 就是安全来源之一。

如果不用 HTTPS，很多浏览器可能会拒绝：

- 摄像头权限
- 定位权限

## 18. 启动 Flask 服务

```python
app.run(host='0.0.0.0', port=10086, debug=False, ssl_context=ssl_context)
```

这是最后真正启动后端服务器的代码。

参数解释：

| 参数 | 含义 |
|---|---|
| `host='0.0.0.0'` | 允许其他设备访问这个服务，不只限本机 |
| `port=10086` | 服务运行在 10086 端口 |
| `debug=False` | 关闭调试模式，适合部署环境 |
| `ssl_context=ssl_context` | 使用 HTTPS 证书启动 |

启动后，访问地址大概是：

```text
https://服务器IP:10086/
```

如果在本机测试，也可能是：

```text
https://127.0.0.1:10086/
```

## 19. 用户点击“上传并识别”后的完整流程

下面用完整流程串起来理解 `app.py`。

### 第一步：用户选择或拍摄图片

用户在网页上拍照或选择本地图片。

前端把图片转换成 base64 字符串。

### 第二步：前端调用 YOLO 接口

前端请求：

```text
POST /api/yolo-recognize
```

请求内容类似：

```json
{
  "image": "data:image/jpeg;base64,/9j/4AAQSk..."
}
```

### 第三步：app.py 保存临时大图

`api_yolo_recognize()` 会：

1. 读取 JSON。
2. 取出 `image`。
3. 去掉 base64 前缀。
4. 解码成图片二进制。
5. 写入临时 `.jpg` 文件。

### 第四步：app.py 调用 YOLO 模块

```python
result_json = yolo_recognize(tmp.name)
```

YOLO 模块会找二维码和 PTS，并生成 PTS 裁剪图。

### 第五步：前端拿到 PTS 裁剪图地址

YOLO 返回结果里会包含：

```text
pts_image_url
```

比如：

```text
/api/crops/PTS_pair1_xxx.jpg
```

### 第六步：前端获取裁剪图

前端请求：

```text
GET /api/crops/PTS_pair1_xxx.jpg
```

`serve_crop()` 会把临时裁剪图返回给前端。

### 第七步：前端调用分类接口

前端把 PTS 裁剪图再次转成 base64，然后请求：

```text
POST /api/recognize
```

### 第八步：app.py 调用分类模块

`api_recognize()` 会：

1. 保存临时 PTS 图片。
2. 调用 `recognize(tmp.name)`。
3. 获得 positive/negative 分类结果。
4. 删除临时 PTS 图片。
5. 返回结果给前端。

### 第九步：前端展示结果

前端最终展示表格：

| Sample ID | Results |
|---|---|
| No. 1 | positive |
| No. 2 | negative |

## 20. 这个 app.py 提供的所有接口汇总

| 接口 | 请求方式 | 作用 |
|---|---|---|
| `/` | GET | 返回默认首页 `static/index.html` |
| `/api/recognize` | POST | 对单张 PTS 图片做 positive/negative 分类 |
| `/api/yolo-recognize` | POST | 对原始大图做二维码和 PTS 检测、配对、裁剪 |
| `/api/crops/<filename>` | GET | 返回 YOLO 裁剪出来的 PTS 图片 |
| `/api/reverse-geocode` | GET | 把经纬度转换成省市地址 |

## 21. 这个文件中的几个关键设计

### 21.1 图片通过 base64 在前后端传输

前端把图片转成文本，后端再解码回图片。

优点：

- 实现简单。
- 可以直接放进 JSON。

缺点：

- base64 会让数据体积变大。
- 超大图片上传时可能更慢。

### 21.2 临时文件用完就删

`/api/recognize` 和 `/api/yolo-recognize` 都会创建临时文件。

但它们都用了：

```python
finally:
    os.unlink(tmp.name)
```

这说明程序考虑到了临时上传文件的清理问题。

### 21.3 YOLO 模型启动时加载

YOLO 模型在程序启动时加载一次。

这样用户请求来了以后，不需要每次重新加载模型，速度更快。

### 21.4 裁剪图另有后台清理

YOLO 裁剪出的 PTS 图片需要短时间保存，因为前端还要访问它们。

所以这些裁剪图不是马上删除，而是放到 `TEMP_CROPS_DIR`，再由后台线程定期清理。

### 21.5 HTTPS 是为了浏览器权限

使用 `cert.pem` 和 `key.pem` 启动 HTTPS，对这个项目很重要。

原因是前端需要：

- 调用摄像头
- 获取定位

这些能力在现代浏览器中通常要求 HTTPS。

## 22. 对编程小白最重要的理解

如果你只记住一句话：

`app.py` 是网页和 AI 模型之间的“中转站”。

它自己不负责训练模型，也不是主要的 AI 算法文件。它负责把前端传来的图片变成后端模型能处理的文件，再把模型结果变成前端能显示的 JSON。

更具体一点：

- 网页发图片过来。
- `app.py` 收图片。
- `app.py` 临时保存图片。
- `app.py` 调用 YOLO 或分类模型。
- 模型返回结果。
- `app.py` 把结果返回给网页。

## 23. 如果以后要修改功能，通常会改哪里

| 需求 | 主要修改位置 |
|---|---|
| 默认打开英文页面 | `app.py` 的首页接口 `/` |
| 修改网页按钮和文字 | `static/index.html` 或 `static/index-EN-US.html` |
| 修改 PTS 阴阳性分类逻辑 | `recognize.py` |
| 修改二维码和 PTS 检测、配对、裁剪逻辑 | `yolo_recognize.py` |
| 修改 YOLO 模型路径 | `app.py` 中的 `yolo_model_path` |
| 修改服务端口 | `app.py` 中的 `port=10086` |
| 修改定位接口 | `app.py` 中的 `/api/reverse-geocode` 部分 |
| 修改临时裁剪图清理规则 | `yolo_recognize.py` 和 `app.py` 的 `_cleanup_loop()` |

## 24. 小结

`app.py` 是整个检测系统的后端主入口。它把前端网页、YOLO 检测模型、PTS 分类模型、临时图片文件、定位服务和 HTTPS 服务串联在一起。

它的核心价值不是“自己完成识别”，而是“组织识别流程”：

1. 启动服务。
2. 提供网页。
3. 接收图片。
4. 调用模型。
5. 返回结果。
6. 管理临时文件。
7. 支持定位显示。

理解了 `app.py`，就理解了这个项目从网页到模型之间的主干流程。
