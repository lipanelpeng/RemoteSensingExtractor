# 文字提示遥感影像地物自动提取与一键出图工具

这是一个可在 Windows 11 本地运行的 Python 课程作业项目。上传遥感影像并输入
`building`、`tree`、`car`、`water`、`road` 等英文提示词后，程序会自动完成：

1. GeoTIFF/普通图片读取；GeoTIFF 多波段选择、16-bit 拉伸和大图降采样；
2. 把工作影像切成带重叠区域的瓦片，每块用 `LangSAM` 的 GroundingDINO + SAM 检测并分割；
3. 过滤覆盖瓦片面积异常大的独立目标候选，跨块去重后拼接实例；
4. 统计独立目标数、目标像素覆盖率和实际物理面积；
5. 生成“原图 / 半透明高亮叠加”成品对比图；
6. 下载 PNG 成品图、分割掩膜 GeoTIFF；带地理参考的输入还可下载 GeoJSON。

项目默认针对 **Windows 11、16 GB 内存、RTX 5060 Laptop 8 GB 显存** 调优：

- SAM 使用轻量的 `vit_b`，避免 LangSAM 默认 `vit_h` 的高显存占用；
- CUDA 推理使用 `inference_mode` 与 FP16 autocast；权重仍为 FP32，兼顾速度和数值稳定性；
- 每个进程只创建一个 LangSAM 单例，模型只加载一次，推理任务串行执行；
- GroundingDINO 的候选框先按置信度截取前 48 个，再送入 SAM，避免大量框同时生成掩膜；
- 每次推理后执行 Python 垃圾回收和 `torch.cuda.empty_cache()`；
- 默认按 1024 px 瓦片、256 px 重叠推理，相邻块重复目标通过实例 IoU/包含率去除；
- `building`、`car` 等独立目标可使用面积占比规则剔除“一整片山地被当成一栋建筑”的异常候选；
- GeoTIFF 工作网格最长边默认 4096 px，通过 Rasterio `out_shape` 读取，随后分块送入模型；
- 普通 JPG/PNG 超过 1 亿像素时给出明确提示，避免 Pillow 解压时耗尽内存。

> 重要限制：文字提示模型的结果受影像分辨率、目标大小、视角和阈值影响。它适合课程演示
> 与快速初筛，不应直接替代测绘、权属或工程验收。模型没有在目标数据集上微调时，
> 少量误检、漏检及边界偏差是正常现象。

## 一、项目结构

```text
D:\RemoteSensingExtractor\
├─ app.py                       # Gradio 界面、交互事件、成果下载
├─ core\
│  ├─ __init__.py
│  ├─ preprocess.py             # 影像读取、地理元信息、2%–98% 拉伸、大图保护
│  ├─ segmenter.py              # LangSAM 单例、GroundingDINO+SAM、显存管理
│  ├─ tiler.py                  # 重叠瓦片、逐块推理、实例拼接流程
│  ├─ postprocess.py            # 实例裁剪、异常大面积过滤、跨块去重
│  └─ visualize.py              # 统计、成品图、GeoTIFF 与 GeoJSON 导出
├─ tools\
│  └─ check_environment.py      # 不加载模型的环境/CUDA 自检
├─ tests\
│  ├─ test_core.py              # 不下载模型的核心回归测试
│  ├─ test_tiling.py            # 分块、面积过滤、跨块去重测试
│  └─ test_app.py               # 界面事件与下载文件测试
├─ requirements.txt             # 完整直接依赖及固定版本
├─ README.md
└─ .gitignore
```

程序首次运行后会创建以下目录：

```text
D:\RemoteSensingExtractor\
├─ data\
│  ├─ model_cache\              # Hugging Face / Torch 模型权重缓存
│  └─ matplotlib\               # Matplotlib 字体与配置缓存
└─ outputs\
   ├─ .gradio_temp\             # Gradio 上传与下载临时文件
   └─ 20261223_153000_xxxx\     # 每次运行一个独立成果目录
      ├─ result.png             # 成品对比图
      ├─ mask.tif               # 工作分辨率二值掩膜（255=目标）
      └─ result.geojson         # 仅带 CRS/有效仿射变换时存在
```

`app.py` 在导入 Matplotlib 和 Gradio 之前设置 `HF_HOME`、`TORCH_HOME`、
`GRADIO_TEMP_DIR` 与 `MPLCONFIGDIR`，所以模型权重和程序生成的文件默认都保存在
`D:\RemoteSensingExtractor` 下。

## 二、模块职责与关键约定

### 1. `core/preprocess.py`

- `.tif/.tiff` 交给 Rasterio；优先识别颜色解释为 Red/Green/Blue 的三个波段，
  否则取不含 alpha 的前三个波段。单波段复制成 RGB，双波段用第二波段补足蓝色。
- 各波段用有效像素的 2%–98% 分位数独立线性拉伸到 uint8，NoData/NaN/无穷值不参与统计。
- `out_shape` 让 GDAL 在读取阶段返回最长边不超过 `MAX_IMAGE_SIDE` 的数据，默认 4096 px。
- JPG/PNG 经 EXIF 方向校正、转 RGB，并用 Lanczos 缩小；JPEG 会在解码阶段先 `draft`。
- 普通图片没有可信地理坐标，因此绝不会伪造 CRS 或物理面积。

### 2. `core/segmenter.py`

- 使用 `from samgeo.text_sam import LangSAM`，模型类型固定为 `vit_b`。
- LangSAM 的 GroundingDINO 与 SAM predictor 通过公开方法分两步调用。这样可以在进入 SAM
  前限制候选框数量；结果与 LangSAM 顶层预测流程一致，但显存峰值更可控。
- GroundingDINO 接收点号分隔的英文 caption；界面会先把 `building, car` 规范成
  `building . car .`。
- `box_threshold` 控制检测框得分门槛，`text_threshold` 控制短语与候选框的匹配门槛。
  两者降低通常增加检出，也会增加误检。
- 若没有 `cuda`，代码会回退 CPU 以保证功能可演示，但速度会慢很多；正常交付环境应启用
  CUDA。是否使用 FP16 autocast 会显示在网页运行信息里。

### 3. `core/tiler.py` 与 `core/postprocess.py`

- 瓦片按行优先滑窗；相邻块重叠区域保证横跨边界的建筑至少在部分瓦片中完整出现。
- 每个块先返回独立实例，裁剪为只覆盖自身外接矩形的紧凑掩膜，不保存多张整图大小的数组。
- `building`、`car` 等默认拒绝覆盖单块面积超过 20% 的实例；该规则可由界面调整。
- 水体、道路、林地等天然连续或大面积类别不套用该上限，避免把整片水体误删。
- 跨块实例按检测得分从高到低去重：同类别掩膜 IoU ≥ 0.45，或较小掩膜有 75% 以上被另一
  掩膜包含时，视为同一目标。最终数量是去重后的实例数，而不是合并掩膜的连通区域数。

### 4. `core/visualize.py`

- 界面中的“目标数量”优先采用分块流程去重后的实例数；底层 `analyze_mask()` 仍提供
  4 连通区域数作为不依赖模型的独立统计手段。
- “像素面积占比”是合并后的唯一目标像素数除以整张工作影像像素数。
- 有 CRS 与有效仿射变换时，先由掩膜生成多边形，从源 CRS 转到 WGS84，再转到全球等积的
  Equal Earth 投影求平方米面积。不会把经纬度或 Web Mercator 平面坐标直接当米。
- GeoJSON 使用 WGS84/CRS84，一个连通区域对应一个 Polygon/MultiPolygon Feature。
- 导出文件和统计都位于**工作分辨率网格**。例如原图 12000×8000、最长边限制 4096 时，
  实际处理网格约为 4096×2731，再切成重叠瓦片推理，仿射变换已按比例缩放。GeoJSON 因此是快速提取边界，
  不是原始全分辨率上的地籍级边界。

## 三、从零创建环境并启动

本机默认 Python 3.15 不适合这套依赖，以下命令明确使用 **Python 3.11**。建议使用
Miniconda 或 Anaconda 的 “Anaconda Prompt / PowerShell Prompt”。下面的 prefix 环境
放在 D 盘项目目录内，因此依赖包也不会装进项目外的虚拟环境。

### 1. 创建并激活环境

在 **Anaconda Prompt** 中执行：

```bat
cd /d D:\RemoteSensingExtractor
conda create --prefix D:\RemoteSensingExtractor\.venv python=3.11 -y
conda activate D:\RemoteSensingExtractor\.venv
set PYTHONUTF8=1
chcp 65001 >nul
python --version
```

最后一条应显示 `Python 3.11.x`。若使用 PowerShell，激活命令仍是：

```powershell
Set-Location D:\RemoteSensingExtractor
conda activate D:\RemoteSensingExtractor\.venv
$env:PYTHONUTF8 = "1"
chcp 65001
```

### 2. 先安装 RTX 50 系列可用的 PyTorch CUDA

RTX 5060 Laptop 属于 Blackwell 架构，应使用包含新架构内核的 **cu128** 构建。这里固定为
已经配对验证的 `torch 2.7.1 + torchvision 0.22.1`：

```bat
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
```

立即验证 PyTorch 是否真的能使用显卡：

```bat
python -c "import torch; print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA 不可用')"
```

预期看到版本号含 `+cu128`、`torch.version.cuda` 为 `12.8`、第三项为 `True`，最后显示
`NVIDIA GeForce RTX 5060 Laptop GPU`。`nvidia-smi` 显示的是驱动支持的最高 CUDA 版本，
不等于 PyTorch 内置的 CUDA 版本；两者不必完全相同。

### 3. 安装项目依赖

`groundingdino-py` 的 `setup.py` 会用 UTF-8 写 README，却没有给 `open()` 指定编码。
在中文 Windows 的 GBK 默认编码下，它会报 `UnicodeDecodeError: 'gbk' codec...`。
因此安装前必须在同一终端启用 Python UTF-8 模式并切换终端代码页：

```bat
set PYTHONUTF8=1
chcp 65001 >nul
```

```bat
python -m pip install -r requirements.txt
```

`requirements.txt` 中的 `torch==2.7.1` 与刚安装的 `2.7.1+cu128` 匹配，pip 会保留 CUDA
构建。若 pip 提出要重新安装 CUDA 版，请停止并检查此前是否误装了 CPU 版。

运行自检：

```bat
python tools\check_environment.py
```

所有依赖存在且脚本返回码为 0 时，会列出显卡名称、算力和可用显存。

### 4. 启动网页

```bat
python app.py
```

终端出现 `Running on local URL: http://127.0.0.1:7860` 后，浏览器会自动打开。首次点击
“一键提取并出图”时，程序会联网下载 GroundingDINO 与 SAM `vit_b` 权重到
`D:\RemoteSensingExtractor\data\model_cache`，第一次会比后续慢。模型加载成功后常驻显存。

关闭程序在终端按 `Ctrl+C`。修改 Python 源码、环境变量或依赖后要重新启动 `app.py`。

## 四、现场演示建议

1. 大范围影像保持默认 `1024 px` 分块和 `256 px` 重叠；建筑极小时可试 `768` 或
   `512 px` 分块，但推理块数更多、耗时更长。
2. 默认从 `box_threshold=0.35`、`text_threshold=0.30` 开始。
3. 漏检较多时，把两个阈值每次降低约 0.03–0.05；误检较多时逐步提高。
4. 提示词要具体。`solar panel`、`swimming pool` 通常比泛泛的 `object` 更稳定；
   当前权重面向英文，中文提示会被界面拒绝。
5. 如果 `building` 仍把整片地形识别成一个目标，可把“单个独立目标最大面积占比”由
   `0.20` 降到 `0.10–0.15`。水体、道路等连续类别不使用该上限。

可选环境变量（在启动 `app.py` 的同一个终端设置）：

```powershell
$env:MAX_IMAGE_SIDE="2048"   # 显存/内存更紧张时使用，默认 4096
$env:MAX_DETECTIONS="24"     # 每个块的候选框更少，默认 48，允许 1–128
$env:APP_PORT="7861"         # 7860 被占用时更换端口
python app.py
```

CMD 中对应写法为 `set MAX_IMAGE_SIDE=2048`。`SAM_MODEL_TYPE` 只接受 `vit_b`。

## 五、运行测试

测试不下载任何模型权重，也不会初始化 CUDA。

```bat
python -m pip install "pytest>=8,<10"
python -m pytest tests -q --basetemp D:\RemoteSensingExtractor\work\pytest_temp
```

测试会用临时合成的 16-bit 四波段 UTM GeoTIFF 验证：RGB 选择、2%–98% 拉伸、
降采样仿射变换、连通目标数、像素占比、等积物理面积、GeoTIFF/GeoJSON 导出以及
“未检测到目标仍可出图”。分块测试还会验证重叠窗口覆盖、42% 异常建筑候选被拒绝、
同一建筑跨块出现时只计一次，以及全局坐标映射。普通 PNG/JPG 路径也在测试范围内。
真实模型推理需要按上一节安装完整依赖并联网下载权重，因此不放在无模型的核心单测中。

## 六、常见报错排查

### 1. `torch.cuda.is_available()` 为 `False`

先看 `torch.__version__` 是否含 `+cu128`。若为 `+cpu` 或没有 CUDA 后缀，说明装成了
CPU 版，在本环境执行：

```bat
python -m pip uninstall -y torch torchvision
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
```

同时确认使用的是本项目的 prefix 环境：`where python` 应指向
`D:\RemoteSensingExtractor\.venv\python.exe`。

### 2. Windows 下 GDAL / Rasterio 安装失败

本项目不需要单独运行 `pip install GDAL` 或 `conda install gdal`。现代 Windows 的
Rasterio wheel 已自带 GDAL/PROJ 运行库，直接执行：

```bat
python -m pip install --only-binary=:all: --force-reinstall --no-deps "rasterio>=1.4,<2"
python -c "import rasterio; print(rasterio.__version__, rasterio.__gdal_version__)"
```

若曾混装 conda-forge 的 GDAL 与 pip 包，最稳妥是删掉本项目 `.venv` 后按第三节重建，
不要同时从 conda 和 pip 安装同一批地理库。

### 3. `groundingdino-py` 或 `segment-geospatial` 安装失败

- 若错误含 `UnicodeDecodeError: 'gbk' codec`，原因是 GroundingDINO 源码包在中文
  Windows 下构建时读错了 README 编码。先执行 `set PYTHONUTF8=1` 和
  `chcp 65001 >nul`，再重新运行 pip；不需要手工修改第三方包源码。

确认 Python 是 3.11、先装的是 cu128 PyTorch，再重试：

```bat
python -m pip install --no-build-isolation "groundingdino-py==0.4.0"
python -m pip install "segment-geospatial[text]==1.6.0"
```

`groundingdino-py` 目前以源码包发布。一般安装只需几秒；若 pip 仍尝试编译 C++/CUDA
扩展，请安装 Visual Studio Build Tools 的“使用 C++ 的桌面开发”工作负载和 CUDA Toolkit
12.8，并在 **x64 Native Tools Command Prompt** 中重新激活环境。不要安装来源不明的
预编译 wheel。

### 4. Hugging Face 权重下载失败或缓存权限不足

- 确保 `D:\RemoteSensingExtractor\data\model_cache` 可写，剩余空间至少数 GB；
- 首次运行必须能访问 Hugging Face 与 PyTorch 模型服务器；需要代理时先给终端配置系统代理；
- 若中断后缓存残缺，可关闭程序，把 `data\model_cache\huggingface` 中对应未完成文件删除后重试；
- 不要把 `HF_HOME` 或 `TORCH_HOME` 指到不可写目录，也不要强行设置禁用符号链接的环境变量。

### 5. 显存不足（CUDA out of memory）

程序会给出中文提示，并已自动清理缓存。继续降低工作尺寸后重启：

```bat
set MAX_IMAGE_SIDE=2048
set MAX_DETECTIONS=24
python app.py
```

同时关闭游戏、其他推理程序和占用显存的浏览器硬件加速页面。不要改用 `vit_h`；
8 GB 显存不适合该默认权重。也可在界面中把分块从 `1024` 降到 `768/512`、减少重叠或把
`MAX_DETECTIONS` 降到 24。

### 6. 未检测到目标

这不是程序崩溃。图片中目标过小、遮挡、颜色异常、提示词不具体或阈值过高都会导致空结果。
成品图仍会生成并显示 `No target detected`，统计为 0。按“现场演示建议”降低阈值或更换英文词。

### 7. 页面打不开或端口被占用

```powershell
$env:APP_PORT="7861"
python app.py
```

再访问 `http://127.0.0.1:7861`。如果只想局域网其他设备访问，可设置
`$env:APP_HOST="0.0.0.0"`；课程演示默认仅绑定本机更安全。

### 8. 大范围影像为什么仍然不是原始全分辨率成果

为满足 16 GB 内存与 8 GB 显存约束，输入先映射到最长边不超过 4096 px 的工作网格，
再以 1024 px 左右的重叠瓦片送入模型。这样既避免整图被缩到约 800 px 后小目标消失，
也避免一张 4000 px 大图直接进入 SAM。PNG、TIF 掩膜、GeoJSON 及面积统计对应工作网格；
需要原始全分辨率成果时，仍应按原始栅格窗口设计外部分块任务。普通 PNG/JPG 超过 1 亿
像素时会被拒绝，因为 Pillow 无法像 GDAL 一样按窗口只解压目标区域；请先切片或转为 COG/GeoTIFF。

## 七、依赖与参考

- [segment-geospatial 官方仓库](https://github.com/opengeos/segment-geospatial)
- [PyTorch 官方本地安装选择器](https://pytorch.org/get-started/locally/)
- [Rasterio 官方文档](https://rasterio.readthedocs.io/)
- [Gradio 官方文档](https://www.gradio.app/docs)

模型权重由其上游项目托管，首次运行自动下载；课程提交时源代码不包含数百 MB 的模型文件。
