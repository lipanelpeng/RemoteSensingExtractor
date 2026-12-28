"""不加载模型权重的环境自检脚本。"""

from __future__ import annotations

import importlib.util
import platform
import sys


def main() -> int:
    print(f"Python    : {sys.version.split()[0]} ({platform.machine()})")
    if sys.version_info[:2] != (3, 11):
        print("警告：本项目依赖组合按 Python 3.11 固定，请优先使用 3.11。")

    required = [
        "torch",
        "torchvision",
        "samgeo",
        "groundingdino",
        "gradio",
        "rasterio",
        "matplotlib",
        "cv2",
        "shapely",
        "pyproj",
    ]
    missing = [name for name in required if importlib.util.find_spec(name) is None]
    if missing:
        print("缺少模块：" + ", ".join(missing))
    else:
        print("依赖模块  : 全部存在")

    try:
        import torch

        print(f"PyTorch   : {torch.__version__}")
        print(f"CUDA 构建 : {torch.version.cuda}")
        print(f"CUDA 可用 : {torch.cuda.is_available()}")
        if torch.cuda.is_available():
            print(f"显卡      : {torch.cuda.get_device_name(0)}")
            capability = torch.cuda.get_device_capability(0)
            print(f"算力      : sm_{capability[0]}{capability[1]}")
            free, total = torch.cuda.mem_get_info()
            print(f"显存      : 可用 {free / 1024**3:.2f} / 总计 {total / 1024**3:.2f} GiB")
        else:
            print("提示：如果不是 cu128 构建，RTX 50 系列通常无法被旧 CUDA 构建识别。")
    except ImportError:
        print("PyTorch 未安装，无法检查 CUDA。")
        return 1

    return 1 if missing or not torch.cuda.is_available() else 0


if __name__ == "__main__":
    raise SystemExit(main())
