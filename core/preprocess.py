"""影像读取、地理信息解析、显示拉伸与大图降采样。

本模块不导入 PyTorch 或 SAMGeo，因此可以在没有 GPU 的环境中单独测试。
GeoTIFF 在工作网格超过安全上限时通过 Rasterio 的 ``out_shape`` 提前降采样；
默认上限为 4096 像素，随后再由分块模块以重叠瓦片送入模型，避免整图缩得太小。
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

SUPPORTED_EXTENSIONS = {".tif", ".tiff", ".jpg", ".jpeg", ".png"}
DEFAULT_MAX_SIDE = 4096
MAX_PLAIN_IMAGE_PIXELS = 100_000_000


class ImageLoadError(RuntimeError):
    """向界面返回的可读影像读取错误。"""


@dataclass(frozen=True)
class RasterProfile:
    """处理后的工作影像及其与原栅格之间的映射信息。"""

    source_name: str
    original_width: int
    original_height: int
    width: int
    height: int
    source_band_count: int
    selected_bands: tuple[int, ...]
    source_dtype: str
    crs_wkt: str | None
    # Affine 的六个有效系数：(a, b, c, d, e, f)。
    transform_original: tuple[float, float, float, float, float, float]
    is_georeferenced: bool

    @property
    def was_downsampled(self) -> bool:
        return self.width != self.original_width or self.height != self.original_height

    @property
    def scale_x(self) -> float:
        return self.original_width / self.width

    @property
    def scale_y(self) -> float:
        return self.original_height / self.height

    def working_transform(self) -> Any:
        """返回工作分辨率掩膜对应的仿射变换。

        导出掩膜和 GeoJSON 都位于工作分辨率网格上，因此这里把原仿射变换
        按 X/Y 方向分别缩放。GeoJSON 由此得到的是与当前推理图一致的近似边界，
        而非在原始全分辨率栅格上重新进行分割后的边界。
        """

        from rasterio import Affine

        original = Affine(*self.transform_original)
        return original @ Affine.scale(self.scale_x, self.scale_y)


@dataclass
class LoadedImage:
    """传给模型和可视化模块的统一图像对象。"""

    rgb: np.ndarray
    profile: RasterProfile


def _target_size(width: int, height: int, max_side: int) -> tuple[int, int]:
    if width <= 0 or height <= 0:
        raise ImageLoadError("影像尺寸无效。")
    scale = min(1.0, max_side / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))


def stretch_to_uint8(
    band: np.ndarray,
    valid_mask: np.ndarray | None = None,
    low_percentile: float = 2.0,
    high_percentile: float = 98.0,
) -> np.ndarray:
    """用有效像素的 2%–98% 分位数做线性拉伸并返回 uint8。

    每个波段独立计算分位数可以消除 16-bit 传感器量纲和常见色偏。NoData、
    NaN 与无穷值不参与统计，在输出中置为黑色。
    """

    array = np.asarray(band)
    if array.ndim != 2:
        raise ValueError("stretch_to_uint8 只接收二维单波段数组。")

    valid = np.isfinite(array)
    if valid_mask is not None:
        valid &= np.asarray(valid_mask, dtype=bool)
    if low_percentile < 0 or high_percentile > 100 or low_percentile >= high_percentile:
        raise ValueError("百分比范围必须满足 0 <= low < high <= 100。")

    output = np.zeros(array.shape, dtype=np.uint8)
    if not np.any(valid):
        return output

    # 转为 float32 后再计算，避免 uint16 相减溢出；输出始终保持紧凑的 uint8。
    working = np.asarray(array, dtype=np.float32)
    values = working[valid]
    low, high = np.percentile(values, [low_percentile, high_percentile])

    if not math.isfinite(float(low)) or not math.isfinite(float(high)):
        return output
    if float(high) <= float(low):
        # 常量影像没有对比度，用中灰显示，而不是产生除零。
        output[valid] = 128
        return output

    scaled = (working[valid] - low) * (255.0 / (high - low))
    output[valid] = np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    return output


def _select_bands(
    band_count: int, color_interp: list[Any]
) -> tuple[list[int], list[str | None]]:
    """优先 RGB 标记波段，否则取不含 alpha 的前三个波段。"""

    names = [str(item.name).lower() for item in color_interp]
    rgb_names = ("red", "green", "blue")
    rgb_indices: list[int] = []
    for name in rgb_names:
        try:
            rgb_indices.append(names.index(name))
        except ValueError:
            rgb_indices = []
            break
    if len(rgb_indices) == 3:
        return rgb_indices, names

    non_alpha = [index for index, name in enumerate(names) if name != "alpha"]
    if not non_alpha:
        non_alpha = list(range(band_count))
    return non_alpha[:3], names


def _load_geotiff(path: Path, max_side: int) -> LoadedImage:
    try:
        import rasterio
        from rasterio.enums import Resampling
        from rasterio.errors import NodataShadowWarning
    except ImportError as exc:  # pragma: no cover - 由环境缺失触发
        raise ImageLoadError("缺少 rasterio，请先安装 requirements.txt 中的依赖。") from exc

    try:
        with rasterio.open(path) as source:
            original_width, original_height = source.width, source.height
            target_width, target_height = _target_size(
                original_width, original_height, max_side
            )
            selected, _ = _select_bands(source.count, list(source.colorinterp))
            if not selected:
                raise ImageLoadError("GeoTIFF 中没有可用于显示的波段。")

            # out_shape 是内存保护的关键：Rasterio/GDAL 只返回目标尺寸的数据块。
            with warnings.catch_warnings():
                # 部分 RGBA 栅格同时写了 NoData 与 alpha 波段；本程序已显式排除
                # alpha，并坚持以 NoData 为有效像素依据，因此该提示不影响结果。
                warnings.filterwarnings(
                    "ignore",
                    category=NodataShadowWarning,
                )
                data = source.read(
                    indexes=[index + 1 for index in selected],
                    out_shape=(len(selected), target_height, target_width),
                    masked=True,
                    resampling=Resampling.bilinear,
                )
            masks = np.ma.getmaskarray(data)
            values = np.ma.getdata(data)
            stretched: list[np.ndarray] = []
            for index in range(len(selected)):
                valid = ~masks[index]
                stretched.append(stretch_to_uint8(values[index], valid_mask=valid))

            # 单波段复制为三通道；双波段时用第二波段补足蓝色，得到一致的 RGB 张量。
            if len(stretched) == 1:
                rgb = np.repeat(stretched[0][..., None], 3, axis=2)
            elif len(stretched) == 2:
                rgb = np.stack([stretched[0], stretched[1], stretched[1]], axis=2)
            else:
                rgb = np.stack(stretched[:3], axis=2)

            crs_wkt = source.crs.to_wkt() if source.crs is not None else None
            transform_tuple = (
                float(source.transform.a),
                float(source.transform.b),
                float(source.transform.c),
                float(source.transform.d),
                float(source.transform.e),
                float(source.transform.f),
            )
            has_real_transform = all(
                math.isfinite(value) for value in transform_tuple
            ) and transform_tuple != (
                1.0,
                0.0,
                0.0,
                0.0,
                1.0,
                0.0,
            )
            georeferenced = crs_wkt is not None and has_real_transform
            profile = RasterProfile(
                source_name=path.name,
                original_width=original_width,
                original_height=original_height,
                width=target_width,
                height=target_height,
                source_band_count=source.count,
                selected_bands=tuple(index + 1 for index in selected),
                source_dtype=str(source.dtypes[selected[0]]),
                crs_wkt=crs_wkt,
                transform_original=transform_tuple,
                is_georeferenced=georeferenced,
            )
            return LoadedImage(rgb=np.ascontiguousarray(rgb, dtype=np.uint8), profile=profile)
    except ImageLoadError:
        raise
    except Exception as exc:
        raise ImageLoadError(
            f"无法读取 GeoTIFF“{path.name}”。请确认文件未损坏、未加密，"
            "且不是 Rasterio/GDAL 不支持的压缩格式。"
        ) from exc


def _load_pillow_image(path: Path, max_side: int) -> LoadedImage:
    """读取普通 JPG/PNG；超大普通图片给出明确提示而不是强行解压。"""

    previous_limit = Image.MAX_IMAGE_PIXELS
    try:
        Image.MAX_IMAGE_PIXELS = MAX_PLAIN_IMAGE_PIXELS
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path) as opened:
                original_width, original_height = opened.size
                # EXIF 方向 5–8 表示旋转 90/270 度；逻辑显示尺寸应交换宽高。
                orientation = opened.getexif().get(274, 1)
                logical_width, logical_height = (
                    (original_height, original_width)
                    if orientation in {5, 6, 7, 8}
                    else (original_width, original_height)
                )
                if original_width * original_height > MAX_PLAIN_IMAGE_PIXELS:
                    raise ImageLoadError(
                        f"普通图片约 {original_width}×{original_height} 像素，超过安全上限 "
                        "1 亿像素。PNG/JPG 无法像 GeoTIFF 一样按窗口读取，请先切片，"
                        "或另存为带金字塔的 GeoTIFF 后再上传。"
                    )
                target_width, target_height = _target_size(
                    original_width, original_height, max_side
                )

                # draft 让 JPEG 解码器直接按缩小后的尺寸解码，可显著减少峰值内存。
                if opened.format == "JPEG" and target_width < original_width:
                    opened.draft("RGB", (target_width, target_height))

                oriented = ImageOps.exif_transpose(opened)
                shown_width, shown_height = oriented.size
                if max(shown_width, shown_height) > max_side:
                    oriented.thumbnail(
                        (max_side, max_side), Image.Resampling.LANCZOS
                    )
                if oriented.mode != "RGB":
                    oriented = oriented.convert("RGB")
                rgb = np.asarray(oriented, dtype=np.uint8).copy()
    except ImageLoadError:
        raise
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise ImageLoadError(f"无法读取图片“{path.name}”，文件可能已损坏或格式不受支持。") from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_limit

    height, width = rgb.shape[:2]
    profile = RasterProfile(
        source_name=path.name,
        original_width=logical_width,
        original_height=logical_height,
        width=width,
        height=height,
        source_band_count=3,
        selected_bands=(1, 2, 3),
        source_dtype="uint8",
        crs_wkt=None,
        transform_original=(1.0, 0.0, 0.0, 0.0, 1.0, 0.0),
        is_georeferenced=False,
    )
    return LoadedImage(rgb=np.ascontiguousarray(rgb), profile=profile)


def load_image(path: str | Path, max_side: int = DEFAULT_MAX_SIDE) -> LoadedImage:
    """读取支持的影像并按最长边限制自动降采样。

    默认保留到最长边 4096 像素，之后由分块器按最多 1024–1280 像素的窗口推理。
    GeoTIFF 保留 CRS 与缩放后的仿射变换供面积统计和导出使用；普通图片不带
    地理参考，仍可正常分割，但物理面积会显示为不可用。
    """

    if not isinstance(max_side, int) or not 32 <= max_side <= 8192:
        raise ImageLoadError("max_side 必须是 32–8192 之间的整数。")
    image_path = Path(path)
    if not image_path.exists() or not image_path.is_file():
        raise ImageLoadError("没有找到上传的影像文件。")
    extension = image_path.suffix.lower()
    if extension not in SUPPORTED_EXTENSIONS:
        raise ImageLoadError(
            "仅支持 .tif、.tiff、.jpg、.jpeg 和 .png 影像。"
        )
    if extension in {".tif", ".tiff"}:
        return _load_geotiff(image_path, max_side)
    return _load_pillow_image(image_path, max_side)
