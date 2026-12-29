"""掩膜统计、专题成品图绘制以及地理结果导出。"""

from __future__ import annotations

import json
import math
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import matplotlib

matplotlib.use("Agg")

import cv2
import matplotlib.pyplot as plt
import numpy as np
import rasterio
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from pyproj import CRS, Transformer
from rasterio.features import shapes
from shapely import transform as transform_coordinates
from shapely.geometry import mapping, shape
from shapely.geometry.base import BaseGeometry

from core.preprocess import RasterProfile


@dataclass(frozen=True)
class AnalysisMetrics:
    """针对工作影像中二值掩膜的统计结果。"""

    target_count: int
    target_pixels: int
    image_pixels: int
    coverage_percent: float
    area_m2: float | None
    has_georeference: bool


def _as_binary_mask(mask: np.ndarray, shape_wh: tuple[int, int]) -> np.ndarray:
    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2 or binary.shape != shape_wh:
        raise ValueError("掩膜必须是 H×W 的二维数组，并与工作影像尺寸一致。")
    return binary


def _polygonize(mask: np.ndarray, profile: RasterProfile) -> Iterator[BaseGeometry]:
    """逐连通多边形产出几何对象，避免构造完整 GeoJSON 后再次占用一份内存。"""

    source = mask.astype(np.uint8, copy=False)
    for geometry_mapping, value in shapes(
        source,
        mask=mask,
        connectivity=4,
        transform=profile.working_transform(),
    ):
        if int(value) == 1:
            yield shape(geometry_mapping)


def _wgs84_transformer(source_crs_wkt: str) -> Transformer:
    source_crs = CRS.from_user_input(source_crs_wkt)
    return Transformer.from_crs(source_crs, CRS.from_epsg(4326), always_xy=True)


def _to_wgs84(geometry: BaseGeometry, source_crs_wkt: str) -> BaseGeometry:
    transformer = _wgs84_transformer(source_crs_wkt)

    def project(coordinates: np.ndarray) -> np.ndarray:
        x_values, y_values = transformer.transform(
            coordinates[:, 0], coordinates[:, 1]
        )
        return np.column_stack((x_values, y_values))

    return transform_coordinates(geometry, project)


def _to_equal_earth(geometry_wgs84: BaseGeometry) -> BaseGeometry:
    """投影到全球等积的 Equal Earth，而不是直接用经纬度或 Web Mercator 算面积。"""

    equal_earth = CRS.from_proj4(
        "+proj=eqearth +datum=WGS84 +units=m +no_defs"
    )
    transformer = Transformer.from_crs(
        CRS.from_epsg(4326), equal_earth, always_xy=True
    )

    def project(coordinates: np.ndarray) -> np.ndarray:
        x_values, y_values = transformer.transform(
            coordinates[:, 0], coordinates[:, 1]
        )
        return np.column_stack((x_values, y_values))

    return transform_coordinates(geometry_wgs84, project)


def analyze_mask(mask: np.ndarray, profile: RasterProfile) -> AnalysisMetrics:
    """统计连通目标数量、像素覆盖率；有地理参考时计算椭球面积。"""

    binary = _as_binary_mask(mask, (profile.height, profile.width))
    target_pixels = int(np.count_nonzero(binary))
    image_pixels = int(profile.width * profile.height)
    coverage = 100.0 * target_pixels / image_pixels if image_pixels else 0.0

    if target_pixels == 0:
        count = 0
    else:
        # connectivity=4 与 GeoJSON 的 connectivity=4 保持一致，避免“统计一个、
        # 导出两个”这种仅在角点相接时的计数差异。
        component_total, _ = cv2.connectedComponents(
            binary.astype(np.uint8), connectivity=4
        )
        count = int(component_total - 1)

    area_m2: float | None = None
    if profile.is_georeferenced and profile.crs_wkt:
        if target_pixels == 0:
            area_m2 = 0.0
        else:
            total_area = 0.0
            for polygon in _polygonize(binary, profile):
                geographic = _to_wgs84(polygon, profile.crs_wkt)
                total_area += float(_to_equal_earth(geographic).area)
            area_m2 = total_area if math.isfinite(total_area) else None

    return AnalysisMetrics(
        target_count=count,
        target_pixels=target_pixels,
        image_pixels=image_pixels,
        coverage_percent=coverage,
        area_m2=area_m2,
        has_georeference=profile.is_georeferenced,
    )


def save_mask_geotiff(
    mask: np.ndarray, profile: RasterProfile, output_path: str | Path
) -> Path:
    """导出工作分辨率的 uint8 GeoTIFF；255 是目标，0 是背景/NoData。"""

    binary = _as_binary_mask(mask, (profile.height, profile.width))
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    parameters: dict[str, object] = {
        "driver": "GTiff",
        "height": profile.height,
        "width": profile.width,
        "count": 1,
        "dtype": "uint8",
        "nodata": 0,
        "compress": "deflate",
        "BIGTIFF": "IF_SAFER",
    }
    if profile.crs_wkt:
        parameters["crs"] = profile.crs_wkt
    if profile.is_georeferenced:
        parameters["transform"] = profile.working_transform()
    if min(profile.width, profile.height) >= 256:
        parameters.update({"tiled": True, "blockxsize": 256, "blockysize": 256})

    from rasterio.errors import NotGeoreferencedWarning

    with warnings.catch_warnings():
        # 普通航拍图片会导出一个不带坐标的 TIFF；这是预期行为，不应反复警告用户。
        warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)
        with rasterio.open(path, "w", **parameters) as destination:
            destination.write(binary.astype(np.uint8) * 255, 1)
            destination.update_tags(
                source=profile.source_name,
                resolution_note=(
                    f"工作分辨率 {profile.width}x{profile.height}; "
                    f"原始尺寸 {profile.original_width}x{profile.original_height}"
                ),
            )
    return path


def save_geojson(
    mask: np.ndarray,
    profile: RasterProfile,
    output_path: str | Path,
    label: str,
) -> Path | None:
    """将每个 4 连通区域导出为 WGS84 GeoJSON 多边形。

    输入没有 CRS/有效仿射变换时返回 ``None``：脱离坐标系的“GeoJSON”没有地理
    意义，因此界面不会提供一个看似可用、实际无法叠加的矢量文件。
    """

    binary = _as_binary_mask(mask, (profile.height, profile.width))
    if not profile.is_georeferenced or not profile.crs_wkt:
        return None

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    features: list[dict[str, object]] = []
    for index, polygon in enumerate(_polygonize(binary, profile), start=1):
        geographic = _to_wgs84(polygon, profile.crs_wkt)
        features.append(
            {
                "type": "Feature",
                "id": index,
                "properties": {
                    "id": index,
                    "label": label,
                    "source": "LangSAM (GroundingDINO + SAM vit_b)",
                },
                "geometry": mapping(geographic),
            }
        )

    collection = {
        "type": "FeatureCollection",
        "name": f"{Path(profile.source_name).stem}_{label}",
        "crs": {
            "type": "name",
            "properties": {"name": "urn:ogc:def:crs:OGC:1.3:CRS84"},
        },
        "features": features,
    }
    with path.open("w", encoding="utf-8") as handle:
        json.dump(collection, handle, ensure_ascii=False, separators=(",", ":"))
    return path


def render_result_figure(
    rgb: np.ndarray,
    mask: np.ndarray,
    metrics: AnalysisMetrics,
    prompt: str,
    profile: RasterProfile,
    output_path: str | Path,
    box_threshold: float,
    text_threshold: float,
) -> Path:
    """生成左侧原图、右侧半透明高亮的横版成品 PNG。"""

    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("成品图需要 H×W×3 的 RGB 数组。")
    binary = _as_binary_mask(mask, image.shape[:2])
    display_image = image
    display_binary = binary
    display_max_side = 1600
    if max(image.shape[:2]) > display_max_side:
        # 分块统计可以运行在最高 4096 像素的工作网格上，但 PNG 对比图只需足够清晰；
        # 缩略显示可避免 Matplotlib 对超大浮点图层进行描边时占用额外内存。
        display_scale = display_max_side / max(image.shape[:2])
        display_width = max(1, round(image.shape[1] * display_scale))
        display_height = max(1, round(image.shape[0] * display_scale))
        display_image = cv2.resize(
            image, (display_width, display_height), interpolation=cv2.INTER_AREA
        )
        display_binary = (
            cv2.resize(
                binary.astype(np.uint8),
                (display_width, display_height),
                interpolation=cv2.INTER_NEAREST,
            )
            > 0
        )
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    figure = plt.figure(figsize=(15.2, 8.7), dpi=140, facecolor="#f4f7f5")
    grid = figure.add_gridspec(
        1, 2, left=0.035, right=0.975, top=0.845, bottom=0.115, wspace=0.045
    )
    left = figure.add_subplot(grid[0, 0])
    right = figure.add_subplot(grid[0, 1])

    figure.suptitle(
        "Prompt-Guided Remote Sensing Extraction",
        x=0.5,
        y=0.965,
        fontsize=20,
        fontweight="bold",
        color="#17372f",
    )
    short_prompt = prompt if len(prompt) <= 70 else prompt[:67] + "..."
    figure.text(
        0.5,
        0.915,
        f'Prompt: "{short_prompt}"   |   box={box_threshold:.2f}   text={text_threshold:.2f}',
        ha="center",
        va="center",
        fontsize=11,
        color="#4e655e",
    )

    left.imshow(display_image)
    left.set_title("Input image", fontsize=13, fontweight="bold", pad=11, color="#23463d")
    left.set_axis_off()

    right.imshow(display_image)
    if metrics.target_pixels > 0:
        highlighted = np.ma.masked_where(~display_binary, display_binary)
        right.imshow(
            highlighted,
            cmap=ListedColormap(["#ffd23f"]),
            interpolation="nearest",
            alpha=0.48,
            vmin=0,
            vmax=1,
        )
        # 细描边让高亮在小目标上也清晰可辨。
        right.contour(
            display_binary.astype(np.uint8),
            levels=[0.5],
            colors=["#ffe978"],
            linewidths=1.0,
        )
        right.legend(
            handles=[
                Patch(
                    facecolor="#ffd23f",
                    edgecolor="#ffe978",
                    alpha=0.65,
                    label=f"Target: {short_prompt}",
                )
            ],
            loc="upper right",
            frameon=True,
            facecolor="#17372f",
            edgecolor="none",
            labelcolor="white",
            fontsize=9.5,
        )
    else:
        right.text(
            0.5,
            0.5,
            "No target detected\nTry lowering the thresholds",
            transform=right.transAxes,
            ha="center",
            va="center",
            fontsize=15,
            fontweight="bold",
            color="white",
            bbox={
                "boxstyle": "round,pad=0.8",
                "facecolor": "#17372f",
                "edgecolor": "none",
                "alpha": 0.88,
            },
        )
    right.set_title(
        "Segmentation overlay", fontsize=13, fontweight="bold", pad=11, color="#23463d"
    )
    right.set_axis_off()

    if metrics.has_georeference and metrics.area_m2 is not None:
        area_line = f"Physical area : {metrics.area_m2:,.1f} m2"
    elif metrics.has_georeference:
        area_line = "Physical area : 0.0 m2"
    else:
        area_line = "Physical area : N/A (no CRS)"
    badge = (
        f"Detected targets : {metrics.target_count}\n"
        f"Pixel coverage   : {metrics.coverage_percent:.2f}%\n"
        f"{area_line}"
    )
    right.text(
        0.985,
        0.022,
        badge,
        transform=right.transAxes,
        ha="right",
        va="bottom",
        family="monospace",
        fontsize=9.5,
        linespacing=1.35,
        color="white",
        bbox={
            "boxstyle": "round,pad=0.62",
            "facecolor": "#102d27",
            "edgecolor": "#8fd2b9",
            "linewidth": 0.8,
            "alpha": 0.9,
        },
    )

    size_note = (
        f"Working grid: {profile.width} x {profile.height} px  |  "
        f"Source: {profile.original_width} x {profile.original_height} px"
    )
    if profile.was_downsampled:
        size_note += "  |  auto-downsampled for CPU/GPU memory safety"
    figure.text(
        0.5,
        0.045,
        size_note,
        ha="center",
        va="center",
        fontsize=9.5,
        color="#597069",
    )

    figure.savefig(
        path,
        format="png",
        dpi=140,
        facecolor=figure.get_facecolor(),
        bbox_inches="tight",
        pad_inches=0.16,
    )
    plt.close(figure)
    return path
