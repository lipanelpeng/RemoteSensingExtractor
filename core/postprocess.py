"""分块检测结果的实例裁剪、面积过滤与跨块去重。"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


class PostprocessError(ValueError):
    """实例过滤或去重参数无效。"""


@dataclass(frozen=True)
class InstanceROI:
    """全局坐标中的一个实例。

    ``mask`` 只保存实例外接矩形内的紧凑布尔数组，不保存整张工作影像大小的掩膜。
    因此即使跨块检测出数百个候选，也不会建立 (N, H, W) 的巨大中间张量。
    """

    mask: np.ndarray
    x: int
    y: int
    score: float
    phrase: str
    tile_index: int
    tile_pixels: int
    area: int

    @property
    def width(self) -> int:
        return int(self.mask.shape[1])

    @property
    def height(self) -> int:
        return int(self.mask.shape[0])

    @property
    def area_ratio(self) -> float:
        return self.area / self.tile_pixels if self.tile_pixels else 0.0


# 这些地物天然可能覆盖整块或大半个瓦片，不能套用独立小目标的面积上限。
AREA_DOMINANT_KEYWORDS = (
    "water",
    "lake",
    "river",
    "sea",
    "ocean",
    "road",
    "highway",
    "forest",
    "woodland",
    "vegetation",
    "grass",
    "grassland",
    "field",
    "farmland",
    "cloud",
    "snow",
    "terrain",
    "mountain",
)


def label_is_area_dominant(phrase: str) -> bool:
    """判断地物是否属于面状/线状连续类别。"""

    normalized = " ".join(str(phrase).lower().strip().split())
    return any(keyword in normalized.split() for keyword in AREA_DOMINANT_KEYWORDS)


def crop_instance(
    mask: np.ndarray,
    *,
    x_offset: int,
    y_offset: int,
    score: float,
    phrase: str,
    tile_index: int,
    tile_pixels: int,
) -> InstanceROI | None:
    """把块内掩膜裁剪到外接矩形并转换为全局坐标。"""

    binary = np.asarray(mask, dtype=bool)
    if binary.ndim != 2:
        raise PostprocessError("实例掩膜必须是二维数组。")
    if not np.any(binary):
        return None
    if x_offset < 0 or y_offset < 0 or tile_pixels <= 0:
        raise PostprocessError("实例坐标或瓦片面积无效。")

    rows = np.flatnonzero(np.any(binary, axis=1))
    columns = np.flatnonzero(np.any(binary, axis=0))
    if rows.size == 0 or columns.size == 0:
        return None

    top, bottom = int(rows[0]), int(rows[-1]) + 1
    left, right = int(columns[0]), int(columns[-1]) + 1
    cropped = np.ascontiguousarray(binary[top:bottom, left:right])
    area = int(np.count_nonzero(cropped))
    return InstanceROI(
        mask=cropped,
        x=int(x_offset + left),
        y=int(y_offset + top),
        score=float(score),
        phrase=" ".join(str(phrase).lower().strip().split()) or "target",
        tile_index=int(tile_index),
        tile_pixels=int(tile_pixels),
        area=area,
    )


def filter_oversized_instances(
    instances: list[InstanceROI], max_object_area_ratio: float
) -> tuple[list[InstanceROI], int]:
    """拒绝在单个瓦片内占比异常大的独立目标候选。

    building、car 等实例通常只占瓦片很小一部分。整片山地被误识别成一栋建筑时，
    单个掩膜往往覆盖瓦片的大半；这一步会在跨块拼接之前将它剔除。水体和道路等
    连续地物不受该上限限制。
    """

    if not 0.01 <= float(max_object_area_ratio) <= 1.0:
        raise PostprocessError("单个目标最大面积占比必须在 0.01 到 1.0 之间。")
    kept: list[InstanceROI] = []
    rejected = 0
    for instance in instances:
        oversized = (
            not label_is_area_dominant(instance.phrase)
            and instance.area_ratio > float(max_object_area_ratio)
        )
        if oversized:
            rejected += 1
        else:
            kept.append(instance)
    return kept, rejected


def _normalized_label(phrase: str) -> str:
    label = " ".join(str(phrase).lower().strip().split())
    # GroundingDINO 偶尔会在相邻提示中返回单复数不同，但指的是同一类实例。
    if len(label) > 4 and label.endswith("s") and not label.endswith("ss"):
        label = label[:-1]
    return label


def _intersection_over_union(left: InstanceROI, right: InstanceROI) -> tuple[float, float]:
    """计算两个 ROI 实例的 IoU 与较小掩膜被覆盖比例。"""

    x0 = max(left.x, right.x)
    y0 = max(left.y, right.y)
    x1 = min(left.x + left.width, right.x + right.width)
    y1 = min(left.y + left.height, right.y + right.height)
    if x0 >= x1 or y0 >= y1:
        return 0.0, 0.0

    left_crop = left.mask[y0 - left.y : y1 - left.y, x0 - left.x : x1 - left.x]
    right_crop = right.mask[y0 - right.y : y1 - right.y, x0 - right.x : x1 - right.x]
    intersection = int(np.count_nonzero(left_crop & right_crop))
    if intersection == 0:
        return 0.0, 0.0
    union = left.area + right.area - intersection
    smaller = min(left.area, right.area)
    return (
        intersection / union if union else 0.0,
        intersection / smaller if smaller else 0.0,
    )


def deduplicate_instances(
    instances: list[InstanceROI],
    iou_threshold: float = 0.45,
    containment_threshold: float = 0.75,
) -> tuple[list[InstanceROI], int]:
    """按得分从高到低去重，避免同一目标在相邻重叠瓦片中重复计数。

    IoU 处理位置略有偏移的两张掩膜；“较小掩膜被覆盖比例”处理一张掩膜是另一张
    的真子集，例如边界处只分割出一部分的重复目标。比较只发生在同一地物短语内。
    """

    if not 0.0 <= float(iou_threshold) <= 1.0:
        raise PostprocessError("IoU 阈值必须在 0 到 1 之间。")
    if not 0.0 <= float(containment_threshold) <= 1.0:
        raise PostprocessError("包含率阈值必须在 0 到 1 之间。")

    accepted: list[InstanceROI] = []
    duplicates = 0
    ordered = sorted(instances, key=lambda item: (-item.score, -item.area))
    for candidate in ordered:
        label = _normalized_label(candidate.phrase)
        duplicate = False
        for existing in accepted:
            if _normalized_label(existing.phrase) != label:
                continue
            iou, containment = _intersection_over_union(candidate, existing)
            if iou >= iou_threshold or containment >= containment_threshold:
                duplicate = True
                break
        if duplicate:
            duplicates += 1
        else:
            accepted.append(candidate)
    return accepted, duplicates


def render_instance_mask(
    instances: list[InstanceROI], width: int, height: int
) -> np.ndarray:
    """把去重后的紧凑实例绘制为整张工作网格的布尔掩膜。"""

    if width <= 0 or height <= 0:
        raise PostprocessError("输出掩膜尺寸无效。")
    output = np.zeros((height, width), dtype=bool)
    for instance in instances:
        if (
            instance.x < 0
            or instance.y < 0
            or instance.x + instance.width > width
            or instance.y + instance.height > height
        ):
            raise PostprocessError("实例坐标超出工作影像范围。")
        output[
            instance.y : instance.y + instance.height,
            instance.x : instance.x + instance.width,
        ] |= instance.mask
    return output
