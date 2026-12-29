"""大范围影像的重叠分块推理与跨块拼接。"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from core.postprocess import (
    PostprocessError,
    crop_instance,
    deduplicate_instances,
    filter_oversized_instances,
    render_instance_mask,
)

DEFAULT_TILE_SIZE = 1024
DEFAULT_TILE_OVERLAP = 256
DEFAULT_MAX_OBJECT_AREA_RATIO = 0.20


@dataclass(frozen=True)
class TileWindow:
    """工作影像中的一个瓦片窗口。"""

    index: int
    x: int
    y: int
    width: int
    height: int


@dataclass
class TiledExtractionResult:
    """整张工作网格的分块提取结果与可解释统计。"""

    mask: np.ndarray
    target_count: int
    tile_count: int
    raw_instance_count: int
    retained_after_filter: int
    rejected_area_count: int
    rejected_duplicate_count: int
    candidates_before_limit: int
    device: str
    used_fp16_autocast: bool
    tile_size: int
    overlap: int


def _positions(length: int, tile_size: int, overlap: int) -> list[int]:
    if length <= tile_size:
        return [0]
    stride = tile_size - overlap
    last = length - tile_size
    positions = list(range(0, last + 1, stride))
    if positions[-1] != last:
        positions.append(last)
    return positions


def sliding_windows(
    width: int,
    height: int,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: int = DEFAULT_TILE_OVERLAP,
) -> list[TileWindow]:
    """生成覆盖整幅影像的重叠瓦片，边缘不足一块时不补齐空白。"""

    if width <= 0 or height <= 0:
        raise PostprocessError("影像宽高必须为正整数。")
    if not isinstance(tile_size, int) or not 128 <= tile_size <= 2048:
        raise PostprocessError("分块尺寸必须是 128–2048 之间的整数。")
    if not isinstance(overlap, int) or not 0 <= overlap <= tile_size // 2:
        raise PostprocessError("分块重叠必须为整数，且不能超过分块尺寸的一半。")

    x_positions = _positions(width, tile_size, overlap)
    y_positions = _positions(height, tile_size, overlap)
    windows: list[TileWindow] = []
    for y in y_positions:
        for x in x_positions:
            tile_width = min(tile_size, width)
            tile_height = min(tile_size, height)
            windows.append(
                TileWindow(
                    index=len(windows),
                    x=x,
                    y=y,
                    width=tile_width,
                    height=tile_height,
                )
            )
    return windows


def _fallback_phrase(prompt: str) -> str:
    first = prompt.replace("，", ",").replace("。", ".").replace(",", ".").split(".")[0]
    return " ".join(first.lower().strip().split()) or "target"


def extract_tiled(
    rgb: np.ndarray,
    prompt: str,
    segmenter: Any,
    *,
    box_threshold: float = 0.35,
    text_threshold: float = 0.30,
    tile_size: int = DEFAULT_TILE_SIZE,
    overlap: int = DEFAULT_TILE_OVERLAP,
    max_object_area_ratio: float = DEFAULT_MAX_OBJECT_AREA_RATIO,
    iou_threshold: float = 0.45,
    use_fp16: bool = True,
    progress: Callable[[str, float], None] | None = None,
) -> TiledExtractionResult:
    """逐块检测、立即裁剪实例、过滤异常大面积目标，再去重并绘制总掩膜。

    逐块推理显著增大目标在模型输入中的相对尺寸。相邻块保留重叠区域，使横跨
    切块边界的目标至少在一张瓦片中完整出现；实例级去重随后消除重复计数。
    """

    image = np.asarray(rgb)
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise PostprocessError("分块流程需要 H×W×3 的 uint8 RGB 图像。")
    height, width = image.shape[:2]
    windows = sliding_windows(width, height, tile_size, overlap)
    total_tiles = len(windows)
    fallback_phrase = _fallback_phrase(prompt)

    candidates = []
    raw_instances = 0
    rejected_area = 0
    candidates_before_limit = 0
    device = "uninitialized"
    used_fp16 = False

    for tile in windows:
        if progress is not None:
            progress(f"分块 {tile.index + 1}/{total_tiles}：准备推理", tile.index / total_tiles)
        tile_rgb = np.ascontiguousarray(
            image[tile.y : tile.y + tile.height, tile.x : tile.x + tile.width]
        )

        def tile_progress(message: str, current: TileWindow = tile) -> None:
            if progress is not None:
                fraction = (current.index + 0.55) / total_tiles
                progress(f"分块 {current.index + 1}/{total_tiles}：{message}", fraction)

        result = segmenter.segment(
            tile_rgb,
            prompt,
            box_threshold=float(box_threshold),
            text_threshold=float(text_threshold),
            use_fp16=use_fp16,
            progress=tile_progress,
        )
        device = str(result.device)
        used_fp16 = bool(result.used_fp16_autocast)
        candidates_before_limit += int(result.candidates_before_limit)
        tile_pixels = int(tile.height * tile.width)

        local_instances = []
        if result.instances:
            for instance in result.instances:
                phrase = instance.phrase or fallback_phrase
                cropped = crop_instance(
                    instance.mask,
                    x_offset=tile.x,
                    y_offset=tile.y,
                    score=float(instance.score),
                    phrase=phrase,
                    tile_index=tile.index,
                    tile_pixels=tile_pixels,
                )
                if cropped is not None:
                    local_instances.append(cropped)
        elif np.any(result.mask):
            # 兼容只返回合并掩膜的旧分割器或测试替身。
            score = float(result.scores[0]) if len(result.scores) else 0.0
            phrase = (
                result.phrases[0]
                if result.phrases and result.phrases[0]
                else fallback_phrase
            )
            cropped = crop_instance(
                result.mask,
                x_offset=tile.x,
                y_offset=tile.y,
                score=score,
                phrase=phrase,
                tile_index=tile.index,
                tile_pixels=tile_pixels,
            )
            if cropped is not None:
                local_instances.append(cropped)

        raw_instances += len(local_instances)
        kept, rejected_here = filter_oversized_instances(
            local_instances, max_object_area_ratio
        )
        candidates.extend(kept)
        rejected_area += rejected_here
        if progress is not None:
            progress(
                f"分块 {tile.index + 1}/{total_tiles}：保留 {len(kept)} 个候选"
                + (f"，剔除 {rejected_here} 个异常大面积目标" if rejected_here else ""),
                (tile.index + 1) / total_tiles,
            )

    if progress is not None:
        progress(
            f"正在对 {len(candidates)} 个候选做跨块实例去重…",
            0.96,
        )
    accepted, rejected_duplicates = deduplicate_instances(
        candidates, iou_threshold=iou_threshold
    )
    final_mask = render_instance_mask(accepted, width, height)
    if progress is not None:
        progress(
            f"拼接完成：{len(accepted)} 个独立目标，去除 {rejected_duplicates} 个重复实例",
            1.0,
        )

    return TiledExtractionResult(
        mask=final_mask,
        target_count=len(accepted),
        tile_count=total_tiles,
        raw_instance_count=raw_instances,
        retained_after_filter=len(candidates),
        rejected_area_count=rejected_area,
        rejected_duplicate_count=rejected_duplicates,
        candidates_before_limit=candidates_before_limit,
        device=device,
        used_fp16_autocast=used_fp16,
        tile_size=tile_size,
        overlap=overlap,
    )
