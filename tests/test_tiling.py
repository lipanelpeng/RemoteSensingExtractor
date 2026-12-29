"""重叠分块、实例过滤与跨块去重的无模型测试。"""

from __future__ import annotations

import numpy as np
import pytest

from core.postprocess import (
    PostprocessError,
    crop_instance,
    deduplicate_instances,
    filter_oversized_instances,
    render_instance_mask,
)
from core.segmenter import SegmentationInstance, SegmentationResult
from core.tiler import extract_tiled, sliding_windows


def test_windows_cover_wide_scene_and_keep_requested_overlap() -> None:
    windows = sliding_windows(2175, 1180, tile_size=1024, overlap=256)
    assert len(windows) == 6
    assert sorted({window.x for window in windows}) == [0, 768, 1151]
    assert sorted({window.y for window in windows}) == [0, 156]
    for window in windows:
        assert window.width == 1024 and window.height == 1024
        assert 0 <= window.x <= 2175 - 1024
        assert 0 <= window.y <= 1180 - 1024

    with pytest.raises(PostprocessError):
        sliding_windows(1000, 1000, tile_size=1024, overlap=600)


def test_oversized_building_is_rejected_but_water_is_not() -> None:
    mask = np.zeros((100, 100), dtype=bool)
    mask[10:80, 10:70] = True  # 占瓦片 42%，与截图中的异常大面积误检类似。
    building = crop_instance(
        mask,
        x_offset=0,
        y_offset=0,
        score=0.8,
        phrase="building",
        tile_index=0,
        tile_pixels=10_000,
    )
    water = crop_instance(
        mask,
        x_offset=0,
        y_offset=0,
        score=0.8,
        phrase="water",
        tile_index=0,
        tile_pixels=10_000,
    )
    assert building is not None and water is not None
    kept, rejected = filter_oversized_instances([building, water], 0.25)
    assert kept == [water]
    assert rejected == 1


def test_duplicate_masks_from_overlapping_tiles_are_counted_once() -> None:
    first_mask = np.zeros((60, 60), dtype=bool)
    second_mask = np.zeros((60, 60), dtype=bool)
    first_mask[5:25, 5:25] = True
    second_mask[5:25, 5:25] = True
    first = crop_instance(
        first_mask,
        x_offset=50,
        y_offset=40,
        score=0.86,
        phrase="building",
        tile_index=0,
        tile_pixels=10_000,
    )
    shifted = crop_instance(
        second_mask,
        x_offset=51,
        y_offset=40,
        score=0.81,
        phrase="buildings",
        tile_index=1,
        tile_pixels=10_000,
    )
    separate_mask = np.zeros((20, 20), dtype=bool)
    separate_mask[2:10, 2:10] = True
    separate = crop_instance(
        separate_mask,
        x_offset=100,
        y_offset=100,
        score=0.75,
        phrase="building",
        tile_index=1,
        tile_pixels=10_000,
    )
    assert first is not None and shifted is not None and separate is not None

    accepted, rejected = deduplicate_instances([shifted, separate, first], iou_threshold=0.45)
    assert rejected == 1
    assert len(accepted) == 2
    assert accepted[0].score == pytest.approx(0.86)

    rendered = render_instance_mask(accepted, width=140, height=140)
    assert rendered.dtype == bool
    assert int(rendered.sum()) == 20 * 20 + 8 * 8


class _BoundaryDetector:
    """在 tile 0 看到完整目标，在 tile 1 看到同一目标被边界裁掉的一部分。"""

    def segment(
        self,
        rgb: np.ndarray,
        prompt: str,
        *,
        progress: object = None,
        **kwargs: object,
    ) -> SegmentationResult:
        start_x = int(rgb[0, 0, 0])
        height, width = rgb.shape[:2]
        if start_x == 0:
            mask = np.zeros((height, width), dtype=bool)
            mask[30:70, 40:100] = True
            score = 0.91
        elif start_x == 64:
            mask = np.zeros((height, width), dtype=bool)
            mask[30:70, 0:36] = True
            score = 0.84
        else:
            mask = np.zeros((height, width), dtype=bool)
            score = 0.0

        if not np.any(mask):
            return SegmentationResult(
                mask=mask,
                boxes=np.empty((0, 4), dtype=np.float32),
                scores=np.empty((0,), dtype=np.float32),
                phrases=(),
                device="cuda",
                used_fp16_autocast=True,
                candidates_before_limit=0,
            )
        instance = SegmentationInstance(
            mask=mask,
            box=np.array([40, 30, 100, 70], dtype=np.float32),
            score=score,
            phrase="building",
        )
        return SegmentationResult(
            mask=mask,
            boxes=instance.box[None, :],
            scores=np.array([score], dtype=np.float32),
            phrases=("building",),
            device="cuda",
            used_fp16_autocast=True,
            candidates_before_limit=1,
            instances=(instance,),
        )


def test_tiled_pipeline_stitches_global_coordinates_and_removes_boundary_duplicate() -> None:
    rgb = np.full((128, 256, 3), 100, dtype=np.uint8)
    # 每个瓦片左上角像素编码其横坐标，供测试替身区分三个窗口。
    rgb[0, 0, 0] = 0
    rgb[0, 64, 0] = 64
    rgb[0, 128, 0] = 128
    messages: list[str] = []
    result = extract_tiled(
        rgb,
        "building",
        _BoundaryDetector(),
        tile_size=128,
        overlap=64,
        max_object_area_ratio=0.25,
        progress=lambda message, fraction: messages.append(message),
    )

    assert result.tile_count == 3
    assert result.raw_instance_count == 2
    assert result.rejected_area_count == 0
    assert result.rejected_duplicate_count == 1
    assert result.target_count == 1
    assert result.mask.shape == (128, 256)
    assert int(result.mask.sum()) == 40 * 60
    assert result.mask[30:70, 40:100].all()
    assert any("跨块实例去重" in message for message in messages)
