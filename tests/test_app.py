"""不调用真实模型的界面事件集成测试。"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

import app as app_module
from core.preprocess import load_image
from core.segmenter import SegmentationResult


class _Progress:
    def __call__(self, *args: object, **kwargs: object) -> None:
        return None


class _FakeSegmenter:
    def segment(self, rgb: np.ndarray, *args: object, **kwargs: object) -> SegmentationResult:
        mask = np.zeros(rgb.shape[:2], dtype=bool)
        mask[8:24, 10:40] = True
        return SegmentationResult(
            mask=mask,
            boxes=np.array([[10, 8, 40, 24]], dtype=np.float32),
            scores=np.array([0.91], dtype=np.float32),
            phrases=("building",),
            device="cuda",
            used_fp16_autocast=True,
            candidates_before_limit=1,
        )


def test_successful_click_produces_downloadable_files(
    tmp_path: Path, monkeypatch: object
) -> None:
    source = tmp_path / "aerial.png"
    pixels = np.full((64, 96, 3), 90, dtype=np.uint8)
    Image.fromarray(pixels).save(source)
    loaded = load_image(source)

    # pytest 的 monkeypatch 是 fixture，动态类型检查器下用 Any 更直观。
    monkeypatch.setattr(app_module, "OUTPUT_ROOT", tmp_path / "outputs")  # type: ignore[attr-defined]
    monkeypatch.setattr(  # type: ignore[attr-defined]
        app_module, "load_image", lambda *args, **kwargs: loaded
    )
    monkeypatch.setattr(  # type: ignore[attr-defined]
        app_module, "get_segmenter", lambda: _FakeSegmenter()
    )

    status, preview, png_file, mask_file, geojson_file = app_module.run_extraction(
        str(source), "building", 0.3, 0.25, 1024, 256, 0.25, _Progress()
    )
    assert "提取完成" in status
    assert preview is not None and Path(preview).exists()
    assert png_file is not None and Path(png_file).suffix == ".png"
    assert mask_file is not None and Path(mask_file).exists()
    # 普通图片没有 CRS，不应伪造 GeoJSON。
    assert geojson_file is None


def test_missing_upload_returns_friendly_message() -> None:
    status, preview, png_file, mask_file, geojson_file = app_module.run_extraction(
        None, "building", 0.3, 0.25, 1024, 256, 0.25, _Progress()
    )
    assert "请先上传影像" in status
    assert preview is png_file is mask_file is geojson_file is None
