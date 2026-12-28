"""无需下载模型的核心功能回归测试。"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.crs import CRS
from rasterio.transform import from_origin

from core.preprocess import ImageLoadError, load_image, stretch_to_uint8
from core.segmenter import (
    SegmentationError,
    combine_instance_masks,
    normalize_caption,
)
from core.visualize import (
    analyze_mask,
    render_result_figure,
    save_geojson,
    save_mask_geotiff,
)


def _write_test_geotiff(path: Path, width: int = 100, height: int = 60) -> None:
    data = np.full((4, height, width), 1200, dtype=np.uint16)
    data[:3, 8:24, 15:55] = 50000  # 16×40=640 个目标像素。
    data[0, 0, 0] = 65535  # NoData 不应影响百分位拉伸。
    transform = from_origin(500_000.0, 4_000_000.0, 10.0, 10.0)
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=width,
        height=height,
        count=4,
        dtype="uint16",
        crs=CRS.from_epsg(32650),
        transform=transform,
        nodata=65535,
    ) as destination:
        destination.write(data)
        destination.colorinterp = [
            rasterio.enums.ColorInterp.red,
            rasterio.enums.ColorInterp.green,
            rasterio.enums.ColorInterp.blue,
            rasterio.enums.ColorInterp.alpha,
        ]


def test_stretch_ignores_nodata_and_constant_band() -> None:
    band = np.arange(100, dtype=np.uint16).reshape(10, 10).T
    valid = np.ones((10, 10), dtype=bool)
    band[0, 0] = 65535
    valid[0, 0] = False
    result = stretch_to_uint8(band, valid)
    assert result.dtype == np.uint8
    assert result[0, 0] == 0
    assert result.max() == 255

    constant = np.full((8, 8), 42, dtype=np.uint16)
    assert np.all(stretch_to_uint8(constant) == 128)


def test_geotiff_loading_statistics_and_exports(tmp_path: Path) -> None:
    source = tmp_path / "scene.tif"
    _write_test_geotiff(source)
    loaded = load_image(source, max_side=1536)

    assert loaded.profile.is_georeferenced
    assert loaded.profile.selected_bands == (1, 2, 3)
    assert loaded.profile.source_band_count == 4
    assert loaded.rgb.shape == (60, 100, 3)
    assert loaded.rgb.dtype == np.uint8
    assert loaded.profile.width == 100

    mask = np.zeros((60, 100), dtype=bool)
    mask[8:24, 15:55] = True
    metrics = analyze_mask(mask, loaded.profile)
    assert metrics.target_count == 1
    assert metrics.target_pixels == 640
    assert metrics.coverage_percent == pytest.approx(640 / 6000 * 100)
    assert metrics.area_m2 is not None
    assert metrics.area_m2 == pytest.approx(64_000, rel=0.01)

    mask_path = save_mask_geotiff(mask, loaded.profile, tmp_path / "mask.tif")
    with rasterio.open(mask_path) as exported:
        assert exported.crs == CRS.from_epsg(32650)
        assert exported.width == 100 and exported.height == 60
        assert exported.transform.a == pytest.approx(10.0)
        assert exported.read(1).max() == 255
        assert int((exported.read(1) == 255).sum()) == 640

    geojson_path = save_geojson(mask, loaded.profile, tmp_path / "result.geojson", "building")
    assert geojson_path is not None
    collection = json.loads(geojson_path.read_text(encoding="utf-8"))
    assert collection["type"] == "FeatureCollection"
    assert len(collection["features"]) == 1
    assert collection["features"][0]["properties"]["label"] == "building"
    first_coordinate = collection["features"][0]["geometry"]["coordinates"][0][0]
    assert 116.0 < first_coordinate[0] < 118.0
    assert 35.0 < first_coordinate[1] < 37.0


def test_geotiff_is_downsampled_at_read_time(tmp_path: Path) -> None:
    source = tmp_path / "large.tif"
    _write_test_geotiff(source)
    loaded = load_image(source, max_side=50)
    assert (loaded.profile.width, loaded.profile.height) == (50, 30)
    assert loaded.profile.was_downsampled
    assert loaded.profile.working_transform().a == pytest.approx(20.0)
    assert loaded.profile.working_transform().e == pytest.approx(-20.0)
    assert loaded.rgb.shape == (30, 50, 3)


def test_plain_png_has_no_fabricated_georeference(tmp_path: Path) -> None:
    source = tmp_path / "aerial.png"
    pixels = np.zeros((80, 120, 3), dtype=np.uint8)
    pixels[..., 1] = 180
    Image.fromarray(pixels).save(source)
    loaded = load_image(source, max_side=60)
    assert loaded.rgb.shape == (40, 60, 3)
    assert not loaded.profile.is_georeferenced
    mask = np.zeros((40, 60), dtype=bool)
    mask[10:20, 5:15] = True
    metrics = analyze_mask(mask, loaded.profile)
    assert metrics.target_count == 1
    assert metrics.area_m2 is None
    assert save_geojson(mask, loaded.profile, tmp_path / "none.geojson", "car") is None
    with pytest.raises(ImageLoadError):
        load_image(tmp_path / "not-found.png")


def test_no_detection_figure_still_renders(tmp_path: Path) -> None:
    source = tmp_path / "scene.jpg"
    Image.fromarray(np.full((64, 96, 3), 110, dtype=np.uint8)).save(source)
    loaded = load_image(source)
    mask = np.zeros((64, 96), dtype=bool)
    metrics = analyze_mask(mask, loaded.profile)
    output = render_result_figure(
        loaded.rgb,
        mask,
        metrics,
        "water",
        loaded.profile,
        tmp_path / "empty.png",
        box_threshold=0.3,
        text_threshold=0.25,
    )
    assert output.exists()
    assert output.stat().st_size > 10_000
    with Image.open(output) as rendered:
        assert rendered.format == "PNG"
        assert rendered.width > rendered.height


def test_prompt_normalization_and_mask_combination() -> None:
    assert normalize_caption("Building, car") == "building . car ."
    assert normalize_caption("solar panel") == "solar panel ."
    with pytest.raises(SegmentationError):
        normalize_caption("建筑物")
    with pytest.raises(SegmentationError):
        normalize_caption("  ")

    first = np.array([[1, 0], [0, 0]], dtype=bool)
    second = np.array([[0, 0], [0, 1]], dtype=bool)
    combined = combine_instance_masks(np.stack([first, second]))
    assert combined.dtype == bool
    assert combined.tolist() == [[True, False], [False, True]]
