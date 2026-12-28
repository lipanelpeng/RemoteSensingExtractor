"""Gradio 主入口：上传影像，输入英文提示，一键提取并导出结果。

运行前先配置环境变量，再导入 Matplotlib、Gradio 等库，使模型缓存、临时文件和
Matplotlib 配置都固定落在项目所在的 D 盘目录。
"""

from __future__ import annotations

import os
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = PROJECT_ROOT / "outputs"
MODEL_CACHE = PROJECT_ROOT / "data" / "model_cache"

# 这些 setdefault 不会覆盖用户已经自定义的路径。首次运行下载的权重仍会保存在
# data/model_cache，而不会悄悄堆到 C 盘用户目录。
os.environ.setdefault("HF_HOME", str(MODEL_CACHE / "huggingface"))
os.environ.setdefault("TORCH_HOME", str(MODEL_CACHE / "torch"))
os.environ.setdefault("GRADIO_TEMP_DIR", str(OUTPUT_ROOT / ".gradio_temp"))
os.environ.setdefault("MPLCONFIGDIR", str(PROJECT_ROOT / "data" / "matplotlib"))
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:128,garbage_collection_threshold:0.8"
)

for _directory in (
    OUTPUT_ROOT,
    MODEL_CACHE,
    Path(os.environ["GRADIO_TEMP_DIR"]),
    Path(os.environ["MPLCONFIGDIR"]),
):
    _directory.mkdir(parents=True, exist_ok=True)

import gradio as gr

from core.preprocess import (
    DEFAULT_MAX_SIDE,
    ImageLoadError,
    RasterProfile,
    load_image,
)
from core.segmenter import SegmentationError, SegmentationResult, get_segmenter
from core.visualize import (
    AnalysisMetrics,
    analyze_mask,
    render_result_figure,
    save_geojson,
    save_mask_geotiff,
)

try:
    MAX_IMAGE_SIDE = int(os.environ.get("MAX_IMAGE_SIDE", str(DEFAULT_MAX_SIDE)))
except ValueError:
    MAX_IMAGE_SIDE = DEFAULT_MAX_SIDE


CSS = """
.gradio-container {max-width: 1440px !important; margin: 0 auto !important;}
#hero {background: linear-gradient(120deg, #17372f 0%, #1e5a4b 65%, #2a7864 100%);
       color: white; border-radius: 18px; padding: 25px 30px 20px; margin-bottom: 14px;
       box-shadow: 0 7px 24px rgba(23,55,47,.16);}
#hero h1 {margin: 0 0 7px; font-size: 29px; letter-spacing: -.4px;}
#hero p {margin: 0; color: #d9f1e9; font-size: 15px;}
#run-button {font-weight: 700; min-height: 48px; background: #1f6b59; color: white;}
#status-box {min-height: 118px;}
.small-note {color: #60736d; font-size: 12px;}
footer {display: none !important;}
"""


def _runtime_banner() -> str:
    info = get_segmenter().runtime_info()
    if not info["torch_installed"]:
        gpu_line = "PyTorch 尚未安装"
    elif info["cuda_available"]:
        gpu_line = f'{info["gpu_name"]} · CUDA {info["cuda_version"]} · RTX 50 系列使用 cu128 构建'
    else:
        gpu_line = "未检测到可用 CUDA，将在 CPU 上运行（首次推理会很慢）"
    loaded = "已驻留显存" if info["model_loaded"] else "首次推理时加载并缓存"
    return (
        f"**运行环境：** {gpu_line}  \n"
        f"**模型：** LangSAM / GroundingDINO + SAM `{info['model_type']}` · {loaded}  \n"
        f"**尺寸保护：** 最长边 {MAX_IMAGE_SIDE} px；GeoTIFF 在读取阶段自动降采样"
    )


def _format_success(
    metrics: AnalysisMetrics,
    profile: RasterProfile,
    result: SegmentationResult,
    prompt: str,
    box_threshold: float,
    text_threshold: float,
) -> str:
    device_note = "CUDA · FP16 autocast" if result.used_fp16_autocast else (
        "CUDA · FP32" if result.device == "cuda" else "CPU"
    )
    area_line = (
        f"{metrics.area_m2:,.1f} m²（等积投影计算）"
        if metrics.area_m2 is not None
        else "不可用（普通图片或 GeoTIFF 缺少有效 CRS/仿射变换）"
    )
    downsampled = (
        f"已从 {profile.original_width}×{profile.original_height} 自动降采样"
        if profile.was_downsampled
        else "未降采样"
    )
    if metrics.target_count == 0:
        heading = "## 未检测到目标"
        hint = (
            "可以适当降低 `box_threshold` 或 `text_threshold`，换用更具体的英文词"
            "（例如 `solar panel`），或确认目标在影像中足够清晰。"
        )
    else:
        heading = "## 提取完成"
        hint = (
            f"模型保留 {len(result.boxes)} 个候选检测框（原始 {result.candidates_before_limit} 个）；"
            "统计数量为合并掩膜后的 4 连通目标数。"
        )

    return f"""{heading}

- **提示词：** `{prompt}` · `box_threshold={box_threshold:.2f}` · `text_threshold={text_threshold:.2f}`
- **检测到的目标数量：** {metrics.target_count}
- **目标像素面积占比：** {metrics.coverage_percent:.3f}%（{metrics.target_pixels:,} / {metrics.image_pixels:,} px）
- **实际物理面积：** {area_line}
- **推理信息：** {device_note} · 工作网格 {profile.width}×{profile.height} · {downsampled}

{hint}
"""


def run_extraction(
    uploaded_file: str | None,
    prompt: str,
    box_threshold: float,
    text_threshold: float,
    progress: gr.Progress = gr.Progress(),
) -> tuple[str, str | None, str | None, str | None, str | None]:
    """Gradio 点击事件：任何可预期错误都转为界面提示，不让网页崩溃。"""

    if not uploaded_file:
        return "## 请先上传影像\n支持 `.tif/.tiff/.jpg/.jpeg/.png`。", None, None, None, None

    try:
        progress(0.04, desc="读取影像并解析地理信息")
        loaded = load_image(uploaded_file, max_side=MAX_IMAGE_SIDE)
        progress(0.18, desc="影像预处理完成，准备 LangSAM")
        result = get_segmenter().segment(
            loaded.rgb,
            prompt,
            box_threshold=float(box_threshold),
            text_threshold=float(text_threshold),
            use_fp16=True,
            progress=lambda message: progress(0.48, desc=message),
        )
        progress(0.84, desc="统计面积并绘制专题图")
        metrics = analyze_mask(result.mask, loaded.profile)

        run_name = (
            f"{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:8]}"
        )
        run_directory = OUTPUT_ROOT / run_name
        run_directory.mkdir(parents=True, exist_ok=False)

        figure_path = render_result_figure(
            loaded.rgb,
            result.mask,
            metrics,
            prompt.strip(),
            loaded.profile,
            run_directory / "result.png",
            box_threshold=float(box_threshold),
            text_threshold=float(text_threshold),
        )
        mask_path = save_mask_geotiff(
            result.mask, loaded.profile, run_directory / "mask.tif"
        )
        geojson_path = save_geojson(
            result.mask,
            loaded.profile,
            run_directory / "result.geojson",
            label=prompt.strip().lower().replace(",", "_").replace(" ", "_")[:40],
        )
        status = _format_success(
            metrics,
            loaded.profile,
            result,
            prompt.strip(),
            float(box_threshold),
            float(text_threshold),
        )
        progress(1.0, desc="完成")
        return (
            status,
            str(figure_path),
            str(figure_path),
            str(mask_path),
            str(geojson_path) if geojson_path is not None else None,
        )
    except (ImageLoadError, SegmentationError, ValueError) as exc:
        traceback.print_exc()
        return f"## 未能完成\n\n**原因：** {exc}", None, None, None, None
    except Exception as exc:  # 最后一道界面保护，详细堆栈只写到终端
        traceback.print_exc()
        return (
            "## 未能完成\n\n发生了未预期错误，请把启动终端中的异常信息用于排查。",
            None,
            None,
            None,
            None,
        )


def build_demo() -> gr.Blocks:
    with gr.Blocks(
        title="文字提示遥感影像地物提取",
    ) as demo:
        gr.HTML(
            """
            <section id="hero">
              <h1>文字提示 · 遥感影像地物自动提取</h1>
              <p>GroundingDINO 负责“看图找目标”，SAM 负责“精细描边”，自动统计并生成可直接下载的专题成果。</p>
            </section>
            """
        )

        with gr.Row(equal_height=False):
            with gr.Column(scale=4):
                upload = gr.File(
                    label="上传遥感影像（GeoTIFF / JPG / PNG）",
                    file_types=[".tif", ".tiff", ".jpg", ".jpeg", ".png"],
                    type="filepath",
                )
                prompt = gr.Textbox(
                    label="英文地物提示词",
                    value="building",
                    placeholder="例如 building, tree, car, water, road",
                    info="可用逗号输入多个词；当前权重面向英文，不支持中文提示。",
                    lines=2,
                    max_lines=4,
                )
                with gr.Accordion("现场演示：调节检测阈值", open=True):
                    box_threshold = gr.Slider(
                        minimum=0.05,
                        maximum=0.90,
                        value=0.30,
                        step=0.01,
                        label="box_threshold（检测框置信度）",
                        info="调低通常能检出更多目标，也更容易误检。",
                    )
                    text_threshold = gr.Slider(
                        minimum=0.05,
                        maximum=0.90,
                        value=0.25,
                        step=0.01,
                        label="text_threshold（文字匹配置信度）",
                        info="提示词与图像区域匹配的筛选门槛。",
                    )
                run_button = gr.Button("一键提取并出图", variant="primary", elem_id="run-button")
                runtime_note = gr.Markdown(_runtime_banner())
                gr.Markdown(
                    "首次点击会下载模型权重到 `D:\\RemoteSensingExtractor\\data\\model_cache`，"
                    "耗时取决于网络；之后模型驻留显存，不会重复加载。",
                    elem_classes=["small-note"],
                )

            with gr.Column(scale=7):
                status = gr.Markdown(
                    "## 等待上传影像\n上传后输入英文地物名称，再点击“一键提取并出图”。",
                    elem_id="status-box",
                )
                figure_preview = gr.Image(
                    label="成品图预览（原图 / 高亮分割对比）",
                    type="filepath",
                    interactive=False,
                )
                with gr.Row():
                    png_download = gr.File(label="下载成品图 PNG", interactive=False)
                    mask_download = gr.File(label="下载分割掩膜 GeoTIFF", interactive=False)
                    geojson_download = gr.File(
                        label="下载矢量边界 GeoJSON（仅带地理参考的 GeoTIFF）",
                        interactive=False,
                    )

        gr.Examples(
            examples=["building", "tree", "car", "water", "road"],
            inputs=[prompt],
            label="英文提示示例（点击填入）",
        )
        outputs = [status, figure_preview, png_download, mask_download, geojson_download]
        run_button.click(
            fn=run_extraction,
            inputs=[upload, prompt, box_threshold, text_threshold],
            outputs=outputs,
            show_progress="minimal",
        )
        upload.change(
            fn=lambda filename: (
                f"## 已选择 `{Path(filename).name}`\n填写英文提示词后点击“一键提取并出图”。"
                if filename
                else "## 等待上传影像"
            ),
            inputs=[upload],
            outputs=[status],
        )
    return demo


demo = build_demo()


if __name__ == "__main__":
    host = os.environ.get("APP_HOST", "127.0.0.1")
    try:
        port = int(os.environ.get("APP_PORT", "7860"))
    except ValueError:
        port = 7860
    open_browser = os.environ.get("APP_INBROWSER", "1").strip().lower() not in {
        "0",
        "false",
        "no",
    }
    demo.queue(default_concurrency_limit=1).launch(
        server_name=host,
        server_port=port,
        inbrowser=open_browser,
        allowed_paths=[str(OUTPUT_ROOT)],
        show_error=False,
        theme=gr.themes.Soft(
            primary_hue=gr.themes.colors.emerald,
            secondary_hue=gr.themes.colors.teal,
            neutral_hue=gr.themes.colors.slate,
        ),
        css=CSS,
    )
