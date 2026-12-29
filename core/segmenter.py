"""LangSAM 文字提示分割服务。

模型采用进程内单例：第一次推理时下载并加载一次，后续请求复用同一份权重。
本模块把重量级导入（torch、segment_geospatial）放在方法内部，方便在无 CUDA
的机器上执行纯数据处理测试，也让网页可以先启动、在第一次推理时再加载模型。
"""

from __future__ import annotations

import contextlib
import gc
import os
import threading
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

DEFAULT_SAM_MODEL = "vit_b"
DEFAULT_MAX_DETECTIONS = 48


class SegmentationError(RuntimeError):
    """模型加载或推理失败时向界面返回的可读错误。"""


@dataclass
class SegmentationInstance:
    """单块影像中的一个检测实例，用于跨块去重。"""

    mask: np.ndarray
    box: np.ndarray
    score: float
    phrase: str


@dataclass
class SegmentationResult:
    """一次文字提示推理的精简结果。

    ``mask`` 是所有实例的并集，便于旧调用方使用；``instances`` 保留各个目标的
    紧凑掩膜、得分与短语，供分块流程做面积过滤和跨块去重。
    """

    mask: np.ndarray
    boxes: np.ndarray
    scores: np.ndarray
    phrases: tuple[str, ...]
    device: str
    used_fp16_autocast: bool
    candidates_before_limit: int
    instances: tuple[SegmentationInstance, ...] = ()


def normalize_caption(prompt: str) -> str:
    """把逗号分隔的英文短词转换为 GroundingDINO 的点号分隔 caption。

    SAMGeo 会把 prompt 原样交给 GroundingDINO。GroundingDINO 的训练格式以
    ``" . "`` 分隔短语，所以 ``building, car`` 会被规范为
    ``"building . car ."``，提高多类别提示的稳定性。
    """

    if not isinstance(prompt, str):
        raise SegmentationError("提示词必须是英文字符串。")
    cleaned = prompt.strip().lower()
    if not cleaned:
        raise SegmentationError("请输入英文地物提示词，例如 building 或 car。")
    if len(cleaned) > 160:
        raise SegmentationError("提示词过长，请控制在 160 个字符以内。")

    normalized_separators = cleaned.replace("，", ",").replace("。", ".")
    phrases = [
        " ".join(part.strip().split())
        for part in normalized_separators.replace(",", ".").split(".")
    ]
    phrases = [phrase for phrase in phrases if phrase]
    if not phrases:
        raise SegmentationError("提示词中没有有效的地物名称。")
    if len(phrases) > 12:
        raise SegmentationError("一次最多输入 12 个由逗号或句点分隔的地物短语。")

    for phrase in phrases:
        if any(not (character.isascii() and (character.isalnum() or character in " -'")) for character in phrase):
            raise SegmentationError(
                "当前 GroundingDINO 权重使用英文提示，请只输入英文字母、数字、空格、连字符或撇号。"
            )
    return " . ".join(phrases) + " ."


def instance_masks_from_output(masks: Any) -> list[np.ndarray]:
    """把不同版本的 LangSAM/SAM 输出规范成逐实例 H×W 布尔数组。"""

    if hasattr(masks, "detach"):
        array = masks.detach().cpu().numpy()
    else:
        array = np.asarray(masks)
    array = np.asarray(array)

    if array.size == 0:
        return []
    if array.ndim == 2:
        array = array[None, ...]
    if array.ndim == 4 and array.shape[1] == 1:
        array = array[:, 0, ...]
    if array.ndim != 3:
        raise SegmentationError(f"无法识别模型返回的掩膜维度：{array.shape}。")

    return [np.asarray(instance) > 0 for instance in array]


def combine_instance_masks(masks: Any) -> np.ndarray:
    """把不同版本的 LangSAM/SAM 掩膜输出统一合并为 H×W 布尔数组。"""

    instances = instance_masks_from_output(masks)
    if not instances:
        raw = np.asarray(masks)
        if raw.ndim >= 2:
            return np.zeros(raw.shape[-2:], dtype=bool)
        raise SegmentationError("模型返回了空掩膜且缺少图像尺寸。")

    # 逐张 OR，避免建立 (N, H, W) 的额外副本。SAM 返回的布尔掩膜中 True 表示目标。
    merged = np.zeros(instances[0].shape, dtype=bool)
    for instance in instances:
        merged |= instance
    return merged


class LangSAMService:
    """线程安全的进程级 LangSAM 单例。"""

    _instance: "LangSAMService | None" = None
    _instance_lock = threading.Lock()

    def __new__(cls) -> "LangSAMService":
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    instance = super().__new__(cls)
                    instance._initialize()
                    cls._instance = instance
        return cls._instance

    def _initialize(self) -> None:
        self._model_lock = threading.Lock()
        self._model: Any = None
        self._device: str = "uninitialized"
        self._model_type = os.environ.get("SAM_MODEL_TYPE", DEFAULT_SAM_MODEL).strip()
        try:
            self._max_detections = int(
                os.environ.get("MAX_DETECTIONS", str(DEFAULT_MAX_DETECTIONS))
            )
        except ValueError:
            self._max_detections = DEFAULT_MAX_DETECTIONS
        self._max_detections = max(1, min(self._max_detections, 128))

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def runtime_info(self) -> dict[str, Any]:
        """返回供界面显示的运行环境，不触发模型下载。"""

        info: dict[str, Any] = {
            "torch_installed": False,
            "cuda_available": False,
            "device": "未加载",
            "gpu_name": None,
            "torch_version": None,
            "cuda_version": None,
            "model_loaded": self.is_loaded,
            "model_type": self._model_type,
        }
        try:
            import torch
        except ImportError:
            return info

        info["torch_installed"] = True
        info["torch_version"] = torch.__version__
        info["cuda_version"] = torch.version.cuda
        available = bool(torch.cuda.is_available())
        info["cuda_available"] = available
        info["device"] = "CUDA" if available else "CPU（回退模式，速度较慢）"
        if available:
            info["gpu_name"] = torch.cuda.get_device_name(0)
        elif self._device != "uninitialized":
            info["device"] = self._device
        return info

    def _ensure_model(self) -> Any:
        """惰性加载且只加载一次；调用方必须已持有 ``_model_lock``。"""

        if self._model is not None:
            return self._model
        if self._model_type != "vit_b":
            raise SegmentationError(
                "为适配 8 GB 显存，本项目仅允许 SAM_MODEL_TYPE=vit_b；"
                "vit_l/vit_h 会明显增加显存占用。"
            )

        try:
            import torch
        except ImportError as exc:
            raise SegmentationError(
                "未安装 PyTorch。请按 README 先安装 cu128 版本的 torch 与 torchvision。"
            ) from exc

        try:
            from samgeo.text_sam import LangSAM

            # vit_b 的 SAM 权重约 375 MB，GroundingDINO 使用项目依赖自带的权重。
            # 默认 LangSAM 的 vit_h 对 8 GB 显存过重，因此显式改为 vit_b。
            model = LangSAM(model_type=self._model_type)
            if hasattr(model, "groundingdino"):
                model.groundingdino.eval()
            if hasattr(model, "sam") and hasattr(model.sam, "model"):
                model.sam.model.eval()
            self._model = model
            self._device = str(getattr(model.device, "type", model.device))
            return model
        except Exception as exc:
            raise SegmentationError(
                "LangSAM 模型加载失败。首次运行需要联网下载权重到 data/model_cache；"
                "请检查网络/磁盘，并确认已安装 segment-geospatial[text] 和 "
                "groundingdino-py。详细原因已输出到启动终端。"
            ) from exc

    def segment(
        self,
        rgb: np.ndarray,
        prompt: str,
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        use_fp16: bool = True,
        progress: Callable[[str], None] | None = None,
    ) -> SegmentationResult:
        """执行一次文字提示检测与实例分割。

        显式分两步调用 LangSAM 的 GroundingDINO 与 SAM predictor，是为了在送入
        SAM 前按 GroundingDINO 分数截取前 N 个框。LangSAM 顶层 ``predict`` 会把
        所有框一次送入 SAM；空旷场景中检测框较多时，其掩膜张量可能瞬间吃满显存。
        """

        image = np.asarray(rgb)
        if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
            raise SegmentationError("分割器需要 H×W×3 的 uint8 RGB 图像。")
        if not 0.0 <= float(box_threshold) <= 1.0 or not 0.0 <= float(text_threshold) <= 1.0:
            raise SegmentationError("检测阈值必须在 0 到 1 之间。")
        caption = normalize_caption(prompt)

        try:
            import torch
        except ImportError as exc:
            raise SegmentationError("未安装 PyTorch。") from exc

        with self._model_lock:
            model = self._ensure_model()
            device = torch.device(self._device)
            cuda_enabled = device.type == "cuda"
            amp_enabled = bool(cuda_enabled and use_fp16)
            if progress is not None:
                progress("正在运行 GroundingDINO 文本检测…")

            try:
                # 使用 inference_mode 禁掉梯度；FP16 仅用于 CUDA 激活值自动转换，
                # 权重仍为 FP32，避免部分自定义检测算子在半精度权重下数值溢出。
                from PIL import Image

                pil_image = Image.fromarray(image)
                detection_context = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if amp_enabled
                    else contextlib.nullcontext()
                )
                with torch.inference_mode(), detection_context:
                    boxes, logits, phrases = model.predict_dino(
                        pil_image,
                        caption,
                        box_threshold=float(box_threshold),
                        text_threshold=float(text_threshold),
                    )

                boxes_cpu = boxes.detach().cpu().float()
                scores_cpu = logits.detach().cpu().float().reshape(-1)
                candidate_count = int(scores_cpu.shape[0])
                if candidate_count == 0 or boxes_cpu.numel() == 0:
                    return SegmentationResult(
                        mask=np.zeros(image.shape[:2], dtype=bool),
                        boxes=np.empty((0, 4), dtype=np.float32),
                        scores=np.empty((0,), dtype=np.float32),
                        phrases=(),
                        device=device.type,
                        used_fp16_autocast=amp_enabled,
                        candidates_before_limit=0,
                        instances=(),
                    )

                if boxes_cpu.ndim != 2 or boxes_cpu.shape[1] != 4:
                    raise SegmentationError("GroundingDINO 返回了无法识别的检测框格式。")
                keep = int(min(candidate_count, self._max_detections, boxes_cpu.shape[0]))
                if keep < candidate_count:
                    top_indices = torch.argsort(scores_cpu, descending=True)[:keep]
                    boxes_cpu = boxes_cpu[top_indices]
                    scores_cpu = scores_cpu[top_indices]
                    selected_phrases = tuple(
                        str(phrases[int(index)]) for index in top_indices.tolist()
                    )
                else:
                    boxes_cpu = boxes_cpu[:keep]
                    scores_cpu = scores_cpu[:keep]
                    selected_phrases = tuple(str(item) for item in phrases[:keep])

                if progress is not None:
                    progress(
                        f"检测到 {candidate_count} 个候选框，正在为前 {keep} 个生成 SAM 掩膜…"
                    )
                segmentation_context = (
                    torch.autocast(device_type="cuda", dtype=torch.float16)
                    if amp_enabled
                    else contextlib.nullcontext()
                )
                with torch.inference_mode(), segmentation_context:
                    masks = model.predict_sam(pil_image, boxes_cpu)
                mask_arrays = instance_masks_from_output(masks)
                instance_count = min(len(mask_arrays), boxes_cpu.shape[0])
                mask_arrays = mask_arrays[:instance_count]
                binary_mask = np.zeros(image.shape[:2], dtype=bool)
                for instance_mask in mask_arrays:
                    if instance_mask.shape != binary_mask.shape:
                        raise SegmentationError(
                            f"掩膜尺寸 {instance_mask.shape} 与输入尺寸 {image.shape[:2]} 不一致。"
                        )
                    binary_mask |= instance_mask
                if binary_mask.shape != image.shape[:2]:
                    raise SegmentationError(
                        f"掩膜尺寸 {binary_mask.shape} 与输入尺寸 {image.shape[:2]} 不一致。"
                    )
                boxes_numpy = boxes_cpu.numpy().astype(np.float32, copy=False)
                scores_numpy = scores_cpu.numpy().astype(np.float32, copy=False)
                instances = tuple(
                    SegmentationInstance(
                        mask=mask_arrays[index],
                        box=boxes_numpy[index].copy(),
                        score=float(scores_numpy[index]),
                        phrase=selected_phrases[index] if index < len(selected_phrases) else "",
                    )
                    for index in range(instance_count)
                )
                return SegmentationResult(
                    mask=binary_mask,
                    boxes=boxes_numpy[:instance_count],
                    scores=scores_numpy[:instance_count],
                    phrases=selected_phrases[:instance_count],
                    device=device.type,
                    used_fp16_autocast=amp_enabled,
                    candidates_before_limit=candidate_count,
                    instances=instances,
                )
            except SegmentationError:
                raise
            except Exception as exc:
                message = str(exc).lower()
                if "out of memory" in message or (
                    hasattr(torch, "cuda")
                    and isinstance(exc, getattr(torch.cuda, "OutOfMemoryError", ()))
                ):
                    raise SegmentationError(
                        "CUDA 显存不足。请把 MAX_IMAGE_SIDE 降到 1024–2048，并把界面分块降到 768 px 后重启，"
                        "或关闭其他占用显存的程序；项目已使用 vit_b、FP16 autocast、"
                        "单任务串行和前 48 个候选框限制。"
                    ) from exc
                raise SegmentationError(
                    "文字提示分割失败。可在终端查看完整异常；常见原因是模型权重尚未下载完整，"
                    "或符号链接权限不足导致 Hugging Face 缓存读取失败。"
                ) from exc
            finally:
                # 及时释放 Python 对象和 CUDA 缓存块；模型权重本身仍由单例持有。
                gc.collect()
                if hasattr(torch, "cuda") and torch.cuda.is_available():
                    torch.cuda.empty_cache()


def get_segmenter() -> LangSAMService:
    """返回整个进程共享的模型服务。"""

    return LangSAMService()
