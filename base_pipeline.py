"""FashionForge - 所有生成 Pipeline 的抽象基类。"""

from __future__ import annotations

import gc
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field

import torch
from omegaconf import DictConfig, OmegaConf
from PIL import Image

from fashionforge.utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class GenerationResult:
    """统一的生成结果容器。

    Attributes:
        image: 最终生成图像
        intermediates: 中间产物（canny, mask, attention_map 等）
        metadata: 完整的生成参数快照（可序列化为 JSON/YAML）
        elapsed_seconds: 生成耗时
    """

    image: Image.Image
    intermediates: dict[str, Image.Image | torch.Tensor] = field(default_factory=dict)
    metadata: dict = field(default_factory=dict)
    elapsed_seconds: float = 0.0

    def save(self, output_dir: str, prefix: str = "result") -> dict[str, str]:
        """保存结果到目录，返回文件路径映射。"""
        import json
        from pathlib import Path

        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {}

        # 主图
        img_path = out / f"{prefix}.png"
        self.image.save(img_path)
        paths["image"] = str(img_path)

        # 中间产物
        for name, obj in self.intermediates.items():
            if isinstance(obj, Image.Image):
                p = out / f"{prefix}_{name}.png"
                obj.save(p)
                paths[name] = str(p)

        # 元数据
        meta_path = out / f"{prefix}_metadata.json"
        with open(meta_path, "w") as f:
            json.dump(self.metadata, f, indent=2, default=str)
        paths["metadata"] = str(meta_path)

        return paths


class BaseFashionPipeline(ABC):
    """所有 Fashion Pipeline 的抽象基类。

    子类必须实现 load_models() 和 generate()。
    """

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self._loaded = False

    @abstractmethod
    def load_models(self) -> None:
        """加载所有模型组件到指定设备。"""
        ...

    @abstractmethod
    def generate(
        self,
        model_image: Image.Image,
        fabric_image: Image.Image,
        prompt: str | None = None,
        **kwargs,
    ) -> GenerationResult:
        """核心生成接口。

        Args:
            model_image: 模特/结构参考图
            fabric_image: 面料/风格参考图
            prompt: 文本提示词（None 时使用配置默认值）
            **kwargs: 覆盖配置参数

        Returns:
            GenerationResult 包含生成图像和所有中间产物
        """
        ...

    def __call__(self, *args, **kwargs) -> GenerationResult:
        if not self._loaded:
            logger.info("Models not loaded, loading now...")
            self.load_models()
        return self.generate(*args, **kwargs)

    def unload_models(self) -> None:
        """释放 GPU 显存。"""
        for attr_name in list(vars(self)):
            obj = getattr(self, attr_name, None)
            if isinstance(obj, torch.nn.Module):
                obj.cpu()
                delattr(self, attr_name)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        self._loaded = False
        logger.info("Models unloaded, GPU memory freed.")

    def _merge_cfg(self, **kwargs) -> DictConfig:
        """合并运行时参数覆盖到配置中。"""
        if kwargs:
            overrides = OmegaConf.create(kwargs)
            return OmegaConf.merge(self.cfg, overrides)
        return self.cfg
