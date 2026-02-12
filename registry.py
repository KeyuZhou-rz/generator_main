"""注意力处理器注册表。

通过装饰器注册不同的注意力处理策略（SPG、StyleID 等），
pipeline 可以通过配置字符串动态选择注意力方法。

Usage:
    from fashionforge.models.attention.registry import build_attn_processors
    processors = build_attn_processors(unet, method="spg", injection_layers=6)
    unet.set_attn_processor(processors)
"""

from __future__ import annotations

from typing import Any, Type

from diffusers.models.attention_processor import AttnProcessor2_0

from fashionforge.utils.logging import get_logger

logger = get_logger(__name__)

_REGISTRY: dict[str, Type] = {}


def register(name: str):
    """注册注意力处理器类。

    Usage:
        @register("spg")
        class SPGAttnProcessor:
            ...
    """

    def decorator(cls):
        if name in _REGISTRY:
            logger.warning(f"Overwriting registered attention processor: {name}")
        _REGISTRY[name] = cls
        return cls

    return decorator


def available_methods() -> list[str]:
    """返回所有已注册的注意力处理方法名。"""
    return list(_REGISTRY.keys())


def _resolve_attn_block(unet, name: str):
    """从注意力处理器名称解析到对应的 attention block。"""
    parts = name.split(".")
    module = unet
    # 遍历直到 attn1 或 attn2
    for part in parts:
        if part.isdigit():
            module = module[int(part)]
        elif hasattr(module, part):
            module = getattr(module, part)
        else:
            return None
    return module


def build_attn_processors(
    unet,
    method: str,
    injection_layers: int = 6,
    target_blocks: str = "up_blocks",
    target_attn: str = "attn1",
    **kwargs: Any,
) -> dict[str, Any]:
    """根据方法名构建完整的注意力处理器字典。

    Args:
        unet: UNet2DConditionModel 实例
        method: 注册的方法名 ("spg", "styleid", ...)
        injection_layers: 在 decoder 最后 N 层注入
        target_blocks: 目标 block 名称 ("up_blocks")
        target_attn: 目标注意力类型 ("attn1" 自注意力, "attn2" 互注意力)
        **kwargs: 传递给处理器构造函数的额外参数

    Returns:
        {layer_name: processor_instance} 字典，可直接传给 unet.set_attn_processor()
    """
    if method == "default":
        return {name: AttnProcessor2_0() for name in unet.attn_processors}

    processor_cls = _REGISTRY.get(method)
    if processor_cls is None:
        raise ValueError(
            f"Unknown attention method: '{method}'. Available: {available_methods()}"
        )

    # 筛选目标层
    target_names = sorted([
        name
        for name in unet.attn_processors
        if target_blocks in name and target_attn in name
    ])
    injection_target_names = set(target_names[-injection_layers:]) if target_names else set()

    logger.info(
        f"Building '{method}' processors: {len(injection_target_names)}/{len(target_names)} "
        f"{target_attn} layers in {target_blocks}"
    )

    processors = {}
    custom_processors = {}

    for name in unet.attn_processors:
        if name in injection_target_names:
            attn_block = _resolve_attn_block(unet, name)
            hidden_size = attn_block.to_q.in_features if attn_block else 640
            proc = processor_cls(hidden_size=hidden_size, **kwargs)
            processors[name] = proc
            custom_processors[name] = proc
        else:
            processors[name] = AttnProcessor2_0()

    return processors, custom_processors
