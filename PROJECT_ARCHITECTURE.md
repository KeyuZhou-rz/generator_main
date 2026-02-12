# FashionForge：SPG 时尚风格迁移研究项目架构设计

> **适用环境**：清华大学 THU-Server（Linux, SLURM/PBS, 多 GPU 共享集群）
> **研究方向**：基于 SDXL 的 SPG 服装风格迁移（Professor Gene Wen 课题组）
> **维护者**：Rogers

---

## 1. 项目目录结构

```
fashionforge/
├── README.md                          # 项目概览、快速开始
├── pyproject.toml                     # 项目元数据 + 依赖管理（PEP 621）
├── setup.cfg                          # 兼容性配置
├── Makefile                           # 常用命令快捷入口
├── .gitignore
├── .env.example                       # 环境变量模板
│
├── configs/                           # ===== 所有实验配置（YAML） =====
│   ├── base.yaml                      # 全局默认参数
│   ├── models/
│   │   ├── sdxl_base.yaml             # stabilityai/stable-diffusion-xl-base-1.0
│   │   └── juggernaut_xl.yaml         # RunDiffusion/Juggernaut-XL-v9
│   ├── experiments/
│   │   ├── ablation_spg_scale.yaml    # SPG scale 消融实验
│   │   ├── ablation_injection.yaml    # 注入层数 / 注入时机
│   │   ├── styleid_baseline.yaml      # StyleID 对比基线
│   │   └── sendvae_pretrain.yaml      # Send-VAE 语义解耦预处理
│   └── eval/
│       └── metrics.yaml               # 评估指标配置
│
├── src/                               # ===== 核心源码（可安装包） =====
│   └── fashionforge/
│       ├── __init__.py
│       ├── version.py                 # __version__ = "0.4.0"
│       │
│       ├── models/                    # --- 模型定义层 ---
│       │   ├── __init__.py
│       │   ├── attention/
│       │   │   ├── __init__.py
│       │   │   ├── spg_processor.py       # SPGAttnProcessor（自注意力 KV 注入）
│       │   │   ├── styleid_processor.py   # StyleID 注意力操纵（Q保持 + AdaIN + 温度缩放）
│       │   │   └── registry.py            # 注意力处理器注册表，按名称实例化
│       │   │
│       │   ├── encoders/
│       │   │   ├── __init__.py
│       │   │   ├── garment_encoder.py     # 服装特征提取（CLIP / DINOv2）
│       │   │   └── sendvae_wrapper.py     # Send-VAE 语义解耦编码器（实验性）
│       │   │
│       │   ├── segmentation/
│       │   │   ├── __init__.py
│       │   │   └── cloth_segmenter.py     # 服装分割（SegFormer）
│       │   │
│       │   └── controlnet/
│       │       ├── __init__.py
│       │       └── preprocessors.py       # Canny / Scribble / DensePose 预处理
│       │
│       ├── pipelines/                 # --- 生成 Pipeline 层 ---
│       │   ├── __init__.py
│       │   ├── base_pipeline.py           # 抽象基类：定义 __call__ 接口
│       │   ├── spg_pipeline.py            # v2 核心：SDXL + ControlNet + SPG 三分支采样
│       │   ├── trinity_pipeline.py        # v3：SPG + IP-Adapter 集成
│       │   └── styleid_pipeline.py        # StyleID 无训练迁移 pipeline（新增）
│       │
│       ├── training/                  # --- 训练 / 微调层 ---
│       │   ├── __init__.py
│       │   ├── lora_trainer.py            # LoRA / SAD-LoRA 微调
│       │   ├── hypernetwork.py            # SigStyle 风格超网络训练
│       │   └── losses.py                  # 损失函数（LPIPS、CLIP-style、FID）
│       │
│       ├── evaluation/                # --- 评估层 ---
│       │   ├── __init__.py
│       │   ├── metrics.py                 # CLIP 相似度、FID、LPIPS、品牌分类准确率
│       │   ├── evaluator.py               # 批量评估引擎
│       │   └── visualization.py           # 对比图生成、论文 figure 排版
│       │
│       ├── data/                      # --- 数据处理层 ---
│       │   ├── __init__.py
│       │   ├── dataset.py                 # PyTorch Dataset（模特-面料-prompt 三元组）
│       │   ├── transforms.py              # 图像预处理 / 增强
│       │   └── catalog.py                 # 品牌面料库管理
│       │
│       └── utils/                     # --- 工具层 ---
│           ├── __init__.py
│           ├── config.py                  # OmegaConf / Hydra 配置加载
│           ├── logging.py                 # 统一日志（loguru）
│           ├── device.py                  # GPU 检测、显存管理、dtype 选择
│           ├── reproducibility.py         # 种子固定、确定性设置
│           └── io.py                      # 图像 I/O、元数据保存
│
├── scripts/                           # ===== 入口脚本 =====
│   ├── generate.py                    # 单张生成（CLI 入口）
│   ├── batch_generate.py              # 批量生成
│   ├── run_ablation.py                # 消融实验自动化
│   ├── run_eval.py                    # 评估 pipeline
│   ├── train_lora.py                  # LoRA 训练入口
│   ├── export_figures.py              # 论文 figure 导出
│   └── slurm/
│       ├── submit_generate.sh         # SLURM 生成任务提交
│       ├── submit_ablation.sh         # SLURM 消融实验
│       └── submit_train.sh            # SLURM 训练任务
│
├── notebooks/                         # ===== Jupyter 探索 =====
│   ├── 01_sanity_check.ipynb          # pipeline 验证
│   ├── 02_attention_analysis.ipynb    # 注意力图可视化
│   └── 03_sendvae_exploration.ipynb   # Send-VAE 解耦实验
│
├── tests/                             # ===== 测试 =====
│   ├── conftest.py
│   ├── test_attention.py
│   ├── test_pipeline.py
│   └── test_config.py
│
├── data/                              # ===== 数据（.gitignore，符号链接到集群存储） =====
│   ├── raw/                           # 原始数据集
│   │   ├── model_images/
│   │   └── fabric_images/
│   ├── processed/                     # 预处理后数据
│   └── catalogs/                      # 品牌面料库
│       ├── lululemon/
│       ├── chanel/
│       └── index.json
│
├── outputs/                           # ===== 实验输出（.gitignore） =====
│   └── {experiment_name}/
│       └── {timestamp}/
│           ├── images/
│           ├── metrics.json
│           ├── config_snapshot.yaml
│           └── run.log
│
└── docs/                              # ===== 文档 =====
    ├── CHANGELOG.md                   # 版本更新日志
    ├── MIGRATION.md                   # 旧代码迁移指南（v2→v4）
    └── architecture.md                # 本文档
```

---

## 2. 核心模块设计详解

### 2.1 配置系统：Hydra + OmegaConf

放弃之前散落在 `dataclass` 里的硬编码参数，统一使用 YAML + Hydra。

```yaml
# configs/base.yaml
defaults:
  - models: sdxl_base
  - _self_

seed: 42
device: cuda
dtype: float16

generation:
  num_inference_steps: 25
  cfg_scale: 7.5
  width: 1024
  height: 1024

spg:
  scale: 2.5
  injection_layers: 6
  injection_start: 0.0
  injection_end: 0.8
  target_blocks: ["up_blocks"]
  target_attn: "attn1"     # 自注意力

controlnet:
  scale: 0.6
  preprocessor: "canny"
  canny_low: 100
  canny_high: 200

masking:
  enabled: true
  target: "Upper-clothes"
  blur_kernel: 5
  expand_pixels: 10
  feather_strength: 0.3

prompt:
  positive: "a model wearing a stylish garment, professional fashion photography"
  negative: "low quality, blurry, deformed hands, extra fingers"
```

```yaml
# configs/experiments/ablation_spg_scale.yaml
defaults:
  - override /models: juggernaut_xl

sweep:
  param: spg.scale
  values: [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]
  
output_dir: outputs/ablation_spg_scale
```

```python
# src/fashionforge/utils/config.py
from omegaconf import OmegaConf, DictConfig
from hydra import compose, initialize_config_dir

def load_config(config_path: str = "configs", overrides: list[str] | None = None) -> DictConfig:
    """加载实验配置，支持命令行覆盖。"""
    with initialize_config_dir(config_dir=config_path, version_base="1.3"):
        cfg = compose(config_name="base", overrides=overrides or [])
    return cfg

# 使用示例：
# python scripts/generate.py spg.scale=3.0 models=juggernaut_xl seed=123
```

### 2.2 Pipeline 抽象

所有 pipeline 继承统一基类，确保接口一致：

```python
# src/fashionforge/pipelines/base_pipeline.py
from abc import ABC, abstractmethod
from dataclasses import dataclass
from PIL import Image
from omegaconf import DictConfig

@dataclass
class GenerationResult:
    """统一的生成结果容器。"""
    image: Image.Image
    intermediates: dict[str, Image.Image]  # canny, mask, attention_map 等
    metadata: dict                          # 完整的生成参数快照
    elapsed_seconds: float

class BaseFashionPipeline(ABC):
    """所有 pipeline 的抽象基类。"""

    def __init__(self, cfg: DictConfig):
        self.cfg = cfg
        self._loaded = False

    @abstractmethod
    def load_models(self) -> None:
        """加载所有模型到设备。"""
        ...

    @abstractmethod
    def generate(
        self,
        model_image: Image.Image,
        fabric_image: Image.Image,
        prompt: str | None = None,
        **kwargs,
    ) -> GenerationResult:
        """核心生成接口。"""
        ...

    def unload_models(self) -> None:
        """释放显存。"""
        import torch, gc
        for attr in dir(self):
            obj = getattr(self, attr, None)
            if hasattr(obj, "to"):
                try:
                    obj.to("cpu")
                except Exception:
                    pass
        gc.collect()
        torch.cuda.empty_cache()
        self._loaded = False
```

```python
# src/fashionforge/pipelines/spg_pipeline.py
class SPGPipeline(BaseFashionPipeline):
    """v2 核心 Pipeline：SDXL + ControlNet + 三分支 SPG 采样。"""

    def load_models(self) -> None:
        from diffusers import ControlNetModel, AutoencoderKL
        from ..models.attention.registry import build_attn_processors
        # ... 模型加载逻辑（从你现有 v2 代码迁移）

    def generate(self, model_image, fabric_image, prompt=None, **kwargs) -> GenerationResult:
        cfg = OmegaConf.merge(self.cfg, kwargs)
        
        # 1. 预处理
        canny_map = self.preprocess_structure(model_image)
        mask = self.segment_garment(model_image) if cfg.masking.enabled else None
        ref_features = self.extract_reference_features(fabric_image)
        
        # 2. 三分支去噪循环
        latents = self._denoise_loop(canny_map, ref_features, mask, cfg)
        
        # 3. VAE 解码
        image = self.decode_latents(latents)
        
        return GenerationResult(
            image=image,
            intermediates={"canny": canny_map, "mask": mask},
            metadata=OmegaConf.to_container(cfg, resolve=True),
            elapsed_seconds=elapsed,
        )
```

### 2.3 注意力处理器注册表

避免在 pipeline 里硬编码注意力处理器类型：

```python
# src/fashionforge/models/attention/registry.py
from typing import Type
from diffusers.models.attention_processor import AttnProcessor2_0

_REGISTRY: dict[str, Type] = {}

def register(name: str):
    def decorator(cls):
        _REGISTRY[name] = cls
        return cls
    return decorator

def build_attn_processors(
    unet,
    method: str,           # "spg" | "styleid" | "default"
    injection_layers: int = 6,
    **kwargs,
) -> dict[str, object]:
    """根据方法名构建注意力处理器字典。"""
    processor_cls = _REGISTRY.get(method)
    if processor_cls is None:
        raise ValueError(f"Unknown attention method: {method}. Available: {list(_REGISTRY)}")
    
    up_block_names = sorted([
        name for name in unet.attn_processors
        if "up_blocks" in name and "attn1" in name
    ])
    target_names = set(up_block_names[-injection_layers:])
    
    processors = {}
    for name in unet.attn_processors:
        if name in target_names:
            attn_block = _resolve_attn_block(unet, name)
            hidden_size = attn_block.to_q.in_features
            processors[name] = processor_cls(hidden_size=hidden_size, **kwargs)
        else:
            processors[name] = AttnProcessor2_0()
    return processors
```

```python
# src/fashionforge/models/attention/spg_processor.py
from .registry import register

@register("spg")
class SPGAttnProcessor:
    """SPG 自注意力 KV 注入处理器。"""
    def __init__(self, hidden_size: int, scale: float = 1.0):
        self.hidden_size = hidden_size
        self.scale = scale
        self.ref_k: torch.Tensor | None = None
        self.ref_v: torch.Tensor | None = None
    # ... __call__ 实现
```

```python
# src/fashionforge/models/attention/styleid_processor.py
from .registry import register

@register("styleid")
class StyleIDAttnProcessor:
    """StyleID 注意力操纵：Query Preservation + AdaIN + Temperature Scaling。"""
    def __init__(self, hidden_size: int, temperature: float = 1.0, adain_strength: float = 1.0):
        self.hidden_size = hidden_size
        self.temperature = temperature
        self.adain_strength = adain_strength
    # ... __call__ 实现
```

### 2.4 评估系统

```python
# src/fashionforge/evaluation/metrics.py
import torch
from dataclasses import dataclass

@dataclass
class EvalResult:
    clip_style_sim: float      # CLIP 风格相似度（生成 vs 面料参考）
    clip_content_sim: float    # CLIP 内容相似度（生成 vs 模特结构）
    lpips: float               # 感知距离
    fid: float | None          # 需要足够样本量
    aesthetic_score: float     # LAION aesthetic predictor
    edge_preservation: float   # Canny 边缘一致性（结构保持度）

class FashionEvaluator:
    """时尚生成质量评估器。"""
    
    def __init__(self, device: str = "cuda"):
        self._load_clip()
        self._load_lpips()
        self._load_aesthetic()
    
    def evaluate_single(
        self,
        generated: Image.Image,
        model_ref: Image.Image,
        fabric_ref: Image.Image,
    ) -> EvalResult:
        ...
    
    def evaluate_batch(self, results_dir: str) -> pd.DataFrame:
        """批量评估一个实验目录，输出 CSV。"""
        ...
```

---

## 3. THU 服务器开发工作流

### 3.1 环境配置

```bash
# ===== 初始化项目 =====
# 在 THU server 的高速存储上创建项目
cd /data/$(whoami)
git clone git@github.com:rogers/fashionforge.git
cd fashionforge

# ===== 创建 Conda 环境 =====
module load anaconda/2024.02      # THU 集群 module 系统
conda create -n fashionforge python=3.11 -y
conda activate fashionforge

# 安装 PyTorch（匹配集群 CUDA 版本）
# 先确认 CUDA 版本：nvidia-smi
pip install torch==2.4.0 torchvision==0.19.0 --index-url https://download.pytorch.org/whl/cu121

# 以可编辑模式安装项目
pip install -e ".[dev]"
```

```toml
# pyproject.toml
[project]
name = "fashionforge"
version = "0.4.0"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.2.0",
    "diffusers>=0.30.0",
    "transformers>=4.40.0",
    "accelerate>=0.30.0",
    "omegaconf>=2.3.0",
    "hydra-core>=1.3.0",
    "Pillow>=10.0.0",
    "opencv-python-headless>=4.8.0",
    "loguru>=0.7.0",
    "wandb>=0.17.0",
    "torchmetrics[image]>=1.3.0",
    "clean-fid>=0.1.35",
    "open-clip-torch>=2.24.0",
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0",
    "ruff>=0.4.0",
    "pre-commit>=3.0",
    "ipykernel>=6.0",
]

[project.scripts]
ffgen = "fashionforge.cli:main"    # CLI 入口点
```

### 3.2 数据管理（符号链接策略）

THU 服务器通常有高速共享存储（如 `/data` 或 `/scratch`），模型和数据集不应放在 home 目录或 git 仓库内。

```bash
# ===== 数据目录结构（在集群高速存储上） =====
/data/$(whoami)/fashionforge_data/
├── models/                    # HuggingFace 模型缓存
│   ├── sdxl-base-1.0/
│   ├── juggernaut-xl-v9/
│   ├── controlnet-canny-sdxl/
│   └── sdxl-vae-fp16-fix/
├── datasets/
│   ├── fashion_pairs/         # 模特-面料配对数据集
│   └── omnistyle_1m/          # 如果后续使用
└── outputs/                   # 所有实验输出

# ===== 在项目目录中创建符号链接 =====
cd /data/$(whoami)/fashionforge
ln -s /data/$(whoami)/fashionforge_data/models data/models
ln -s /data/$(whoami)/fashionforge_data/datasets data/datasets
ln -s /data/$(whoami)/fashionforge_data/outputs outputs

# ===== 设置 HuggingFace 缓存路径 =====
# 写入 .env 或 ~/.bashrc
export HF_HOME=/data/$(whoami)/fashionforge_data/models/hf_cache
export TRANSFORMERS_CACHE=$HF_HOME
```

### 3.3 SLURM 任务提交

```bash
#!/bin/bash
# scripts/slurm/submit_generate.sh
#SBATCH --job-name=ffgen
#SBATCH --partition=gpu           # THU GPU 分区名（按实际情况修改）
#SBATCH --gres=gpu:a100:1         # 申请 1 张 A100
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/%j_%x.out
#SBATCH --error=logs/slurm/%j_%x.err

# 环境初始化
source ~/.bashrc
module load anaconda/2024.02
conda activate fashionforge

# 确保日志目录存在
mkdir -p logs/slurm

# 运行生成
python scripts/generate.py \
    models=juggernaut_xl \
    spg.scale=${SPG_SCALE:-2.5} \
    generation.num_inference_steps=${STEPS:-25} \
    seed=${SEED:-42} \
    "$@"
```

```bash
#!/bin/bash
# scripts/slurm/submit_ablation.sh
#SBATCH --job-name=ff_ablation
#SBATCH --partition=gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/%j_%x.out
#SBATCH --array=0-5                # 6 个消融点并行

source ~/.bashrc
module load anaconda/2024.02
conda activate fashionforge

SPG_SCALES=(0.5 1.0 1.5 2.0 2.5 3.0)
CURRENT_SCALE=${SPG_SCALES[$SLURM_ARRAY_TASK_ID]}

python scripts/run_ablation.py \
    +experiment=ablation_spg_scale \
    spg.scale=$CURRENT_SCALE
```

### 3.4 便捷 Makefile

```makefile
# Makefile
.PHONY: setup test lint generate ablation eval clean

# ===== 环境 =====
setup:
	pip install -e ".[dev]"
	pre-commit install

# ===== 质量检查 =====
lint:
	ruff check src/ scripts/
	ruff format --check src/ scripts/

format:
	ruff format src/ scripts/

test:
	pytest tests/ -v --tb=short

# ===== 生成 =====
generate:
	python scripts/generate.py $(ARGS)

batch:
	python scripts/batch_generate.py $(ARGS)

# ===== 研究 =====
ablation:
	sbatch scripts/slurm/submit_ablation.sh

eval:
	python scripts/run_eval.py experiment_dir=$(DIR)

figures:
	python scripts/export_figures.py experiment_dir=$(DIR)

# ===== 清理 =====
clean:
	find . -type d -name __pycache__ -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
```

---

## 4. Git 版本管理策略

### 4.1 分支模型

```
main              ← 稳定可复现版本（每个论文提交时打 tag）
├── develop       ← 日常开发集成分支
│   ├── feat/styleid-integration    ← StyleID 注意力操纵实现
│   ├── feat/sendvae-wrapper        ← Send-VAE 解耦编码器
│   ├── feat/eval-pipeline          ← 评估系统
│   ├── fix/vae-dtype-mismatch      ← Bug 修复
│   └── exp/high-rank-lora          ← 实验性分支（可能废弃）
└── release/v0.4  ← 论文提交冻结版本
```

**命名规范**：
- `feat/*`：新功能（会合入 develop）
- `fix/*`：Bug 修复
- `exp/*`：实验性探索（不一定合入，用完可删）
- `release/*`：论文版本冻结

### 4.2 提交规范

```
<type>(<scope>): <description>

# 示例：
feat(attention): implement StyleID Q-preservation in SA layers
fix(pipeline): resolve VAE float32/float16 dtype mismatch in decode
exp(sendvae): add linear separability probing for latent subspaces
refactor(config): migrate dataclass params to Hydra YAML system
docs: update architecture doc with THU SLURM workflow
data(catalog): add Chanel SS24 fabric reference library
```

### 4.3 .gitignore 关键规则

```gitignore
# 模型权重和大文件
*.safetensors
*.ckpt
*.bin
*.pt
data/models/
data/datasets/

# 实验输出
outputs/
logs/

# 环境
.env
*.egg-info/
__pycache__/
.venv/

# Jupyter
.ipynb_checkpoints/
notebooks/*.html

# IDE
.vscode/
.idea/
```

### 4.4 版本 Tag 与论文对齐

```bash
# 论文初稿提交
git tag -a v0.4.0-paper-draft -m "CVPR submission draft: SPG + ControlNet baseline"

# Rebuttal 修改
git tag -a v0.4.1-rebuttal -m "Add StyleID comparison + Send-VAE ablation"

# Camera-ready
git tag -a v0.5.0-camera-ready -m "Final: all experiments reproducible"
```

---

## 5. 迭代路线图

### Phase 1：代码重构与基线固化（1-2 周）

**目标**：把现有 v2/v3 散落代码迁移进新架构，确保可复现。

```
[ ] 搭建 fashionforge/ 项目骨架
[ ] 将 hybrid_fashion_generator_v2.py → src/fashionforge/pipelines/spg_pipeline.py
[ ] 将 SPGAttnProcessor → src/fashionforge/models/attention/spg_processor.py
[ ] 将 config_manager.py → 迁移至 Hydra YAML 体系
[ ] 将 batch_processor.py → scripts/batch_generate.py（调用 pipeline API）
[ ] 将 ClothSegmenter → src/fashionforge/models/segmentation/
[ ] 编写 tests/test_pipeline.py：固定种子 + 固定输入 → 验证输出 hash 一致
[ ] 在 THU server 上验证 SLURM 提交流程
[ ] 打 tag: v0.4.0-baseline
```

### Phase 2：评估体系建立（1 周）

**目标**：用定量指标替代肉眼观察，为后续实验提供数据支撑。

```
[ ] 实现 FashionEvaluator（CLIP style/content sim, LPIPS, aesthetic score）
[ ] 实现 edge_preservation 指标（Canny 边缘 IoU）
[ ] 对 v2 baseline 跑完整评估，建立 benchmark 数据
[ ] 配置 Weights & Biases 实验追踪
```

### Phase 3：StyleID 注意力操纵集成（2 周）

**目标**：在 SDXL 自注意力层上实现 StyleID 三件套，作为论文的核心改进点。

```
[ ] 实现 StyleIDAttnProcessor（Q Preservation + 初始 AdaIN + Temperature Scaling）
[ ] 在 registry 中注册，可通过配置切换 method: "spg" / "styleid" / "spg+styleid"
[ ] 设计对比实验：SPG-only vs StyleID-only vs SPG+StyleID
[ ] 消融实验：temperature 和 adain_strength 的影响
[ ] 与 Phase 2 评估 pipeline 集成，自动出对比表格
```

### Phase 4：Send-VAE 语义解耦探索（2-3 周）

**目标**：验证 Send-VAE 思路对迁移质量的提升，作为论文贡献点。

```
[ ] 实现 SendVAEWrapper：在 SDXL VAE latent 上添加语义/噪声子空间划分
[ ] 使用 CLIP/DINOv2 特征引导子空间分离
[ ] 线性可分性探针（linear probe）验证解耦效果
[ ] 对比实验：标准 VAE latent vs Send-VAE latent 的迁移质量
```

### Phase 5：论文实验与写作（3-4 周）

```
[ ] 生成所有论文 figure（scripts/export_figures.py）
[ ] 跑完整 ablation suite + 定量对比表
[ ] 打 tag: v0.5.0-paper-submission
[ ] 代码整理 + README + 复现脚本
```

---

## 6. 从旧代码迁移的关键映射表

| 旧文件 | 新位置 | 改动要点 |
|--------|--------|---------|
| `hybrid_fashion_generator_v2.py` | `pipelines/spg_pipeline.py` | 继承 `BaseFashionPipeline`，参数从 `DictConfig` 读取 |
| `hybrid_fashion_generator_v3_trinity.py` | `pipelines/trinity_pipeline.py` | IP-Adapter 集成逻辑保留 |
| `SPGAttnProcessor` (内嵌) | `models/attention/spg_processor.py` | 独立文件 + `@register("spg")` |
| `ClothSegmenter` (内嵌) | `models/segmentation/cloth_segmenter.py` | 独立模块 |
| `config_manager.py` / `SPGConfig` | `configs/*.yaml` + `utils/config.py` | dataclass → YAML |
| `batch_processor.py` | `scripts/batch_generate.py` | 瘦脚本，调用 pipeline API |
| `comparison_runner.py` | `scripts/run_ablation.py` + `evaluation/` | 分离生成与评估 |
| `oprator.py` / `demo_*.py` | `scripts/generate.py` | 统一入口 |

---

## 7. 注意事项

**THU Server 特殊考虑**：

- 共享 GPU 环境下，始终在 SLURM 中指定 `--gres=gpu` 申请 GPU，不要直接在 login node 上跑模型
- 模型缓存放在 `/data` 而非 `$HOME`（home 目录通常有配额限制）
- 如果集群有 Singularity/Apptainer，可以考虑用容器固化环境（但 Conda + pip 通常足够）
- 注意集群的网络代理设置：下载 HuggingFace 模型可能需要配置 `HTTP_PROXY`

**代码质量底线**：

- 每个 PR 必须通过 `ruff check` + `pytest`（通过 pre-commit hook 强制）
- 实验性代码放在 `exp/*` 分支，验证有效后再通过 PR 合入 `develop`
- 论文相关的每个关键实验，在 W&B 上留完整记录
