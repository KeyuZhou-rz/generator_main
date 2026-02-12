# FashionForge Makefile
# 使用方式: make generate ARGS="spg.scale=3.0 models=juggernaut_xl"

.PHONY: setup test lint format generate batch ablation eval figures clean help

# ===== 默认目标 =====
help:
	@echo "FashionForge - SPG Fashion Style Transfer"
	@echo ""
	@echo "环境管理:"
	@echo "  make setup          安装依赖 + pre-commit hooks"
	@echo "  make setup-thu      THU server 完整环境搭建"
	@echo ""
	@echo "代码质量:"
	@echo "  make lint           代码风格检查"
	@echo "  make format         自动格式化"
	@echo "  make test           运行测试"
	@echo ""
	@echo "生成:"
	@echo "  make generate ARGS='...'   单张生成"
	@echo "  make batch ARGS='...'      批量生成"
	@echo ""
	@echo "研究:"
	@echo "  make ablation       提交消融实验到 SLURM"
	@echo "  make eval DIR=...   评估实验目录"
	@echo "  make figures DIR=.. 导出论文 figure"
	@echo ""
	@echo "清理:"
	@echo "  make clean          清理缓存文件"

# ===== 环境 =====
setup:
	pip install -e ".[dev]"
	pre-commit install
	@echo "✓ 环境安装完成"

setup-thu:
	@echo "===== THU Server 环境搭建 ====="
	pip install -e ".[dev]"
	pre-commit install
	mkdir -p data/models data/datasets data/raw data/processed outputs logs/slurm
	@echo ""
	@echo "下一步："
	@echo "  1. 创建数据符号链接: ln -s /data/$$(whoami)/fashionforge_data/models data/models"
	@echo "  2. 设置 HF 缓存: export HF_HOME=/data/$$(whoami)/hf_cache"
	@echo "  3. 验证 GPU: srun --gres=gpu:1 python -c 'import torch; print(torch.cuda.get_device_name())'"

# ===== 代码质量 =====
lint:
	ruff check src/ scripts/ tests/

format:
	ruff format src/ scripts/ tests/
	ruff check --fix src/ scripts/ tests/

test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=fashionforge --cov-report=html

# ===== 生成 =====
generate:
	python scripts/generate.py $(ARGS)

batch:
	python scripts/batch_generate.py $(ARGS)

# ===== 研究（SLURM） =====
ablation:
	sbatch scripts/slurm/submit_ablation.sh

ablation-local:
	python scripts/run_ablation.py $(ARGS)

eval:
	python scripts/run_eval.py experiment_dir=$(DIR)

figures:
	python scripts/export_figures.py experiment_dir=$(DIR)

# ===== 清理 =====
clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name ".ruff_cache" -exec rm -rf {} + 2>/dev/null || true
	@echo "✓ 缓存已清理"

clean-outputs:
	@echo "⚠️  即将删除 outputs/ 中所有实验数据"
	@read -p "确认？(y/N) " confirm && [ "$$confirm" = "y" ] && rm -rf outputs/* || echo "已取消"
