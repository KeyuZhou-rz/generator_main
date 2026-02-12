"""
Hybrid Fashion Generator Operator Script
Robust runner with comprehensive error handling and guaranteed output.
"""

import torch
from PIL import Image, ImageDraw, ImageFont
import traceback
import os
import sys
import time
from datetime import datetime
from typing import Optional, Tuple

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from hybrid_fashion_generator_v2 import (
    HybridFashionGenerator, 
    SPGConfig, 
    calculate_optimal_size,
    resize_preserve_aspect,
)


def create_test_model_image(size: Tuple[int, int] = (512, 768)) -> Image.Image:
    """Create a test model image with a simple human silhouette."""
    img = Image.new('RGB', size, color=(240, 240, 240))
    draw = ImageDraw.Draw(img)
    
    w, h = size
    cx = w // 2
    
    # Head
    head_r = w // 8
    draw.ellipse([cx - head_r, h//8, cx + head_r, h//8 + head_r*2], fill=(200, 180, 170))
    
    # Body (torso)
    body_top = h//8 + head_r*2
    body_bottom = h * 2 // 3
    shoulder_w = w // 3
    waist_w = w // 4
    
    # Torso trapezoid
    draw.polygon([
        (cx - shoulder_w, body_top),
        (cx + shoulder_w, body_top),
        (cx + waist_w, body_bottom),
        (cx - waist_w, body_bottom),
    ], fill=(100, 100, 120))  # Dark shirt color
    
    # Arms
    arm_w = w // 12
    draw.rectangle([cx - shoulder_w - arm_w, body_top, cx - shoulder_w, body_bottom - h//8], 
                   fill=(200, 180, 170))
    draw.rectangle([cx + shoulder_w, body_top, cx + shoulder_w + arm_w, body_bottom - h//8], 
                   fill=(200, 180, 170))
    
    # Legs
    leg_w = w // 6
    draw.rectangle([cx - leg_w, body_bottom, cx - leg_w//3, h - h//10], fill=(50, 50, 70))
    draw.rectangle([cx + leg_w//3, body_bottom, cx + leg_w, h - h//10], fill=(50, 50, 70))
    
    return img


def create_test_fabric_image(size: Tuple[int, int] = (512, 512)) -> Image.Image:
    """Create a test fabric texture image."""
    import numpy as np
    
    w, h = size
    
    # Create a fabric-like pattern
    np.random.seed(42)
    
    # Base color (light gray athletic fabric)
    base_color = np.array([180, 180, 185])
    
    # Create texture
    texture = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Add noise for fabric texture
    noise = np.random.randn(h, w, 3) * 10
    
    # Add horizontal lines for woven look
    for y in range(0, h, 4):
        noise[y:y+2, :, :] += 5
    
    # Add vertical lines
    for x in range(0, w, 4):
        noise[:, x:x+2, :] -= 5
    
    texture = np.clip(base_color + noise, 0, 255).astype(np.uint8)
    
    return Image.fromarray(texture)


def ensure_input_images(model_path: str, fabric_path: str) -> Tuple[Image.Image, Image.Image]:
    """Ensure input images exist, create test images if not."""
    
    # Model image
    if os.path.exists(model_path):
        print(f"✓ 加载模型图像: {model_path}")
        model_image = Image.open(model_path).convert('RGB')
    else:
        print(f"⚠ 未找到模型图像 '{model_path}'，创建测试图像...")
        model_image = create_test_model_image()
        model_image.save(model_path)
        print(f"  已保存测试模型图像: {model_path}")
    
    # Fabric image
    if os.path.exists(fabric_path):
        print(f"✓ 加载布料图像: {fabric_path}")
        fabric_image = Image.open(fabric_path).convert('RGB')
    else:
        print(f"⚠ 未找到布料图像 '{fabric_path}'，创建测试图像...")
        fabric_image = create_test_fabric_image()
        fabric_image.save(fabric_path)
        print(f"  已保存测试布料图像: {fabric_path}")
    
    return model_image, fabric_image


def create_error_image(
    message: str, 
    size: Tuple[int, int] = (1024, 1024)
) -> Image.Image:
    """Create an error placeholder image with message."""
    img = Image.new('RGB', size, color=(50, 50, 50))
    draw = ImageDraw.Draw(img)
    
    # Draw error message
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 24)
    except:
        font = ImageFont.load_default()
    
    # Wrap text
    lines = []
    words = message.split()
    current_line = ""
    for word in words:
        test_line = current_line + " " + word if current_line else word
        if len(test_line) < 40:
            current_line = test_line
        else:
            if current_line:
                lines.append(current_line)
            current_line = word
    if current_line:
        lines.append(current_line)
    
    # Draw centered text
    y = size[1] // 2 - len(lines) * 15
    for line in lines:
        bbox = draw.textbbox((0, 0), line, font=font)
        text_width = bbox[2] - bbox[0]
        x = (size[0] - text_width) // 2
        draw.text((x, y), line, fill=(255, 100, 100), font=font)
        y += 30
    
    return img


def create_comparison_image(
    original: Image.Image,
    canny: Image.Image,
    result: Image.Image,
    fabric: Image.Image,
    target_height: int = 512
) -> Image.Image:
    """Create a side-by-side comparison image."""
    
    # Calculate sizes maintaining aspect ratio
    def resize_to_height(img, h):
        ratio = h / img.height
        new_w = int(img.width * ratio)
        return img.resize((new_w, h), Image.LANCZOS)
    
    # Resize all images to same height
    original_r = resize_to_height(original, target_height)
    canny_r = resize_to_height(canny, target_height)
    result_r = resize_to_height(result, target_height)
    fabric_r = resize_to_height(fabric, target_height // 2)
    
    # Calculate total width
    total_width = original_r.width + canny_r.width + result_r.width + fabric_r.width + 30
    
    # Create comparison canvas
    comparison = Image.new('RGB', (total_width, target_height + 40), color=(30, 30, 30))
    draw = ImageDraw.Draw(comparison)
    
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 16)
    except:
        font = ImageFont.load_default()
    
    # Paste images with labels
    x_offset = 5
    
    # Original
    comparison.paste(original_r, (x_offset, 30))
    draw.text((x_offset, 5), "Original", fill=(255, 255, 255), font=font)
    x_offset += original_r.width + 10
    
    # Canny
    comparison.paste(canny_r, (x_offset, 30))
    draw.text((x_offset, 5), "Structure (Canny)", fill=(255, 255, 255), font=font)
    x_offset += canny_r.width + 10
    
    # Fabric (smaller, centered vertically)
    fabric_y = 30 + (target_height - fabric_r.height) // 2
    comparison.paste(fabric_r, (x_offset, fabric_y))
    draw.text((x_offset, 5), "Fabric Texture", fill=(255, 255, 255), font=font)
    x_offset += fabric_r.width + 10
    
    # Result
    comparison.paste(result_r, (x_offset, 30))
    draw.text((x_offset, 5), "Generated Result", fill=(0, 255, 100), font=font)
    
    return comparison


def progress_callback(step: int, total_steps: int, latents: torch.Tensor):
    """Progress callback for generation."""
    percent = (step + 1) / total_steps * 100
    bar_len = 30
    filled = int(bar_len * (step + 1) / total_steps)
    bar = '█' * filled + '░' * (bar_len - filled)
    print(f"\r  进度: [{bar}] {percent:.1f}% ({step + 1}/{total_steps})", end='', flush=True)


def main():
    """Main execution function with comprehensive error handling."""
    
    print("=" * 60)
    print("Hybrid Fashion Generator - SDXL + ControlNet + SPG")
    print("=" * 60)
    print()
    
    # ==================== Configuration ====================
    config = SPGConfig(
        injection_layers=6,      # Inject SPG in last 6 decoder layers
        cfg_scale=7.5,           # Classifier-free guidance scale
        spg_scale=2.5,           # Style-prompting guidance scale (increased for stronger texture)
        controlnet_scale=0.6,    # ControlNet conditioning scale (reduced for less rigid structure)
        spg_start_step=0.0,      # Start SPG from beginning
        spg_end_step=1.0,        # Apply SPG throughout
        use_spatial_mask=True,   # Enable spatial masking to prevent texture bleeding
        mask_blur_kernel=5,
        mask_expand_pixels=10,
        mask_feather_strength=0.3,
    )
    
    # Model paths - modify these for local models
    model_paths = {
        "sdxl_base": "stabilityai/stable-diffusion-xl-base-1.0",
        "controlnet_canny": "diffusers/controlnet-canny-sdxl-1.0",
        "vae": "madebyollin/sdxl-vae-fp16-fix",
    }
    
    # Input/output paths
    input_paths = {
        "model": "model_pose.jpg",
        "fabric": "fabric.png",
    }
    
    output_dir = "outputs"
    os.makedirs(output_dir, exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_paths = {
        "result": os.path.join(output_dir, f"fashion_{timestamp}.png"),
        "canny": os.path.join(output_dir, f"canny_{timestamp}.png"),
        "comparison": os.path.join(output_dir, f"comparison_{timestamp}.png"),
        "latest_result": os.path.join(output_dir, "latest_result.png"),
        "latest_comparison": os.path.join(output_dir, "latest_comparison.png"),
    }
    
    # Generation parameters
    prompt = (
        "a professional model wearing a stylish athletic t-shirt, "
        "high fashion photography, studio lighting, detailed fabric texture, "
        "clean background, professional photo"
    )
    negative_prompt = (
        "low quality, blurry, distorted, deformed, bad anatomy, "
        "cartoon, anime, painting, drawing, text, watermark, "
        "oversaturated, ugly, duplicate"
    )
    
    # ==================== Device Setup ====================
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    
    print(f"设备: {device}")
    print(f"数据类型: {dtype}")
    
    if device == "cuda":
        gpu_name = torch.cuda.get_device_name(0)
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"GPU: {gpu_name}")
        print(f"可用显存: {gpu_memory:.1f} GB")
    else:
        print("⚠ 警告: 使用CPU模式，生成速度会很慢")
    
    print()
    
    # ==================== Determine Image Size ====================
    # Now using aspect-ratio-aware sizing based on GPU memory
    # The actual dimensions will be calculated from the model image
    if device == "cuda":
        gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1024**3
        if gpu_memory >= 24:
            max_dimension = 1024
            num_steps = 30
        elif gpu_memory >= 16:
            max_dimension = 1024
            num_steps = 25
        elif gpu_memory >= 12:
            max_dimension = 768
            num_steps = 20
        else:
            max_dimension = 512
            num_steps = 15
    else:
        max_dimension = 512
        num_steps = 10
    
    print(f"最大尺寸限制: {max_dimension}")
    print(f"推理步数: {num_steps}")
    print()
    
    # ==================== Variables for cleanup ====================
    generator = None
    model_image = None
    fabric_image = None
    result = None
    canny_preview = None
    actual_width = None
    actual_height = None
    
    try:
        # ==================== Load Input Images ====================
        print("加载输入图像...")
        model_image, fabric_image = ensure_input_images(
            input_paths["model"], 
            input_paths["fabric"]
        )
        original_width, original_height = model_image.size
        print(f"  模型图像尺寸: {original_width}x{original_height}")
        print(f"  布料图像尺寸: {fabric_image.size}")
        
        # Calculate optimal output size preserving aspect ratio
        actual_width, actual_height = calculate_optimal_size(
            original_width,
            original_height,
            max_dimension=max_dimension,
            min_dimension=512,
            multiple_of=64,
        )
        aspect_ratio = original_width / original_height
        print(f"  原始宽高比: {aspect_ratio:.3f}")
        print(f"  输出尺寸: {actual_width}x{actual_height} (保持宽高比)")
        print()
        
        # ==================== Initialize Generator ====================
        print("初始化生成器...")
        start_time = time.time()
        
        generator = HybridFashionGenerator(
            base_model_id=model_paths["sdxl_base"],
            controlnet_id=model_paths["controlnet_canny"],
            vae_id=model_paths["vae"],
            device=device,
            dtype=dtype,
            config=config,
            load_segmenter=True,  # Load cloth segmenter for spatial masking
        )
        
        init_time = time.time() - start_time
        print(f"初始化完成，耗时: {init_time:.1f}秒")
        print()
        
        # ==================== Generate Image ====================
        print("开始生成图像...")
        print(f"  Prompt: {prompt[:60]}...")
        print(f"  输出尺寸: {actual_width}x{actual_height} (保持宽高比)")
        print()
        
        gen_start_time = time.time()
        
        result, canny_preview, mask_vis = generator(
            model_image=model_image,
            fabric_image=fabric_image,
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=num_steps,
            # Use aspect-ratio-aware sizing
            width=actual_width,
            height=actual_height,
            max_dimension=max_dimension,
            preserve_aspect_ratio=True,
            resize_method="fit",  # Options: "fit", "fill", "stretch"
            seed=42,
            callback=progress_callback,
            # Spatial masking to prevent texture bleeding
            mask_target="Upper-clothes",  # Only apply texture to upper body
            use_spatial_mask=True,
        )
        
        print()  # New line after progress bar
        gen_time = time.time() - gen_start_time
        print(f"生成完成，耗时: {gen_time:.1f}秒")
        print(f"  输出图像尺寸: {result.size}")
        print()
        
        # ==================== Save Results ====================
        print("保存结果...")
        
        # Save main result
        result.save(output_paths["result"])
        result.save(output_paths["latest_result"])
        print(f"  ✓ 生成结果: {output_paths['result']} ({result.size[0]}x{result.size[1]})")
        
        # Save Canny preview
        canny_preview.save(output_paths["canny"])
        print(f"  ✓ 边缘检测: {output_paths['canny']}")
        
        # Save mask visualization if available
        if mask_vis is not None:
            mask_path = os.path.join(output_dir, f"mask_{timestamp}.png")
            mask_vis.save(mask_path)
            print(f"  ✓ 遮罩可视化: {mask_path}")
        
        # Create and save comparison
        comparison = create_comparison_image(
            original=model_image,
            canny=canny_preview,
            result=result,
            fabric=fabric_image,
            target_height=min(512, actual_height)
        )
        comparison.save(output_paths["comparison"])
        comparison.save(output_paths["latest_comparison"])
        print(f"  ✓ 对比图像: {output_paths['comparison']}")
        
        print()
        print("=" * 60)
        print("✓ 生成成功完成！")
        print("=" * 60)
        print(f"  总耗时: {time.time() - start_time:.1f}秒")
        print(f"  输出图像尺寸: {result.size[0]}x{result.size[1]}")
        print(f"  输出目录: {os.path.abspath(output_dir)}")
        
        return True
        
    except torch.cuda.OutOfMemoryError as e:
        print(f"\n✗ GPU内存不足!")
        print(f"  错误: {e}")
        print()
        print("建议解决方案:")
        print("  1. 减小图像尺寸: max_dimension=768 或 512")
        print("  2. 减少推理步数: num_inference_steps=15")
        print("  3. 关闭其他GPU程序")
        print("  4. 使用 torch.cuda.empty_cache() 清理缓存")
        
        # Try to save error image
        if model_image is not None:
            err_w = actual_width if actual_width else 1024
            err_h = actual_height if actual_height else 1024
            error_img = create_error_image(f"GPU OOM Error: {str(e)[:100]}", (err_w, err_h))
            error_img.save(output_paths["result"])
            print(f"\n  已保存错误占位图: {output_paths['result']}")
        
        return False
        
    except ConnectionError as e:
        print(f"\n✗ 网络连接错误!")
        print(f"  错误: {e}")
        print()
        print("建议解决方案:")
        print("  1. 检查网络连接")
        print("  2. 设置HF镜像: export HF_ENDPOINT=https://hf-mirror.com")
        print("  3. 使用本地模型文件")
        
        return False
        
    except Exception as e:
        print(f"\n✗ 发生错误: {type(e).__name__}")
        print(f"  {e}")
        print()
        traceback.print_exc()
        
        # Try to save whatever we have
        try:
            if result is not None:
                result.save(output_paths["result"])
                print(f"\n  已保存部分结果: {output_paths['result']}")
            elif canny_preview is not None:
                canny_preview.save(output_paths["canny"])
                print(f"\n  已保存边缘检测: {output_paths['canny']}")
            elif model_image is not None:
                # Save error placeholder
                err_w = actual_width if actual_width else 1024
                err_h = actual_height if actual_height else 1024
                error_img = create_error_image(f"Error: {str(e)[:100]}", (err_w, err_h))
                error_img.save(output_paths["result"])
                print(f"\n  已保存错误占位图: {output_paths['result']}")
        except Exception as save_error:
            print(f"  无法保存图像: {save_error}")
        
        return False
        
    finally:
        # Cleanup
        if device == "cuda":
            torch.cuda.empty_cache()
        
        # Delete generator to free memory
        if generator is not None:
            del generator


def batch_generate(
    model_images: list,
    fabric_images: list,
    prompts: list,
    output_prefix: str = "batch",
    **kwargs
) -> list:
    """
    Batch generation for multiple inputs.
    
    Args:
        model_images: List of paths to model images
        fabric_images: List of paths to fabric images
        prompts: List of prompts
        output_prefix: Prefix for output files
        **kwargs: Additional arguments for generator
    
    Returns:
        List of output paths
    """
    results = []
    
    # Initialize generator once
    config = SPGConfig(**kwargs.get('config', {}))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    
    generator = HybridFashionGenerator(
        device=device,
        dtype=dtype,
        config=config,
    )
    
    for i, (model_path, fabric_path, prompt) in enumerate(zip(model_images, fabric_images, prompts)):
        print(f"\n生成 {i+1}/{len(model_images)}: {prompt[:40]}...")
        
        try:
            model_img = Image.open(model_path).convert('RGB')
            fabric_img = Image.open(fabric_path).convert('RGB')
            
            result, canny = generator(
                model_image=model_img,
                fabric_image=fabric_img,
                prompt=prompt,
                **kwargs
            )
            
            output_path = f"{output_prefix}_{i+1}.png"
            result.save(output_path)
            results.append(output_path)
            print(f"  ✓ 已保存: {output_path}")
            
        except Exception as e:
            print(f"  ✗ 失败: {e}")
            results.append(None)
    
    return results


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)