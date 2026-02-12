"""
Hybrid Fashion Design System: SDXL + ControlNet (Structure) + SPG (Texture)

This module implements a HybridFashionGenerator that separates:
- Structure: Controlled by ControlNet (Canny) using a model/pose image
- Texture: Controlled by SPG (Style-Prompting Guidance) via K/V Attention Injection
- Spatial Masking: ClothSegmenter for restricting texture to specific garments

Version: 2.0 - Added ClothSegmenter and Latent Blending
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Optional, Tuple, List, Dict, Any, Union, Callable
from dataclasses import dataclass
import cv2

from diffusers import (
    StableDiffusionXLControlNetPipeline,
    ControlNetModel,
    AutoencoderKL,
    UNet2DConditionModel,
    EulerDiscreteScheduler,
)
from diffusers.models.attention_processor import AttnProcessor2_0
from transformers import (
    CLIPTextModel, 
    CLIPTextModelWithProjection, 
    CLIPTokenizer,
    SegformerImageProcessor,
    AutoModelForSemanticSegmentation,
)


# Cloth Segmentation Labels for mattmdjaga/segformer_b2_clothes
CLOTH_LABELS = {
    0: "Background", 1: "Hat", 2: "Hair", 3: "Sunglasses", 4: "Upper-clothes",
    5: "Skirt", 6: "Pants", 7: "Dress", 8: "Belt", 9: "Left-shoe",
    10: "Right-shoe", 11: "Face", 12: "Left-leg", 13: "Right-leg",
    14: "Left-arm", 15: "Right-arm", 16: "Bag", 17: "Scarf",
}
CLOTH_LABEL_TO_ID = {v: k for k, v in CLOTH_LABELS.items()}


@dataclass
class SPGConfig:
    """Configuration for Style-Prompting Guidance injection."""
    injection_layers: int = 6
    cfg_scale: float = 7.5
    spg_scale: float = 2.5          # Increased from 1.5 for stronger texture
    controlnet_scale: float = 0.6   # Reduced from 0.8 for less rigid structure
    spg_start_step: float = 0.0
    spg_end_step: float = 1.0
    use_spatial_mask: bool = True
    mask_blur_kernel: int = 5
    mask_expand_pixels: int = 10
    mask_feather_strength: float = 0.3


class ClothSegmenter:
    """Clothing segmentation using SegFormer model."""
    
    def __init__(
        self,
        model_id: str = "mattmdjaga/segformer_b2_clothes",
        device: str = "cuda",
        dtype: torch.dtype = torch.float32,
    ):
        self.device = device
        self.dtype = dtype
        print(f"  Loading ClothSegmenter from {model_id}...")
        self.processor = SegformerImageProcessor.from_pretrained(model_id)
        self.model = AutoModelForSemanticSegmentation.from_pretrained(model_id)
        self.model = self.model.to(device)
        self.model.eval()
        print(f"  ClothSegmenter loaded successfully!")
    
    @torch.no_grad()
    def segment(self, image: Image.Image) -> np.ndarray:
        """Perform full segmentation on an image."""
        inputs = self.processor(images=image, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        outputs = self.model(**inputs)
        logits = outputs.logits
        upsampled = F.interpolate(
            logits, size=image.size[::-1], mode="bilinear", align_corners=False
        )
        return upsampled.argmax(dim=1).squeeze().cpu().numpy()
    
    @torch.no_grad()
    def get_mask(
        self,
        image: Image.Image,
        target_labels: Union[str, List[str]] = "Upper-clothes",
        blur_kernel: int = 5,
        expand_pixels: int = 0,
        feather_strength: float = 0.0,
    ) -> Tuple[np.ndarray, Image.Image]:
        """Generate a binary mask for specific clothing labels."""
        if isinstance(target_labels, str):
            target_labels = [target_labels]
        
        target_ids = []
        for label in target_labels:
            if label in CLOTH_LABEL_TO_ID:
                target_ids.append(CLOTH_LABEL_TO_ID[label])
            else:
                print(f"Warning: Unknown label '{label}'")
        
        if not target_ids:
            h, w = image.size[1], image.size[0]
            return np.zeros((h, w), dtype=np.float32), image.copy()
        
        seg_map = self.segment(image)
        mask = np.zeros_like(seg_map, dtype=np.float32)
        for label_id in target_ids:
            mask[seg_map == label_id] = 1.0
        
        if expand_pixels > 0:
            kernel = np.ones((expand_pixels * 2 + 1, expand_pixels * 2 + 1), np.uint8)
            mask = cv2.dilate(mask, kernel, iterations=1)
        
        if blur_kernel > 0:
            blur_kernel = blur_kernel if blur_kernel % 2 == 1 else blur_kernel + 1
            mask = cv2.GaussianBlur(mask, (blur_kernel, blur_kernel), 0)
        
        if feather_strength > 0:
            mask_binary = (mask > 0.5).astype(np.uint8)
            dist_inside = cv2.distanceTransform(mask_binary, cv2.DIST_L2, 5)
            max_dist = max(dist_inside.max(), 1)
            feather_width = int(max_dist * feather_strength)
            if feather_width > 0:
                feather_mask = np.clip(dist_inside / feather_width, 0, 1)
                mask = np.maximum(mask, feather_mask)
        
        mask = np.clip(mask, 0, 1)
        vis_image = self._create_mask_visualization(image, mask, target_labels)
        return mask, vis_image
    
    def _create_mask_visualization(self, image: Image.Image, mask: np.ndarray, labels: List[str]) -> Image.Image:
        img_np = np.array(image.convert("RGB"))
        overlay = np.zeros_like(img_np)
        overlay[:, :, 1] = 255
        mask_3d = np.stack([mask] * 3, axis=-1)
        blended = img_np * (1 - mask_3d * 0.5) + overlay * mask_3d * 0.5
        return Image.fromarray(blended.astype(np.uint8))
    
    def get_latent_mask(
        self,
        image: Image.Image,
        latent_height: int,
        latent_width: int,
        target_labels: Union[str, List[str]] = "Upper-clothes",
        blur_kernel: int = 5,
        expand_pixels: int = 10,
        feather_strength: float = 0.3,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ) -> Tuple[torch.Tensor, Image.Image]:
        """Generate a mask resized to latent space dimensions."""
        mask, vis_image = self.get_mask(
            image, target_labels=target_labels, blur_kernel=blur_kernel,
            expand_pixels=expand_pixels, feather_strength=feather_strength
        )
        mask_resized = cv2.resize(mask, (latent_width, latent_height), interpolation=cv2.INTER_LINEAR)
        mask_tensor = torch.from_numpy(mask_resized).to(device=device, dtype=dtype)
        mask_tensor = mask_tensor.unsqueeze(0).unsqueeze(0)
        return mask_tensor, vis_image
    
    @staticmethod
    def get_available_labels() -> List[str]:
        return list(CLOTH_LABEL_TO_ID.keys())


def calculate_optimal_size(
    original_width: int, original_height: int,
    max_dimension: int = 1024, min_dimension: int = 512, multiple_of: int = 64
) -> Tuple[int, int]:
    """Calculate optimal output size preserving aspect ratio."""
    aspect_ratio = original_width / original_height
    if original_width >= original_height:
        new_width = min(original_width, max_dimension)
        new_height = int(new_width / aspect_ratio)
    else:
        new_height = min(original_height, max_dimension)
        new_width = int(new_height * aspect_ratio)
    
    new_width = max(min_dimension, (new_width // multiple_of) * multiple_of)
    new_height = max(min_dimension, (new_height // multiple_of) * multiple_of)
    
    if new_width > max_dimension:
        new_width = (max_dimension // multiple_of) * multiple_of
    if new_height > max_dimension:
        new_height = (max_dimension // multiple_of) * multiple_of
    return new_width, new_height


def resize_preserve_aspect(
    image: Image.Image, target_width: int, target_height: int,
    method: str = "fit", background_color: Tuple[int, int, int] = (0, 0, 0)
) -> Image.Image:
    """Resize image to target dimensions while preserving aspect ratio."""
    if method == "stretch":
        return image.resize((target_width, target_height), Image.LANCZOS)
    
    original_width, original_height = image.size
    original_aspect = original_width / original_height
    target_aspect = target_width / target_height
    
    if method == "fit":
        if original_aspect > target_aspect:
            new_width = target_width
            new_height = int(target_width / original_aspect)
        else:
            new_height = target_height
            new_width = int(target_height * original_aspect)
        
        resized = image.resize((new_width, new_height), Image.LANCZOS)
        result = Image.new("RGB", (target_width, target_height), background_color)
        paste_x = (target_width - new_width) // 2
        paste_y = (target_height - new_height) // 2
        result.paste(resized, (paste_x, paste_y))
        return result
    
    elif method == "fill":
        if original_aspect > target_aspect:
            new_height = target_height
            new_width = int(target_height * original_aspect)
        else:
            new_width = target_width
            new_height = int(target_width / original_aspect)
        
        resized = image.resize((new_width, new_height), Image.LANCZOS)
        crop_x = (new_width - target_width) // 2
        crop_y = (new_height - target_height) // 2
        return resized.crop((crop_x, crop_y, crop_x + target_width, crop_y + target_height))
    else:
        raise ValueError(f"Unknown resize method: {method}")


class SPGAttnProcessor:
    """Custom Attention Processor that injects K/V features from a reference image."""
    
    def __init__(self, hidden_size: int, cross_attention_dim: Optional[int] = None, scale: float = 1.0):
        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim
        self.scale = scale
        self.reference_key: Optional[torch.Tensor] = None
        self.reference_value: Optional[torch.Tensor] = None
        self.injection_enabled: bool = False
    
    def set_reference_kv(self, reference_key: torch.Tensor, reference_value: torch.Tensor):
        self.reference_key = reference_key
        self.reference_value = reference_value
    
    def clear_reference_kv(self):
        self.reference_key = None
        self.reference_value = None
    
    def enable_injection(self, enabled: bool = True):
        self.injection_enabled = enabled
    
    def __call__(
        self, attn, hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None, *args, **kwargs
    ) -> torch.Tensor:
        residual = hidden_states
        
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        
        input_ndim = hidden_states.ndim
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        
        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])
        
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        
        query = attn.to_q(hidden_states)
        is_self_attention = encoder_hidden_states is None
        
        if is_self_attention:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        
        if (is_self_attention and self.injection_enabled and 
            self.reference_key is not None and self.reference_value is not None):
            ref_key = self.reference_key
            ref_value = self.reference_value
            if ref_key.shape[0] != key.shape[0]:
                ref_key = ref_key.expand(key.shape[0], -1, -1)
                ref_value = ref_value.expand(value.shape[0], -1, -1)
            key = torch.cat([key, ref_key], dim=1)
            value = torch.cat([value, ref_value], dim=1)
        
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        
        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        
        hidden_states = hidden_states / attn.rescale_output_factor
        return hidden_states


class HybridFashionGenerator:
    """
    Hybrid Fashion Design Generator with:
    - SDXL base model
    - ControlNet for structure control
    - SPG for texture/fabric control  
    - ClothSegmenter for spatial masking (prevents texture bleeding)
    """
    
    def __init__(
        self,
        base_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet_id: str = "diffusers/controlnet-canny-sdxl-1.0",
        vae_id: Optional[str] = "madebyollin/sdxl-vae-fp16-fix",
        segmenter_id: str = "mattmdjaga/segformer_b2_clothes",
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        config: Optional[SPGConfig] = None,
        load_segmenter: bool = True,
    ):
        self.device = device
        self.dtype = dtype
        self.config = config or SPGConfig()
        
        print("Loading models...")
        
        print("  Loading ControlNet...")
        self.controlnet = ControlNetModel.from_pretrained(
            controlnet_id, torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
        ).to(device)
        
        print("  Loading SDXL pipeline components...")
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            base_model_id, controlnet=self.controlnet, torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
        )
        
        self.unet = pipe.unet.to(device)
        self.scheduler = pipe.scheduler
        self.tokenizer = pipe.tokenizer
        self.tokenizer_2 = pipe.tokenizer_2
        self.text_encoder = pipe.text_encoder.to(device)
        self.text_encoder_2 = pipe.text_encoder_2.to(device)
        
        print("  Loading VAE (float32 for stability)...")
        if vae_id:
            self.vae = AutoencoderKL.from_pretrained(vae_id, torch_dtype=torch.float32).to(device)
        else:
            self.vae = pipe.vae.to(device, dtype=torch.float32)
        
        self.segmenter: Optional[ClothSegmenter] = None
        if load_segmenter:
            self.segmenter = ClothSegmenter(model_id=segmenter_id, device=device)
        
        del pipe
        if device == "cuda":
            torch.cuda.empty_cache()
        
        self._original_attn_processors: Dict[str, Any] = {}
        self._setup_spg_processors()
        print("Models loaded successfully!")
    
    def _setup_spg_processors(self):
        self._original_attn_processors = dict(self.unet.attn_processors)
        up_block_attn_names = sorted([
            name for name in self.unet.attn_processors.keys()
            if "up_blocks" in name and "attn1" in name
        ])
        
        n_injection_layers = self.config.injection_layers
        injection_layer_names = up_block_attn_names[-n_injection_layers:] if up_block_attn_names else []
        print(f"  Setting up SPG injection in {len(injection_layer_names)} decoder layers")
        
        new_processors = {}
        self._spg_processors: Dict[str, SPGAttnProcessor] = {}
        
        for name, processor in self.unet.attn_processors.items():
            if name in injection_layer_names:
                attn_block = self._get_attn_block(name)
                hidden_size = attn_block.to_q.in_features if attn_block else 640
                spg_processor = SPGAttnProcessor(hidden_size=hidden_size, scale=1.0)
                new_processors[name] = spg_processor
                self._spg_processors[name] = spg_processor
            else:
                new_processors[name] = AttnProcessor2_0()
        
        self.unet.set_attn_processor(new_processors)
    
    def _get_attn_block(self, name: str):
        parts = name.split(".")
        module = self.unet
        try:
            for part in parts[:-1]:
                module = module[int(part)] if part.isdigit() else getattr(module, part)
            return module
        except (AttributeError, IndexError, KeyError):
            return None
    
    def _enable_spg_injection(self, enabled: bool = True):
        for processor in self._spg_processors.values():
            processor.enable_injection(enabled)
    
    def _clear_spg_reference_kv(self):
        for processor in self._spg_processors.values():
            processor.clear_reference_kv()
    
    @staticmethod
    def preprocess_canny(
        image: Image.Image, low_threshold: int = 100, high_threshold: int = 200,
        target_size: Tuple[int, int] = (1024, 1024), resize_method: str = "fit"
    ) -> Image.Image:
        image = image.convert("RGB")
        image = resize_preserve_aspect(
            image, target_width=target_size[0], target_height=target_size[1],
            method=resize_method, background_color=(0, 0, 0)
        )
        image_np = np.array(image)
        edges = cv2.Canny(image_np, low_threshold, high_threshold)
        return Image.fromarray(np.stack([edges] * 3, axis=-1))
    
    def encode_prompt(
        self, prompt: str, negative_prompt: str = "", do_classifier_free_guidance: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        text_inputs = self.tokenizer(
            prompt, padding="max_length", max_length=self.tokenizer.model_max_length,
            truncation=True, return_tensors="pt"
        )
        text_input_ids = text_inputs.input_ids.to(self.device)
        
        text_inputs_2 = self.tokenizer_2(
            prompt, padding="max_length", max_length=self.tokenizer_2.model_max_length,
            truncation=True, return_tensors="pt"
        )
        text_input_ids_2 = text_inputs_2.input_ids.to(self.device)
        
        prompt_embeds_1 = self.text_encoder(text_input_ids, output_hidden_states=True).hidden_states[-2]
        prompt_embeds_2_out = self.text_encoder_2(text_input_ids_2, output_hidden_states=True)
        pooled_prompt_embeds = prompt_embeds_2_out[0]
        prompt_embeds_2 = prompt_embeds_2_out.hidden_states[-2]
        prompt_embeds = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)
        
        if do_classifier_free_guidance:
            uncond_inputs = self.tokenizer(
                negative_prompt, padding="max_length", max_length=self.tokenizer.model_max_length,
                truncation=True, return_tensors="pt"
            )
            uncond_input_ids = uncond_inputs.input_ids.to(self.device)
            
            uncond_inputs_2 = self.tokenizer_2(
                negative_prompt, padding="max_length", max_length=self.tokenizer_2.model_max_length,
                truncation=True, return_tensors="pt"
            )
            uncond_input_ids_2 = uncond_inputs_2.input_ids.to(self.device)
            
            uncond_embeds_1 = self.text_encoder(uncond_input_ids, output_hidden_states=True).hidden_states[-2]
            uncond_embeds_2_out = self.text_encoder_2(uncond_input_ids_2, output_hidden_states=True)
            pooled_uncond_embeds = uncond_embeds_2_out[0]
            uncond_embeds_2 = uncond_embeds_2_out.hidden_states[-2]
            uncond_embeds = torch.cat([uncond_embeds_1, uncond_embeds_2], dim=-1)
            
            prompt_embeds = torch.cat([uncond_embeds, prompt_embeds], dim=0)
            pooled_prompt_embeds = torch.cat([pooled_uncond_embeds, pooled_prompt_embeds], dim=0)
        
        return prompt_embeds.to(dtype=self.dtype), pooled_prompt_embeds.to(dtype=self.dtype)
    
    def extract_reference_features(
        self, fabric_image: Image.Image, target_size: Tuple[int, int] = (1024, 1024)
    ) -> Dict[str, torch.Tensor]:
        fabric_image = fabric_image.convert("RGB").resize(target_size, Image.LANCZOS)
        fabric_tensor = torch.from_numpy(np.array(fabric_image)).float() / 255.0
        fabric_tensor = fabric_tensor.permute(2, 0, 1).unsqueeze(0)
        fabric_tensor = (fabric_tensor * 2.0 - 1.0).to(self.device, dtype=torch.float32)
        
        with torch.no_grad():
            fabric_latent = self.vae.encode(fabric_tensor).latent_dist.sample()
            fabric_latent = fabric_latent * self.vae.config.scaling_factor
            fabric_latent = fabric_latent.to(dtype=self.dtype)
        
        ref_prompt_embeds, ref_pooled = self.encode_prompt(
            "fabric texture, material, cloth pattern", negative_prompt="", do_classifier_free_guidance=False
        )
        
        captured_kv = {}
        def create_kv_hook(name):
            def hook(module, input, output):
                hidden_states = input[0]
                captured_kv[name] = {
                    "key": module.to_k(hidden_states).detach().clone(),
                    "value": module.to_v(hidden_states).detach().clone()
                }
            return hook
        
        hooks = []
        for name in self._spg_processors.keys():
            attn_block = self._get_attn_block(name)
            if attn_block is not None and hasattr(attn_block, 'to_k'):
                hooks.append(attn_block.register_forward_hook(create_kv_hook(name)))
        
        timestep = torch.tensor([0], device=self.device, dtype=torch.long)
        add_time_ids = self._get_add_time_ids(target_size, (0, 0), target_size).to(self.device, dtype=self.dtype)
        
        with torch.no_grad():
            _ = self.unet(
                fabric_latent, timestep, encoder_hidden_states=ref_prompt_embeds,
                added_cond_kwargs={"text_embeds": ref_pooled, "time_ids": add_time_ids},
                return_dict=False
            )
        
        for hook in hooks:
            hook.remove()
        
        if captured_kv:
            print(f"    Captured reference K/V from {len(captured_kv)} layers")
        else:
            print("    WARNING: No reference features captured!")
        
        return captured_kv
    
    def _get_add_time_ids(
        self, original_size: Tuple[int, int], crops_coords_top_left: Tuple[int, int], target_size: Tuple[int, int]
    ) -> torch.Tensor:
        add_time_ids = list(original_size + crops_coords_top_left + target_size)
        return torch.tensor([add_time_ids], dtype=self.dtype)
    
    def prepare_controlnet_image(self, canny_image: Image.Image, batch_size: int = 1) -> torch.Tensor:
        canny_tensor = torch.from_numpy(np.array(canny_image)).float() / 255.0
        canny_tensor = canny_tensor.permute(2, 0, 1).unsqueeze(0).repeat(batch_size, 1, 1, 1)
        return canny_tensor.to(self.device, dtype=self.dtype)
    
    @torch.no_grad()
    def __call__(
        self,
        model_image: Image.Image,
        fabric_image: Image.Image,
        prompt: str,
        negative_prompt: str = "low quality, blurry, distorted, deformed",
        num_inference_steps: int = 50,
        guidance_scale: Optional[float] = None,
        spg_scale: Optional[float] = None,
        controlnet_scale: Optional[float] = None,
        height: Optional[int] = None,
        width: Optional[int] = None,
        max_dimension: int = 1024,
        preserve_aspect_ratio: bool = True,
        resize_method: str = "fit",
        seed: Optional[int] = None,
        callback: Optional[Callable[[int, int, torch.Tensor], None]] = None,
        canny_low_threshold: int = 100,
        canny_high_threshold: int = 200,
        mask_target: Optional[Union[str, List[str]]] = "Upper-clothes",
        use_spatial_mask: Optional[bool] = None,
        mask_blur_kernel: Optional[int] = None,
        mask_expand_pixels: Optional[int] = None,
        mask_feather_strength: Optional[float] = None,
    ) -> Tuple[Image.Image, Image.Image, Optional[Image.Image]]:
        """Generate a fashion image with controlled structure and texture."""
        
        cfg_scale = guidance_scale if guidance_scale is not None else self.config.cfg_scale
        spg_scale = spg_scale if spg_scale is not None else self.config.spg_scale
        cn_scale = controlnet_scale if controlnet_scale is not None else self.config.controlnet_scale
        
        do_spatial_mask = use_spatial_mask if use_spatial_mask is not None else self.config.use_spatial_mask
        blur_kernel = mask_blur_kernel if mask_blur_kernel is not None else self.config.mask_blur_kernel
        expand_pixels = mask_expand_pixels if mask_expand_pixels is not None else self.config.mask_expand_pixels
        feather_strength = mask_feather_strength if mask_feather_strength is not None else self.config.mask_feather_strength
        
        if do_spatial_mask and self.segmenter is None:
            print("Warning: Spatial masking requested but segmenter not loaded. Disabling.")
            do_spatial_mask = False
        
        original_width, original_height = model_image.size
        
        if preserve_aspect_ratio:
            if width is None and height is None:
                width, height = calculate_optimal_size(original_width, original_height, max_dimension=max_dimension)
                print(f"Auto-calculated size: {width}x{height} (from {original_width}x{original_height})")
            elif width is not None and height is None:
                aspect_ratio = original_height / original_width
                height = max(512, (int(width * aspect_ratio) // 64) * 64)
            elif height is not None and width is None:
                aspect_ratio = original_width / original_height
                width = max(512, (int(height * aspect_ratio) // 64) * 64)
            else:
                width = (width // 64) * 64
                height = (height // 64) * 64
        else:
            width = width if width is not None else 1024
            height = height if height is not None else 1024
            width = (width // 64) * 64
            height = (height // 64) * 64
        
        target_size = (width, height)
        latent_height = height // 8
        latent_width = width // 8
        
        print(f"Target generation size: {width}x{height}")
        print(f"Latent size: {latent_width}x{latent_height}")
        
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        
        print("Preprocessing inputs...")
        
        model_image_resized = resize_preserve_aspect(
            model_image.convert("RGB"), target_width=width, target_height=height, method=resize_method
        )
        
        canny_image = self.preprocess_canny(
            model_image, low_threshold=canny_low_threshold, high_threshold=canny_high_threshold,
            target_size=target_size, resize_method=resize_method
        )
        controlnet_image = self.prepare_controlnet_image(canny_image, batch_size=1)
        
        latent_mask: Optional[torch.Tensor] = None
        mask_vis: Optional[Image.Image] = None
        
        if do_spatial_mask and mask_target is not None:
            print(f"Generating spatial mask for: {mask_target}")
            latent_mask, mask_vis = self.segmenter.get_latent_mask(
                model_image_resized, latent_height=latent_height, latent_width=latent_width,
                target_labels=mask_target, blur_kernel=blur_kernel, expand_pixels=expand_pixels,
                feather_strength=feather_strength, device=self.device, dtype=self.dtype
            )
            print(f"    Mask coverage: {latent_mask.mean().item() * 100:.1f}%")
        
        print("Extracting fabric texture features...")
        reference_features = self.extract_reference_features(fabric_image, target_size)
        
        print("Encoding prompts...")
        prompt_embeds_text, pooled_embeds_text = self.encode_prompt(
            prompt, negative_prompt=negative_prompt, do_classifier_free_guidance=True
        )
        
        uncond_embeds = prompt_embeds_text[:1]
        cond_embeds = prompt_embeds_text[1:]
        uncond_pooled = pooled_embeds_text[:1]
        cond_pooled = pooled_embeds_text[1:]
        
        latent_shape = (1, self.unet.config.in_channels, latent_height, latent_width)
        latents = torch.randn(latent_shape, device=self.device, dtype=self.dtype)
        
        self.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = self.scheduler.timesteps
        latents = latents * self.scheduler.init_noise_sigma
        
        add_time_ids = self._get_add_time_ids(target_size, (0, 0), target_size).to(self.device, dtype=self.dtype)
        
        print(f"Starting hybrid sampling loop ({num_inference_steps} steps)...")
        print(f"  CFG Scale: {cfg_scale}, SPG Scale: {spg_scale}, ControlNet Scale: {cn_scale}")
        print(f"  Spatial Masking: {'Enabled' if do_spatial_mask else 'Disabled'}")
        
        for i, t in enumerate(timesteps):
            step_fraction = i / len(timesteps)
            spg_active = self.config.spg_start_step <= step_fraction <= self.config.spg_end_step
            
            if spg_active and reference_features:
                latent_model_input = torch.cat([latents] * 3)
                branch_embeds = torch.cat([uncond_embeds, cond_embeds, uncond_embeds], dim=0)
                branch_pooled = torch.cat([uncond_pooled, cond_pooled, uncond_pooled], dim=0)
                branch_time_ids = add_time_ids.repeat(3, 1)
                controlnet_input = controlnet_image.repeat(3, 1, 1, 1)
            else:
                latent_model_input = torch.cat([latents] * 2)
                branch_embeds = torch.cat([uncond_embeds, cond_embeds], dim=0)
                branch_pooled = torch.cat([uncond_pooled, cond_pooled], dim=0)
                branch_time_ids = add_time_ids.repeat(2, 1)
                controlnet_input = controlnet_image.repeat(2, 1, 1, 1)
            
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            added_cond_kwargs = {"text_embeds": branch_pooled, "time_ids": branch_time_ids}
            
            down_block_res_samples, mid_block_res_sample = self.controlnet(
                latent_model_input, t, encoder_hidden_states=branch_embeds,
                controlnet_cond=controlnet_input, conditioning_scale=cn_scale,
                added_cond_kwargs=added_cond_kwargs, return_dict=False
            )
            
            if spg_active and reference_features:
                for name, processor in self._spg_processors.items():
                    if name in reference_features:
                        ref_kv = reference_features[name]
                        processor.set_reference_kv(ref_kv["key"], ref_kv["value"])
                
                self._enable_spg_injection(False)
                noise_pred_uncond_text = self.unet(
                    latent_model_input[:2], t, encoder_hidden_states=branch_embeds[:2],
                    down_block_additional_residuals=[r[:2] for r in down_block_res_samples],
                    mid_block_additional_residual=mid_block_res_sample[:2],
                    added_cond_kwargs={"text_embeds": branch_pooled[:2], "time_ids": branch_time_ids[:2]},
                    return_dict=False
                )[0]
                
                noise_pred_uncond = noise_pred_uncond_text[:1]
                noise_pred_text = noise_pred_uncond_text[1:]
                
                self._enable_spg_injection(True)
                noise_pred_style = self.unet(
                    latent_model_input[2:], t, encoder_hidden_states=branch_embeds[2:],
                    down_block_additional_residuals=[r[2:] for r in down_block_res_samples],
                    mid_block_additional_residual=mid_block_res_sample[2:],
                    added_cond_kwargs={"text_embeds": branch_pooled[2:], "time_ids": branch_time_ids[2:]},
                    return_dict=False
                )[0]
                self._enable_spg_injection(False)
                
                # noise_preserve: Standard SDXL (ControlNet + Prompt, NO SPG)
                noise_preserve = noise_pred_uncond + cfg_scale * (noise_pred_text - noise_pred_uncond)
                
                # noise_spg: Full SPG (ControlNet + Prompt + SPG)
                noise_spg = noise_pred_uncond + cfg_scale * (noise_pred_text - noise_pred_uncond) + spg_scale * (noise_pred_style - noise_pred_uncond)
                
                # Latent blending: final = spg * mask + preserve * (1 - mask)
                if do_spatial_mask and latent_mask is not None:
                    noise_pred = noise_spg * latent_mask + noise_preserve * (1 - latent_mask)
                else:
                    noise_pred = noise_spg
            else:
                self._enable_spg_injection(False)
                noise_pred_all = self.unet(
                    latent_model_input, t, encoder_hidden_states=branch_embeds,
                    down_block_additional_residuals=down_block_res_samples,
                    mid_block_additional_residual=mid_block_res_sample,
                    added_cond_kwargs=added_cond_kwargs, return_dict=False
                )[0]
                
                noise_pred_uncond = noise_pred_all[:1]
                noise_pred_text = noise_pred_all[1:]
                noise_pred = noise_pred_uncond + cfg_scale * (noise_pred_text - noise_pred_uncond)
            
            latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            
            if callback is not None:
                callback(i, len(timesteps), latents)
            
            if (i + 1) % 10 == 0:
                print(f"  Step {i + 1}/{len(timesteps)}")
        
        print("Decoding final image...")
        latents = latents / self.vae.config.scaling_factor
        latents = latents.to(dtype=torch.float32)
        image = self.vae.decode(latents, return_dict=False)[0]
        
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
        image = (image * 255).round().astype(np.uint8)
        
        self._clear_spg_reference_kv()
        print("Generation complete!")
        return Image.fromarray(image), canny_image, mask_vis
    
    def get_available_mask_targets(self) -> List[str]:
        return ClothSegmenter.get_available_labels()


def main():
    """Example usage."""
    print("=" * 70)
    print("Hybrid Fashion Generator v2.0")
    print("=" * 70)
    print()
    print("Usage example:")
    print("-" * 50)
    print('''
    config = SPGConfig(
        spg_scale=2.5,           # Stronger texture
        controlnet_scale=0.6,    # Less rigid structure
        use_spatial_mask=True,   # Prevent texture bleeding
    )
    
    generator = HybridFashionGenerator(config=config, load_segmenter=True)
    
    result, canny, mask_vis = generator(
        model_image=Image.open("model.jpg"),
        fabric_image=Image.open("fabric.jpg"),
        prompt="a model wearing a stylish athletic t-shirt",
        mask_target="Upper-clothes",  # Only apply texture here!
        seed=42,
    )
    
    result.save("output.png")
    if mask_vis:
        mask_vis.save("mask.png")
    ''')
    print()
    print("Available mask targets:", ClothSegmenter.get_available_labels())


if __name__ == "__main__":
    main()