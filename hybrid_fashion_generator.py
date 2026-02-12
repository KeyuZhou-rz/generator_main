"""
Hybrid Fashion Design System: SDXL + ControlNet (Structure) + SPG (Texture)

This module implements a HybridFashionGenerator that separates:
- Structure: Controlled by ControlNet (Canny) using a model/pose image
- Texture: Controlled by SPG (Style-Prompting Guidance) via K/V Attention Injection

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
from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer


@dataclass
class SPGConfig:
    """Configuration for Style-Prompting Guidance injection."""
    
    # Which layers to inject SPG (last N layers of up_blocks)
    injection_layers: int = 6
    
    # Guidance scales
    cfg_scale: float = 7.5  # λ_cfg - Classifier-Free Guidance scale
    spg_scale: float = 1.5  # λ_spg - Style-Prompting Guidance scale
    
    # ControlNet conditioning scale
    controlnet_scale: float = 0.8
    
    # SPG injection start step (fraction of total steps)
    spg_start_step: float = 0.0
    
    # SPG injection end step (fraction of total steps)
    spg_end_step: float = 1.0


class SPGAttnProcessor:
    """
    Custom Attention Processor that injects K/V features from a reference image.
    Used for Style-Prompting Guidance in the UNet decoder (up_blocks).
    """
    
    def __init__(
        self,
        hidden_size: int,
        cross_attention_dim: Optional[int] = None,
        scale: float = 1.0,
    ):
        self.hidden_size = hidden_size
        self.cross_attention_dim = cross_attention_dim
        self.scale = scale
        
        # Storage for reference K/V features
        self.reference_key: Optional[torch.Tensor] = None
        self.reference_value: Optional[torch.Tensor] = None
        self.injection_enabled: bool = False
    
    def set_reference_kv(
        self,
        reference_key: torch.Tensor,
        reference_value: torch.Tensor,
    ):
        """Set the reference K/V features for injection."""
        self.reference_key = reference_key
        self.reference_value = reference_value
    
    def clear_reference_kv(self):
        """Clear the stored reference K/V features."""
        self.reference_key = None
        self.reference_value = None
    
    def enable_injection(self, enabled: bool = True):
        """Enable or disable K/V injection."""
        self.injection_enabled = enabled
    
    def __call__(
        self,
        attn,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        temb: Optional[torch.Tensor] = None,
        *args,
        **kwargs,
    ) -> torch.Tensor:
        """
        Process attention with optional K/V injection from reference image.
        
        For self-attention in decoder layers, we inject the reference K/V
        to transfer texture/style information while preserving structure.
        """
        residual = hidden_states
        
        # Handle input normalization
        if attn.spatial_norm is not None:
            hidden_states = attn.spatial_norm(hidden_states, temb)
        
        input_ndim = hidden_states.ndim
        
        if input_ndim == 4:
            batch_size, channel, height, width = hidden_states.shape
            hidden_states = hidden_states.view(batch_size, channel, height * width).transpose(1, 2)
        
        batch_size, sequence_length, _ = (
            hidden_states.shape if encoder_hidden_states is None else encoder_hidden_states.shape
        )
        
        # Handle attention mask
        if attention_mask is not None:
            attention_mask = attn.prepare_attention_mask(attention_mask, sequence_length, batch_size)
            attention_mask = attention_mask.view(batch_size, attn.heads, -1, attention_mask.shape[-1])
        
        # Query projection
        if attn.group_norm is not None:
            hidden_states = attn.group_norm(hidden_states.transpose(1, 2)).transpose(1, 2)
        
        query = attn.to_q(hidden_states)
        
        # Determine if this is self-attention or cross-attention
        is_self_attention = encoder_hidden_states is None
        
        if is_self_attention:
            encoder_hidden_states = hidden_states
        elif attn.norm_cross:
            encoder_hidden_states = attn.norm_encoder_hidden_states(encoder_hidden_states)
        
        # Key and Value projections
        key = attn.to_k(encoder_hidden_states)
        value = attn.to_v(encoder_hidden_states)
        
        # SPG K/V Injection for self-attention in decoder
        if (
            is_self_attention
            and self.injection_enabled
            and self.reference_key is not None
            and self.reference_value is not None
        ):
            # Concatenate reference K/V with original K/V
            # This allows the model to attend to both structure and texture
            ref_key = self.reference_key
            ref_value = self.reference_value
            
            # Ensure shapes match
            if ref_key.shape[0] != key.shape[0]:
                # Expand reference to match batch size
                ref_key = ref_key.expand(key.shape[0], -1, -1)
                ref_value = ref_value.expand(value.shape[0], -1, -1)
            
            # Concatenate along sequence dimension
            key = torch.cat([key, ref_key], dim=1)
            value = torch.cat([value, ref_value], dim=1)
        
        # Reshape for multi-head attention
        inner_dim = key.shape[-1]
        head_dim = inner_dim // attn.heads
        
        query = query.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        key = key.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        value = value.view(batch_size, -1, attn.heads, head_dim).transpose(1, 2)
        
        # Scaled dot-product attention
        hidden_states = F.scaled_dot_product_attention(
            query, key, value, attn_mask=attention_mask, dropout_p=0.0, is_causal=False
        )
        
        hidden_states = hidden_states.transpose(1, 2).reshape(batch_size, -1, attn.heads * head_dim)
        hidden_states = hidden_states.to(query.dtype)
        
        # Output projection
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        
        if input_ndim == 4:
            hidden_states = hidden_states.transpose(-1, -2).reshape(batch_size, channel, height, width)
        
        # Residual connection
        if attn.residual_connection:
            hidden_states = hidden_states + residual
        
        hidden_states = hidden_states / attn.rescale_output_factor
        
        return hidden_states


class HybridFashionGenerator:
    """
    Hybrid Fashion Design Generator combining:
    - SDXL as the base model
    - ControlNet for structure control (pose, silhouette, draping)
    - SPG (Style-Prompting Guidance) for texture/fabric control
    
    This class implements a custom sampling loop that handles:
    1. ControlNet residuals for structure preservation
    2. 3-Branch SPG sampling for texture injection
    """
    
    def __init__(
        self,
        base_model_id: str = "stabilityai/stable-diffusion-xl-base-1.0",
        controlnet_id: str = "diffusers/controlnet-canny-sdxl-1.0",
        vae_id: Optional[str] = "madebyollin/sdxl-vae-fp16-fix",
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
        config: Optional[SPGConfig] = None,
    ):
        """
        Initialize the Hybrid Fashion Generator.
        
        Args:
            base_model_id: HuggingFace model ID for SDXL base
            controlnet_id: HuggingFace model ID for ControlNet
            vae_id: Optional VAE model ID (use fp16-fix for stability)
            device: Device to run on ('cuda' or 'cpu')
            dtype: Model dtype (float16 recommended for GPU)
            config: SPG configuration
        """
        self.device = device
        self.dtype = dtype
        self.config = config or SPGConfig()
        
        print("Loading models...")
        
        # Load ControlNet
        print("  Loading ControlNet...")
        self.controlnet = ControlNetModel.from_pretrained(
            controlnet_id,
            torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
        ).to(device)
        
        # Load the full pipeline to get components
        print("  Loading SDXL pipeline components...")
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            base_model_id,
            controlnet=self.controlnet,
            torch_dtype=dtype,
            variant="fp16" if dtype == torch.float16 else None,
        )
        
        # Extract components
        self.unet = pipe.unet.to(device)
        self.scheduler = pipe.scheduler
        self.tokenizer = pipe.tokenizer
        self.tokenizer_2 = pipe.tokenizer_2
        self.text_encoder = pipe.text_encoder.to(device)
        self.text_encoder_2 = pipe.text_encoder_2.to(device)
        
        # Load VAE in float32 for stability (prevents NaN issues)
        print("  Loading VAE (float32 for stability)...")
        if vae_id:
            self.vae = AutoencoderKL.from_pretrained(
                vae_id,
                torch_dtype=torch.float32,  # Always float32 for VAE
            ).to(device)
        else:
            self.vae = pipe.vae.to(device, dtype=torch.float32)
        
        # Clean up pipeline
        del pipe
        torch.cuda.empty_cache() if device == "cuda" else None
        
        # Store original attention processors for restoration
        self._original_attn_processors: Dict[str, Any] = {}
        
        # Setup SPG attention processors
        self._setup_spg_processors()
        
        print("Models loaded successfully!")
    
    def _setup_spg_processors(self):
        """
        Setup SPG attention processors in the UNet decoder (up_blocks).
        Only the last N layers get SPG injection to preserve structure.
        """
        # Store original processors
        self._original_attn_processors = dict(self.unet.attn_processors)
        
        # Count up_block attention layers
        up_block_attn_names = [
            name for name in self.unet.attn_processors.keys()
            if "up_blocks" in name and "attn1" in name  # Self-attention only
        ]
        
        # Sort to get layer order
        up_block_attn_names = sorted(up_block_attn_names)
        
        # Only inject in the last N layers
        n_injection_layers = self.config.injection_layers
        injection_layer_names = up_block_attn_names[-n_injection_layers:] if up_block_attn_names else []
        
        print(f"  Setting up SPG injection in {len(injection_layer_names)} decoder layers")
        
        # Create new processors
        new_processors = {}
        self._spg_processors: Dict[str, SPGAttnProcessor] = {}
        
        for name, processor in self.unet.attn_processors.items():
            if name in injection_layer_names:
                # Create SPG processor for injection layers
                # Get hidden size from the attention block
                attn_block = self._get_attn_block(name)
                hidden_size = attn_block.to_q.in_features if attn_block else 640
                
                spg_processor = SPGAttnProcessor(
                    hidden_size=hidden_size,
                    scale=1.0,
                )
                new_processors[name] = spg_processor
                self._spg_processors[name] = spg_processor
            else:
                # Keep original processor (or use standard AttnProcessor2_0)
                new_processors[name] = AttnProcessor2_0()
        
        # Set the new processors
        self.unet.set_attn_processor(new_processors)
    
    def _get_attn_block(self, name: str):
        """Get the attention block by name for determining hidden size."""
        parts = name.split(".")
        module = self.unet
        try:
            for part in parts[:-1]:  # Exclude 'processor'
                if part.isdigit():
                    module = module[int(part)]
                else:
                    module = getattr(module, part)
            return module
        except (AttributeError, IndexError, KeyError):
            return None
    
    def _enable_spg_injection(self, enabled: bool = True):
        """Enable or disable SPG injection in all SPG processors."""
        for processor in self._spg_processors.values():
            processor.enable_injection(enabled)
    
    def _set_spg_reference_kv(
        self,
        reference_key: torch.Tensor,
        reference_value: torch.Tensor,
    ):
        """Set reference K/V features in all SPG processors."""
        for processor in self._spg_processors.values():
            processor.set_reference_kv(reference_key, reference_value)
    
    def _clear_spg_reference_kv(self):
        """Clear reference K/V features from all SPG processors."""
        for processor in self._spg_processors.values():
            processor.clear_reference_kv()
    
    @staticmethod
    def preprocess_canny(
        image: Image.Image,
        low_threshold: int = 100,
        high_threshold: int = 200,
        target_size: Tuple[int, int] = (1024, 1024),
    ) -> Image.Image:
        """
        Preprocess image to Canny edge map for ControlNet.
        
        Args:
            image: Input PIL Image (model/pose image)
            low_threshold: Canny low threshold
            high_threshold: Canny high threshold
            target_size: Target output size (width, height)
        
        Returns:
            Canny edge map as PIL Image
        """
        # Resize image
        image = image.convert("RGB")
        image = image.resize(target_size, Image.LANCZOS)
        
        # Convert to numpy
        image_np = np.array(image)
        
        # Apply Canny edge detection
        edges = cv2.Canny(image_np, low_threshold, high_threshold)
        
        # Convert back to 3-channel image
        edges_rgb = np.stack([edges] * 3, axis=-1)
        
        return Image.fromarray(edges_rgb)
    
    def encode_prompt(
        self,
        prompt: str,
        negative_prompt: str = "",
        do_classifier_free_guidance: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode text prompts for SDXL.
        
        Returns:
            prompt_embeds: Combined text embeddings
            pooled_prompt_embeds: Pooled text embeddings
        """
        # Tokenize
        text_inputs = self.tokenizer(
            prompt,
            padding="max_length",
            max_length=self.tokenizer.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids = text_inputs.input_ids.to(self.device)
        
        text_inputs_2 = self.tokenizer_2(
            prompt,
            padding="max_length",
            max_length=self.tokenizer_2.model_max_length,
            truncation=True,
            return_tensors="pt",
        )
        text_input_ids_2 = text_inputs_2.input_ids.to(self.device)
        
        # Encode with both text encoders
        prompt_embeds_1 = self.text_encoder(text_input_ids, output_hidden_states=True)
        prompt_embeds_1 = prompt_embeds_1.hidden_states[-2]
        
        prompt_embeds_2 = self.text_encoder_2(text_input_ids_2, output_hidden_states=True)
        pooled_prompt_embeds = prompt_embeds_2[0]
        prompt_embeds_2 = prompt_embeds_2.hidden_states[-2]
        
        # Concatenate embeddings
        prompt_embeds = torch.cat([prompt_embeds_1, prompt_embeds_2], dim=-1)
        
        if do_classifier_free_guidance:
            # Encode negative prompt
            uncond_inputs = self.tokenizer(
                negative_prompt,
                padding="max_length",
                max_length=self.tokenizer.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            uncond_input_ids = uncond_inputs.input_ids.to(self.device)
            
            uncond_inputs_2 = self.tokenizer_2(
                negative_prompt,
                padding="max_length",
                max_length=self.tokenizer_2.model_max_length,
                truncation=True,
                return_tensors="pt",
            )
            uncond_input_ids_2 = uncond_inputs_2.input_ids.to(self.device)
            
            uncond_embeds_1 = self.text_encoder(uncond_input_ids, output_hidden_states=True)
            uncond_embeds_1 = uncond_embeds_1.hidden_states[-2]
            
            uncond_embeds_2 = self.text_encoder_2(uncond_input_ids_2, output_hidden_states=True)
            pooled_uncond_embeds = uncond_embeds_2[0]
            uncond_embeds_2 = uncond_embeds_2.hidden_states[-2]
            
            uncond_embeds = torch.cat([uncond_embeds_1, uncond_embeds_2], dim=-1)
            
            # Combine for batch processing
            prompt_embeds = torch.cat([uncond_embeds, prompt_embeds], dim=0)
            pooled_prompt_embeds = torch.cat([pooled_uncond_embeds, pooled_prompt_embeds], dim=0)
        
        return prompt_embeds.to(dtype=self.dtype), pooled_prompt_embeds.to(dtype=self.dtype)
    
    def extract_reference_features(
        self,
        fabric_image: Image.Image,
        target_size: Tuple[int, int] = (1024, 1024),
    ) -> Dict[str, torch.Tensor]:
        """
        Extract K/V features from the fabric reference image for SPG injection.
        
        This encodes the fabric image through the VAE and extracts attention
        features that will be used for texture transfer.
        
        Args:
            fabric_image: PIL Image of the fabric texture
            target_size: Target size for processing
        
        Returns:
            Dictionary containing reference K/V features per layer
        """
        # Preprocess fabric image
        fabric_image = fabric_image.convert("RGB")
        fabric_image = fabric_image.resize(target_size, Image.LANCZOS)
        
        # Convert to tensor
        fabric_tensor = torch.from_numpy(np.array(fabric_image)).float() / 255.0
        fabric_tensor = fabric_tensor.permute(2, 0, 1).unsqueeze(0)
        fabric_tensor = (fabric_tensor * 2.0 - 1.0).to(self.device, dtype=torch.float32)
        
        # Encode through VAE to get latent
        with torch.no_grad():
            fabric_latent = self.vae.encode(fabric_tensor).latent_dist.sample()
            fabric_latent = fabric_latent * self.vae.config.scaling_factor
            fabric_latent = fabric_latent.to(dtype=self.dtype)
        
        # Extract features by running a forward pass and capturing K/V
        # We use timestep 0 (fully denoised) to get clean features
        reference_features = {}
        
        # Create a simple prompt embedding for the reference pass
        ref_prompt_embeds, ref_pooled = self.encode_prompt(
            "fabric texture, material",
            negative_prompt="",
            do_classifier_free_guidance=False,
        )
        
        # Setup hooks to capture K/V from attention layers
        captured_kv = {}
        
        def create_kv_hook(name):
            def hook(module, input, output):
                # For Attention blocks, input[0] is hidden_states
                # We need to capture the K/V that would be computed for self-attention
                hidden_states = input[0]
                
                # Get the hidden states shape for reference
                batch_size, seq_len, dim = hidden_states.shape
                
                # Compute K/V projections (these are what we'll inject later)
                key = module.to_k(hidden_states)
                value = module.to_v(hidden_states)
                
                captured_kv[name] = {
                    "key": key.detach().clone(),
                    "value": value.detach().clone()
                }
            return hook
        
        # Register hooks on SPG injection layers
        hooks = []
        for name in self._spg_processors.keys():
            attn_block = self._get_attn_block(name)
            if attn_block is not None and hasattr(attn_block, 'to_k'):
                hook = attn_block.register_forward_hook(create_kv_hook(name))
                hooks.append(hook)
                print(f"    Registered hook for: {name}")
        
        # Run forward pass with the fabric latent
        timestep = torch.tensor([0], device=self.device, dtype=torch.long)
        
        # Create added conditions for SDXL
        add_time_ids = self._get_add_time_ids(
            original_size=target_size,
            crops_coords_top_left=(0, 0),
            target_size=target_size,
        ).to(self.device, dtype=self.dtype)
        
        added_cond_kwargs = {
            "text_embeds": ref_pooled,
            "time_ids": add_time_ids,
        }
        
        with torch.no_grad():
            _ = self.unet(
                fabric_latent,
                timestep,
                encoder_hidden_states=ref_prompt_embeds,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )
        
        # Remove hooks
        for hook in hooks:
            hook.remove()
        
        # Store captured K/V
        reference_features = captured_kv
        
        # Debug: print captured layers
        if reference_features:
            print(f"    Captured reference K/V from {len(reference_features)} layers")
        else:
            print("    WARNING: No reference features captured!")
        
        return reference_features
    
    def _get_add_time_ids(
        self,
        original_size: Tuple[int, int],
        crops_coords_top_left: Tuple[int, int],
        target_size: Tuple[int, int],
    ) -> torch.Tensor:
        """Create the additional time embeddings for SDXL."""
        add_time_ids = list(original_size + crops_coords_top_left + target_size)
        add_time_ids = torch.tensor([add_time_ids], dtype=self.dtype)
        return add_time_ids
    
    def prepare_controlnet_image(
        self,
        canny_image: Image.Image,
        batch_size: int = 1,
    ) -> torch.Tensor:
        """Prepare the Canny edge map for ControlNet input."""
        # Convert to tensor
        canny_tensor = torch.from_numpy(np.array(canny_image)).float() / 255.0
        canny_tensor = canny_tensor.permute(2, 0, 1).unsqueeze(0)
        canny_tensor = canny_tensor.repeat(batch_size, 1, 1, 1)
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
        height: int = 1024,
        width: int = 1024,
        seed: Optional[int] = None,
        callback: Optional[Callable[[int, int, torch.Tensor], None]] = None,
        canny_low_threshold: int = 300,
        canny_high_threshold: int = 500,
    ) -> Image.Image:
        """
        Generate a fashion image with controlled structure and texture.
        
        Args:
            model_image: Image of the model/person (for structure via ControlNet)
            fabric_image: Image of the fabric texture (for SPG texture injection)
            prompt: Text description of the desired output
            negative_prompt: Text description of what to avoid
            num_inference_steps: Number of denoising steps
            guidance_scale: CFG scale (λ_cfg), overrides config if provided
            spg_scale: SPG scale (λ_spg), overrides config if provided
            controlnet_scale: ControlNet conditioning scale
            height: Output image height
            width: Output image width
            seed: Random seed for reproducibility
            callback: Optional callback function(step, total_steps, latents)
            canny_low_threshold: Canny edge detection low threshold
            canny_high_threshold: Canny edge detection high threshold
        
        Returns:
            Generated PIL Image
        """
        # Use config values if not overridden
        cfg_scale = guidance_scale if guidance_scale is not None else self.config.cfg_scale
        spg_scale = spg_scale if spg_scale is not None else self.config.spg_scale
        cn_scale = controlnet_scale if controlnet_scale is not None else self.config.controlnet_scale
        
        target_size = (width, height)
        
        # Set seed
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        
        print("Preprocessing inputs...")
        
        # 1. Preprocess model image to Canny edge map
        canny_image = self.preprocess_canny(
            model_image,
            low_threshold=canny_low_threshold,
            high_threshold=canny_high_threshold,
            target_size=target_size,
        )
        controlnet_image = self.prepare_controlnet_image(canny_image, batch_size=1)
        
        # 2. Extract reference features from fabric image
        print("Extracting fabric texture features...")
        reference_features = self.extract_reference_features(fabric_image, target_size)
        
        # 3. Encode prompts
        print("Encoding prompts...")
        # For 3-branch sampling, we need separate embeddings
        # Branch 1: text (prompt + uncond for CFG)
        # Branch 2: uncond only (for baseline)
        # Branch 3: uncond + SPG injection (for style)
        
        prompt_embeds_text, pooled_embeds_text = self.encode_prompt(
            prompt,
            negative_prompt=negative_prompt,
            do_classifier_free_guidance=True,
        )
        
        # Split embeddings
        uncond_embeds = prompt_embeds_text[:1]
        cond_embeds = prompt_embeds_text[1:]
        uncond_pooled = pooled_embeds_text[:1]
        cond_pooled = pooled_embeds_text[1:]
        
        # 4. Prepare latents
        latent_shape = (1, self.unet.config.in_channels, height // 8, width // 8)
        latents = torch.randn(latent_shape, device=self.device, dtype=self.dtype)
        
        # 5. Setup scheduler
        self.scheduler.set_timesteps(num_inference_steps, device=self.device)
        timesteps = self.scheduler.timesteps
        
        # Scale initial noise
        latents = latents * self.scheduler.init_noise_sigma
        
        # 6. Prepare added conditions for SDXL
        add_time_ids = self._get_add_time_ids(
            original_size=target_size,
            crops_coords_top_left=(0, 0),
            target_size=target_size,
        ).to(self.device, dtype=self.dtype)
        
        print(f"Starting hybrid sampling loop ({num_inference_steps} steps)...")
        print(f"  CFG Scale: {cfg_scale}")
        print(f"  SPG Scale: {spg_scale}")
        print(f"  ControlNet Scale: {cn_scale}")
        
        # 7. Denoising loop
        for i, t in enumerate(timesteps):
            step_fraction = i / len(timesteps)
            
            # Determine if SPG should be active this step
            spg_active = (
                self.config.spg_start_step <= step_fraction <= self.config.spg_end_step
            )
            
            # Expand latents for 3-branch prediction
            # [uncond, text, style]
            latent_model_input = torch.cat([latents] * 3)
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            
            # Prepare embeddings for 3 branches
            # uncond, text, uncond (for style branch - uses uncond text + SPG)
            branch_embeds = torch.cat([uncond_embeds, cond_embeds, uncond_embeds], dim=0)
            branch_pooled = torch.cat([uncond_pooled, cond_pooled, uncond_pooled], dim=0)
            branch_time_ids = add_time_ids.repeat(3, 1)
            
            # Prepare ControlNet image for 3 branches
            controlnet_input = controlnet_image.repeat(3, 1, 1, 1)
            
            # Prepare added conditions
            added_cond_kwargs = {
                "text_embeds": branch_pooled,
                "time_ids": branch_time_ids,
            }
            
            # Get ControlNet residuals
            down_block_res_samples, mid_block_res_sample = self.controlnet(
                latent_model_input,
                t,
                encoder_hidden_states=branch_embeds,
                controlnet_cond=controlnet_input,
                conditioning_scale=cn_scale,
                added_cond_kwargs=added_cond_kwargs,
                return_dict=False,
            )
            
            # Set up SPG for style branch (index 2)
            if spg_active and reference_features:
                # Set reference K/V for SPG processors
                # We'll inject during the style branch forward pass
                for name, processor in self._spg_processors.items():
                    if name in reference_features:
                        ref_kv = reference_features[name]
                        processor.set_reference_kv(ref_kv["key"], ref_kv["value"])
            
            # Run UNet for all 3 branches
            # We need to handle SPG injection carefully
            
            # First, run uncond and text branches without SPG
            self._enable_spg_injection(False)
            
            noise_pred_uncond_text = self.unet(
                latent_model_input[:2],
                t,
                encoder_hidden_states=branch_embeds[:2],
                down_block_additional_residuals=[r[:2] for r in down_block_res_samples],
                mid_block_additional_residual=mid_block_res_sample[:2],
                added_cond_kwargs={
                    "text_embeds": branch_pooled[:2],
                    "time_ids": branch_time_ids[:2],
                },
                return_dict=False,
            )[0]
            
            noise_pred_uncond = noise_pred_uncond_text[:1]
            noise_pred_text = noise_pred_uncond_text[1:]
            
            # Now run style branch with SPG injection
            if spg_active:
                self._enable_spg_injection(True)
            
            noise_pred_style = self.unet(
                latent_model_input[2:],
                t,
                encoder_hidden_states=branch_embeds[2:],
                down_block_additional_residuals=[r[2:] for r in down_block_res_samples],
                mid_block_additional_residual=mid_block_res_sample[2:],
                added_cond_kwargs={
                    "text_embeds": branch_pooled[2:],
                    "time_ids": branch_time_ids[2:],
                },
                return_dict=False,
            )[0]
            
            # Disable SPG for next iteration
            self._enable_spg_injection(False)
            
            # Combine predictions using SPG formula:
            # noise = uncond + λ_cfg*(text - uncond) + λ_spg*(style - uncond)
            noise_pred = (
                noise_pred_uncond
                + cfg_scale * (noise_pred_text - noise_pred_uncond)
                + spg_scale * (noise_pred_style - noise_pred_uncond)
            )
            
            # Scheduler step
            latents = self.scheduler.step(noise_pred, t, latents, return_dict=False)[0]
            
            # Callback
            if callback is not None:
                callback(i, len(timesteps), latents)
            
            # Progress
            if (i + 1) % 10 == 0:
                print(f"  Step {i + 1}/{len(timesteps)}")
        
        # 8. Decode latents
        print("Decoding final image...")
        latents = latents / self.vae.config.scaling_factor
        latents = latents.to(dtype=torch.float32)  # VAE uses float32
        
        image = self.vae.decode(latents, return_dict=False)[0]
        
        # Convert to PIL
        image = (image / 2 + 0.5).clamp(0, 1)
        image = image.cpu().permute(0, 2, 3, 1).numpy()[0]
        image = (image * 255).round().astype(np.uint8)
        
        # Clear reference features
        self._clear_spg_reference_kv()
        
        print("Generation complete!")
        return Image.fromarray(image), canny_image
    
    def save_canny_preview(
        self,
        model_image: Image.Image,
        output_path: str,
        low_threshold: int = 100,
        high_threshold: int = 200,
        target_size: Tuple[int, int] = (1024, 1024),
    ):
        """Save a preview of the Canny edge detection."""
        canny_image = self.preprocess_canny(
            model_image,
            low_threshold=low_threshold,
            high_threshold=high_threshold,
            target_size=target_size,
        )
        canny_image.save(output_path)
        return canny_image


# Example usage and testing
def main():
    """Example usage of the HybridFashionGenerator."""
    
    # Configuration
    config = SPGConfig(
        injection_layers=6,       # Inject in last 6 decoder layers
        cfg_scale=7.5,            # Standard CFG
        spg_scale=2,            # Texture injection strength
        controlnet_scale=0.8,     # Structure control strength
        spg_start_step=0.0,       # Start SPG from beginning
        spg_end_step=1.0,         # Apply SPG throughout
    )
    
    print("="*60)
    print("Hybrid Fashion Generator - SDXL + ControlNet + SPG")
    print("="*60)
    print()
    print("This system separates:")
    print("  - STRUCTURE: Controlled by ControlNet (Canny edges)")
    print("  - TEXTURE: Controlled by SPG (K/V Attention Injection)")
    print()
    
    # Note: In actual usage, you would:
    # 1. Load your model image (person/pose)
    # 2. Load your fabric image (Lululemon texture, etc.)
    # 3. Initialize the generator and call it
    
    print("Example initialization code:")
    print("-"*40)
    print("""
    # Initialize generator
    generator = HybridFashionGenerator(
        base_model_id="stabilityai/stable-diffusion-xl-base-1.0",
        controlnet_id="diffusers/controlnet-canny-sdxl-1.0",
        device="cuda",
        dtype=torch.float16,
        config=config,
    )
    
    # Load images
    model_image = Image.open("model_pose.jpg")
    fabric_image = Image.open("lululemon_fabric.jpg")
    
    # Generate
    result, canny_preview = generator(
        model_image=model_image,
        fabric_image=fabric_image,
        prompt="a model wearing a white athletic t-shirt, professional photo",
        negative_prompt="low quality, blurry, distorted",
        num_inference_steps=50,
        seed=42,
    )
    
    # Save results
    result.save("output_fashion.png")
    canny_preview.save("canny_structure.png")
    """)
    
    print()
    print("Key Features:")
    print("-"*40)
    print("1. 3-Branch SPG Sampling Loop:")
    print("   - noise_pred_text: Prompt + ControlNet")
    print("   - noise_pred_uncond: Negative prompt + ControlNet")
    print("   - noise_pred_style: Negative prompt + SPG K/V + ControlNet")
    print()
    print("2. Combination Formula:")
    print("   noise = uncond + λ_cfg*(text - uncond) + λ_spg*(style - uncond)")
    print()
    print("3. Stability Features:")
    print("   - VAE in float32 to prevent NaN issues")
    print("   - SPG injection only in last 6 decoder layers")
    print("   - Configurable SPG timing (start/end step)")
    print()


if __name__ == "__main__":
    main()