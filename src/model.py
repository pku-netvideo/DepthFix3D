"""
================================================================================
DepthFix3D Core Model (model.py) — Inference Only
================================================================================

This file defines the DepthFix3D model for artifact removal in 3D reconstructed
images. It contains:
  1. DepthFix3D main model class
  2. Custom VAE forward functions with skip connections
  3. Helper functions for scheduler setup

Architecture Overview:

    Input images x                  Control signals (optional)
    [B, V, C, H, W]                depth_3dgs, depth_pc, render_pc
    V=2: input, ref                       |
         |                                |
         v                                |
    +---------+                           |
    |   VAE   |                           |
    | Encoder |---- skip features ---+    |
    +----+----+                      |    |
         | z (latent)                |    |
         v                          v    v
    +---------+                  +-------------+
    |  UNet   |<-----------------| ControlNet  |
    | (denoiser)  control signals|  (5ch input) |
    | mv_unet |                  | d3dgs+dpc+  |
    +----+----+                  | render_pc   |
         | z_denoised            +-------------+
         v
    +---------+
    |   VAE   |<--- skip features (from Encoder)
    | Decoder |
    +----+----+
         |
         v
    Restored image [B, V, C, H, W]

Key Concepts:
- V (num_views): number of views, typically 2 (input_view + ref_view)
- input_view (view 0): degraded image to restore
- ref_view (view 1): clean reference image from a nearby viewpoint
- render_pc: point cloud rendered RGB, used as ControlNet input (NOT as a view)
- ControlNet: 5-channel input (depth_3dgs + depth_pc + render_pc)
- timestep: diffusion timestep, fixed at 199 (single-step denoising)
================================================================================
"""

import os
import sys
import numpy as np
from PIL import Image
import torch
from torchvision import transforms
from transformers import AutoTokenizer, CLIPTextModel
from diffusers import AutoencoderKL, DDPMScheduler
from peft import LoraConfig
from einops import rearrange, repeat


# ==============================================================================
# Helper Functions
# ==============================================================================

def make_1step_sched():
    """
    Create a single-step scheduler for one-step denoising.

    DepthFix3D uses a single-step diffusion model and only requires one denoising
    pass. This is based on SD-Turbo's scheduler configuration, set to single-step mode.

    Returns:
        noise_scheduler_1step: configured single-step DDPM scheduler
    """
    noise_scheduler_1step = DDPMScheduler.from_pretrained(
        "stabilityai/sd-turbo", subfolder="scheduler"
    )
    noise_scheduler_1step.set_timesteps(1, device="cuda")
    noise_scheduler_1step.alphas_cumprod = noise_scheduler_1step.alphas_cumprod.cuda()
    return noise_scheduler_1step


# ==============================================================================
# VAE Skip Connection Implementation
# ==============================================================================
#
# Standard VAE Encoder and Decoder are fully separated, connected only through
# the latent space. This loses high-frequency detail.
#
# DepthFix3D adds skip connections, passing Encoder downsampling features
# directly to the Decoder:
#
#     Encoder                    Decoder
#     +------+                  +------+
#     |conv_in|                  |conv_in|
#     +--+---+                  +--+---+
#        |                         |
#     +--v---+    skip_conv_4   +--v---+
#     |down_0| ----------------> | up_3 |
#     +--+---+                  +--+---+
#        |                         |
#     +--v---+    skip_conv_3   +--v---+
#     |down_1| ----------------> | up_2 |
#     +--+---+                  +--+---+
#        |                         |
#     +--v---+    skip_conv_2   +--v---+
#     |down_2| ----------------> | up_1 |
#     +--+---+                  +--+---+
#        |                         |
#     +--v---+    skip_conv_1   +--v---+
#     |down_3| ----------------> | up_0 |
#     +--+---+                  +--+---+
#        |                         |
#        v                         v
#     latent z                  output
# ==============================================================================

def my_vae_encoder_fwd(self, sample):
    """
    Custom VAE Encoder forward function.

    Unlike the original: saves each down_block output to self.current_down_blocks
    for use by the Decoder's skip connections.

    Args:
        sample: input image [B, 3, H, W]

    Returns:
        latent: encoded latent [B, 4, H/8, W/8]

    Side Effect:
        self.current_down_blocks: saves 4 downsampling features for Decoder use
    """
    sample = self.conv_in(sample)
    l_blocks = []
    # down: progressively downsample while saving intermediate features
    for down_block in self.down_blocks:
        l_blocks.append(sample)  # save current layer features (for skip connection)
        sample = down_block(sample)
    # middle
    sample = self.mid_block(sample)
    sample = self.conv_norm_out(sample)
    sample = self.conv_act(sample)
    sample = self.conv_out(sample)
    # save downsampling features for Decoder use
    self.current_down_blocks = l_blocks
    return sample


def my_vae_decoder_fwd(self, sample, latent_embeds=None):
    """
    Custom VAE Decoder forward function.

    Unlike the original: retrieves Encoder features from self.incoming_skip_acts,
    projects them through skip_conv layers and adds them to upsampling features.

    Args:
        sample: latent [B, 4, H/8, W/8]
        latent_embeds: optional latent embedding (unused)

    Returns:
        output: decoded image [B, 3, H, W]

    Requires:
        self.incoming_skip_acts: 4 downsampling features from Encoder
        self.skip_conv_1~4: projection conv layers
        self.gamma: skip connection strength coefficient
        self.ignore_skip: whether to bypass skip connections
    """
    sample = self.conv_in(sample)
    upscale_dtype = next(iter(self.up_blocks.parameters())).dtype
    # middle
    sample = self.mid_block(sample, latent_embeds)
    sample = sample.to(upscale_dtype)

    if not self.ignore_skip:
        # Use skip connections
        skip_convs = [self.skip_conv_1, self.skip_conv_2, self.skip_conv_3, self.skip_conv_4]
        # up: progressively upsample while fusing Encoder features
        for idx, up_block in enumerate(self.up_blocks):
            # Get corresponding Encoder features (reversed order since Encoder downsamples)
            # incoming_skip_acts[::-1] turns [down0, down1, down2, down3] into [down3, down2, down1, down0]
            skip_in = skip_convs[idx](self.incoming_skip_acts[::-1][idx] * self.gamma)
            # add skip: merge Encoder features into current features
            sample = sample + skip_in
            sample = up_block(sample, latent_embeds)
    else:
        # No skip connections (for ablation experiments)
        for idx, up_block in enumerate(self.up_blocks):
            sample = up_block(sample, latent_embeds)

    # post-process
    if latent_embeds is None:
        sample = self.conv_norm_out(sample)
    else:
        sample = self.conv_norm_out(sample, latent_embeds)
    sample = self.conv_act(sample)
    sample = self.conv_out(sample)
    return sample


# ==============================================================================
# DepthFix3D Main Model Class
# ==============================================================================

class DepthFix3D(torch.nn.Module):
    """
    DepthFix3D model for artifact removal in 3D reconstructed images.

    Components:
    - Text Encoder (CLIP): frozen, provides text conditioning
    - VAE (with LoRA & skip connections): encodes/decodes images
    - UNet (mv_unet): multi-view denoiser with cross-view attention
    - ControlNet (optional, 5-channel input): depth + render_pc guidance
    - Scheduler (single-step DDPM): one-step denoising

    Loading modes:
    1. From Difix model directory (recommended):
       pretrained_path = path to difix_ref directory (contains vae/, unet/, etc.)
       Then load ControlNet from controlnet_path (.pkl checkpoint)
    2. From sd-turbo + pkl:
       pretrained_path = path to .pkl checkpoint
       Uses sd-turbo as base and applies saved weights

    Args:
        pretrained_path: path to Difix model directory OR .pkl checkpoint
        controlnet_path: path to .pkl containing ControlNet weights (for mode 1)
        lora_rank_vae: VAE LoRA rank (default 4, only used without pretrained)
        mv_unet: whether to use multi-view UNet (cross-view attention)
        timestep: diffusion timestep (default 199, single-step denoising)
        use_depth_control: whether to enable ControlNet depth guidance
        base_model: base model path or HuggingFace repo (default stabilityai/sd-turbo)
    """

    def __init__(self, pretrained_path=None, controlnet_path=None,
                 lora_rank_vae=4, mv_unet=False, timestep=199,
                 use_depth_control=False, base_model=None):
        super().__init__()

        # Use stabilityai/sd-turbo as default base model
        if base_model is None:
            base_model = "stabilityai/sd-turbo"

        self.use_depth_control = use_depth_control

        # Check if pretrained_path is a Difix model directory
        is_difix_model_dir = (
            pretrained_path is not None and
            os.path.isdir(pretrained_path) and
            os.path.exists(os.path.join(pretrained_path, "vae", "diffusion_pytorch_model.safetensors"))
        )

        if is_difix_model_dir:
            # =================================================================
            # Mode 1: Load from Difix model directory (recommended)
            # Uses custom DifixAutoencoderKL with built-in LoRA + skip_conv
            # =================================================================
            print("=" * 60)
            print(f"Loading Difix model from directory: {pretrained_path}")
            print("=" * 60)

            # Add Difix VAE directory to Python path for custom AutoencoderKL
            difix_vae_path = os.path.join(pretrained_path, "vae")
            if difix_vae_path not in sys.path:
                sys.path.insert(0, difix_vae_path)
            from autoencoder_kl import AutoencoderKL as DifixAutoencoderKL

            self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(pretrained_path, "tokenizer"))
            self.text_encoder = CLIPTextModel.from_pretrained(os.path.join(pretrained_path, "text_encoder")).cuda()
            vae = DifixAutoencoderKL.from_pretrained(difix_vae_path)
            print("Loaded Difix VAE with LoRA + skip_conv")

            self.lora_rank_vae = vae.config.lora_rank
            target_modules_vae = ["conv1", "conv2", "conv_in", "conv_shortcut", "conv", "conv_out",
                "skip_conv_1", "skip_conv_2", "skip_conv_3", "skip_conv_4",
                "to_k", "to_q", "to_v", "to_out.0",
            ]
            target_modules = []
            for id, (name, param) in enumerate(vae.named_modules()):
                if 'decoder' in name and any(name.endswith(x) for x in target_modules_vae):
                    target_modules.append(name)
            self.target_modules_vae = target_modules

            if mv_unet:
                from mv_unet import UNet2DConditionModel
            else:
                from diffusers import UNet2DConditionModel

            unet = UNet2DConditionModel.from_pretrained(os.path.join(pretrained_path, "unet"))
            print("Loaded Difix UNet")

            _pretrained_sd = None

        elif pretrained_path is not None and pretrained_path.endswith(".pkl"):
            # =================================================================
            # Mode 2: Load from sd-turbo base + pkl checkpoint
            # =================================================================
            is_local_path = base_model.startswith("/") or base_model.startswith("./") or base_model.startswith("../")

            if is_local_path:
                self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(base_model, "tokenizer"))
                self.text_encoder = CLIPTextModel.from_pretrained(os.path.join(base_model, "text_encoder")).cuda()
                vae = AutoencoderKL.from_pretrained(os.path.join(base_model, "vae"))
            else:
                self.tokenizer = AutoTokenizer.from_pretrained(base_model, subfolder="tokenizer")
                self.text_encoder = CLIPTextModel.from_pretrained(base_model, subfolder="text_encoder").cuda()
                vae = AutoencoderKL.from_pretrained(base_model, subfolder="vae")

            vae.encoder.forward = my_vae_encoder_fwd.__get__(vae.encoder, vae.encoder.__class__)
            vae.decoder.forward = my_vae_decoder_fwd.__get__(vae.decoder, vae.decoder.__class__)
            vae.decoder.skip_conv_1 = torch.nn.Conv2d(512, 512, kernel_size=(1, 1), stride=(1, 1), bias=False).cuda()
            vae.decoder.skip_conv_2 = torch.nn.Conv2d(256, 512, kernel_size=(1, 1), stride=(1, 1), bias=False).cuda()
            vae.decoder.skip_conv_3 = torch.nn.Conv2d(128, 512, kernel_size=(1, 1), stride=(1, 1), bias=False).cuda()
            vae.decoder.skip_conv_4 = torch.nn.Conv2d(128, 256, kernel_size=(1, 1), stride=(1, 1), bias=False).cuda()
            vae.decoder.ignore_skip = False
            vae.decoder.gamma = 1

            if mv_unet:
                from mv_unet import UNet2DConditionModel
            else:
                from diffusers import UNet2DConditionModel

            if is_local_path:
                unet = UNet2DConditionModel.from_pretrained(os.path.join(base_model, "unet"))
            else:
                unet = UNet2DConditionModel.from_pretrained(base_model, subfolder="unet")

            print(f"Loading pretrained weights from pkl: {pretrained_path}")
            sd = torch.load(pretrained_path, map_location="cpu")

            vae_lora_config = LoraConfig(
                r=sd["rank_vae"],
                init_lora_weights="gaussian",
                target_modules=sd["vae_lora_target_modules"],
            )
            vae.add_adapter(vae_lora_config, adapter_name="vae_skip")

            _sd_vae = vae.state_dict()
            for k in sd["state_dict_vae"]:
                _sd_vae[k] = sd["state_dict_vae"][k]
            vae.load_state_dict(_sd_vae)

            _sd_unet = unet.state_dict()
            for k in sd["state_dict_unet"]:
                _sd_unet[k] = sd["state_dict_unet"][k]
            unet.load_state_dict(_sd_unet)

            self.lora_rank_vae = sd["rank_vae"]
            self.target_modules_vae = sd["vae_lora_target_modules"]
            _pretrained_sd = sd
            print("Pretrained weights loaded from pkl!")
        else:
            raise ValueError(
                "pretrained_path must be either a Difix model directory or a .pkl checkpoint path"
            )

        self.sched = make_1step_sched()

        # Initialize ControlNet if needed (5-channel: depth_3dgs + depth_pc + render_pc)
        if use_depth_control:
            from depth_controlnet import DepthControlNet
            self.depth_controlnet = DepthControlNet.from_unet(
                unet=unet,
                controlnet_conditioning_scale=1.0
            )
            self.depth_controlnet.to("cuda")
            print("=" * 50)
            print("DepthControlNet initialized (5-channel input)")
            print("  - depth_3dgs (1 ch)")
            print("  - depth_pc (1 ch)")
            print("  - render_pc (3 ch RGB)")
            print("=" * 50)

            # Load ControlNet weights from controlnet_path or from pkl
            if controlnet_path is not None:
                print(f"Loading ControlNet weights from: {controlnet_path}")
                ckpt = torch.load(controlnet_path, map_location="cpu")
                if "state_dict_controlnet" in ckpt:
                    self.depth_controlnet.load_state_dict(ckpt["state_dict_controlnet"])
                    print("ControlNet weights loaded successfully!")
                else:
                    print("Warning: No state_dict_controlnet found in checkpoint")
            elif _pretrained_sd is not None and "state_dict_controlnet" in _pretrained_sd:
                self.depth_controlnet.load_state_dict(_pretrained_sd["state_dict_controlnet"])
                print("Loaded ControlNet weights from pkl checkpoint")
            else:
                print("Warning: ControlNet enabled but no weights available (using initialization)")
        else:
            self.depth_controlnet = None

        unet.to("cuda")
        vae.to("cuda")

        self.unet, self.vae = unet, vae
        self.vae.decoder.gamma = 1
        self.timesteps = torch.tensor([timestep], device="cuda").long()
        self.text_encoder.requires_grad_(False)

        print("=" * 50)
        print(f"Number of parameters in UNet: {sum(p.numel() for p in unet.parameters()) / 1e6:.2f}M")
        print(f"Number of parameters in VAE: {sum(p.numel() for p in vae.parameters()) / 1e6:.2f}M")
        if self.depth_controlnet is not None:
            print(f"Number of parameters in ControlNet: {sum(p.numel() for p in self.depth_controlnet.parameters()) / 1e6:.2f}M")
        print("=" * 50)

    def set_eval(self):
        """Set model to evaluation mode and freeze all parameters."""
        self.unet.eval()
        self.vae.eval()
        self.unet.requires_grad_(False)
        self.vae.requires_grad_(False)
        if self.depth_controlnet is not None:
            self.depth_controlnet.eval()
            self.depth_controlnet.requires_grad_(False)

    def forward(self, x, depth_3dgs=None, depth_pointcloud=None, render_pc=None,
                timesteps=None, prompt=None, prompt_tokens=None):
        """
        DepthFix3D forward pass.

        Data flow:
          1. Text encoding: prompt -> tokenizer -> text_encoder -> caption_enc
          2. VAE encoding: x [B,V,3,H,W] -> VAE.encode -> z [B*V,4,H/8,W/8]
             (also saves skip features)
          3. ControlNet (optional): depth_3dgs + depth_pc + render_pc -> control features
             (5-channel input, only applied to input view)
          4. UNet denoising: z + caption + control -> model_pred -> z_denoised
          5. VAE decoding: z_denoised + skip_features -> output_image

        Args:
            x: input images [B, V, C, H, W]
               - B: batch size
               - V: num_views (typically 2: input + ref)
               - C: channels (3 for RGB)
               - H, W: image dimensions
            depth_3dgs: 3DGS rendered depth [B, 1, H, W]
            depth_pointcloud: point cloud depth [B, 1, H, W]
            render_pc: point cloud rendered RGB [B, 3, H, W] in [0, 1] range
                (used as ControlNet input, NOT as a view in x)
            timesteps: diffusion timestep (unused, uses self.timesteps)
            prompt: text prompt (string)
            prompt_tokens: pre-tokenized text (mutually exclusive with prompt)

        Returns:
            output_image: restored images [B, V, C, H, W]
        """
        # Step 1: Text encoding
        assert (prompt is None) != (prompt_tokens is None), \
            "Either prompt or prompt_tokens should be provided"
        assert (timesteps is None) != (self.timesteps is None), \
            "Either timesteps or self.timesteps should be provided"

        if prompt is not None:
            caption_tokens = self.tokenizer(
                prompt, max_length=self.tokenizer.model_max_length,
                padding="max_length", truncation=True, return_tensors="pt"
            ).input_ids.cuda()
            caption_enc = self.text_encoder(caption_tokens)[0]
        else:
            caption_enc = self.text_encoder(prompt_tokens)[0]

        # Step 2: VAE encoding
        # Reshape [B, V, C, H, W] -> [(B*V), C, H, W] for VAE processing
        B_original = x.shape[0]
        num_views = x.shape[1]
        x = rearrange(x, 'b v c h w -> (b v) c h w')
        z = self.vae.encode(x).latent_dist.sample() * self.vae.config.scaling_factor
        # Duplicate caption_enc for all views
        if caption_enc.shape[0] == 1 and B_original > 1:
            caption_enc = repeat(caption_enc, '1 n c -> b n c', b=B_original)
        caption_enc = repeat(caption_enc, 'b n c -> (b v) n c', v=num_views)

        # Step 3: ControlNet processing (optional)
        down_block_res_samples = None
        mid_block_res_sample = None

        if self.use_depth_control and depth_3dgs is not None and depth_pointcloud is not None:
            # ControlNet processes depth maps + render_pc (5-channel input)
            # Only apply ControlNet to input view (view 0)

            # Handle shape: [B, 1, H, W] expected
            if len(depth_3dgs.shape) == 5:
                depth_3dgs_input = depth_3dgs[:, 0]
                depth_pointcloud_input = depth_pointcloud[:, 0]
            elif len(depth_3dgs.shape) == 4:
                depth_3dgs_input = depth_3dgs
                depth_pointcloud_input = depth_pointcloud
            else:
                raise ValueError(f"Unexpected depth shape: {depth_3dgs.shape}")

            # render_pc for ControlNet: [B, 3, H, W]
            if render_pc is not None:
                render_pc_input = render_pc
            else:
                # If no render_pc, use zeros (ControlNet still needs 5 channels)
                render_pc_input = torch.zeros(
                    depth_3dgs_input.shape[0], 3,
                    depth_3dgs_input.shape[2], depth_3dgs_input.shape[3],
                    device=depth_3dgs_input.device, dtype=depth_3dgs_input.dtype
                )

            # Resize control signals to image resolution
            _, _, h_img, w_img = x.shape
            depth_3dgs_resized = torch.nn.functional.interpolate(
                depth_3dgs_input, size=(h_img, w_img),
                mode='bilinear', align_corners=False,
            )
            depth_pointcloud_resized = torch.nn.functional.interpolate(
                depth_pointcloud_input, size=(h_img, w_img),
                mode='bilinear', align_corners=False,
            )
            render_pc_resized = torch.nn.functional.interpolate(
                render_pc_input, size=(h_img, w_img),
                mode='bilinear', align_corners=False,
            )

            # Extract input view latents from flattened z
            B = z.shape[0] // num_views
            z_bv = rearrange(z, '(b v) c h w -> b v c h w', b=B, v=num_views)
            z_input_views = z_bv[:, 0]  # [B, 4, h, w]

            caption_enc_bv = rearrange(caption_enc, '(b v) n c -> b v n c', b=B, v=num_views)
            caption_enc_input_views = caption_enc_bv[:, 0]  # [B, n, c]

            # Run ControlNet (5-channel: depth_3dgs + depth_pc + render_pc)
            down_block_res_samples, mid_block_res_sample = self.depth_controlnet(
                sample=z_input_views,
                timestep=self.timesteps,
                encoder_hidden_states=caption_enc_input_views,
                depth_3dgs=depth_3dgs_resized,
                depth_pointcloud=depth_pointcloud_resized,
                render_pc=render_pc_resized,
            )

            # Expand ControlNet features to all views
            # UNet expects: [b0v0, b0v1, b1v0, b1v1, ...]
            # ControlNet outputs: [b0, b1, ...] (input views only)
            # Need: input view uses ControlNet features, other views get zeros
            if num_views > 1:
                down_block_res_samples_expanded = []
                for d in down_block_res_samples:
                    zeros = torch.zeros_like(d)
                    d_expanded = torch.stack([d, zeros], dim=1)  # [B, 2, C, H, W]
                    d_expanded = rearrange(d_expanded, 'b v c h w -> (b v) c h w')
                    down_block_res_samples_expanded.append(d_expanded)
                down_block_res_samples = down_block_res_samples_expanded

                zeros_mid = torch.zeros_like(mid_block_res_sample)
                mid_expanded = torch.stack([mid_block_res_sample, zeros_mid], dim=1)
                mid_block_res_sample = rearrange(mid_expanded, 'b v c h w -> (b v) c h w')

        unet_input = z

        # Step 4: UNet denoising
        model_pred = self.unet(
            unet_input,
            self.timesteps,
            encoder_hidden_states=caption_enc,
            down_block_additional_residuals=down_block_res_samples,
            mid_block_additional_residual=mid_block_res_sample,
        ).sample

        # Single-step denoising: z_t -> z_0
        z_denoised = self.sched.step(model_pred, self.timesteps, z, return_dict=True).prev_sample

        # Step 5: VAE decoding
        # Pass Encoder skip features to Decoder
        self.vae.decoder.incoming_skip_acts = self.vae.encoder.current_down_blocks
        output_image = (self.vae.decode(z_denoised / self.vae.config.scaling_factor).sample).clamp(-1, 1)
        # Restore original dimensions [B, V, C, H, W]
        output_image = rearrange(output_image, '(b v) c h w -> b v c h w', v=num_views)

        return output_image

    def sample(self, image, width, height, ref_image=None, render_pc=None,
               depth_3dgs=None, depth_pointcloud=None, timesteps=None,
               prompt=None, prompt_tokens=None):
        """
        Single-image inference interface.

        User-friendly inference API that accepts PIL Image inputs and returns
        PIL Image outputs. Handles all preprocessing and postprocessing internally.

        Args:
            image: input image to restore (PIL Image)
            width, height: target processing dimensions
            ref_image: reference image (PIL Image, optional)
            render_pc: point cloud rendered RGB (PIL Image or file path)
            depth_3dgs: 3DGS depth map (PIL Image or file path, optional)
            depth_pointcloud: point cloud depth map (PIL Image or file path, optional)
            timesteps: diffusion timestep (unused)
            prompt: text prompt (string)
            prompt_tokens: pre-tokenized text

        Returns:
            output_pil: restored image (PIL Image), same size as input
        """
        input_width, input_height = image.size
        new_width = image.width - image.width % 8
        new_height = image.height - image.height % 8
        image = image.resize((new_width, new_height), Image.LANCZOS)

        T = transforms.Compose([
            transforms.Resize((height, width), interpolation=Image.LANCZOS),
            transforms.ToTensor(),
            transforms.Normalize([0.5], [0.5]),
        ])

        T_depth = transforms.Compose([
            transforms.Resize((height, width), interpolation=Image.LANCZOS),
            transforms.ToTensor(),
        ])

        # Build view inputs: [input, ref] — only 2 views
        # render_pc does NOT go into views, it goes to ControlNet only
        views = [T(image)]

        if ref_image is not None:
            ref_image = ref_image.resize((new_width, new_height), Image.LANCZOS)
            views.append(T(ref_image))

        x = torch.stack(views, dim=0).unsqueeze(0).cuda()  # [1, V, C, H, W], V=1 or 2

        # Process depth + render_pc for ControlNet (5-channel)
        depth_3dgs_tensor = None
        depth_pointcloud_tensor = None
        render_pc_tensor = None

        if depth_3dgs is not None and depth_pointcloud is not None:
            # Load depth maps preserving 16-bit precision
            if isinstance(depth_3dgs, str):
                depth_3dgs = Image.open(depth_3dgs)
            if isinstance(depth_pointcloud, str):
                depth_pointcloud = Image.open(depth_pointcloud)

            d3_arr = np.array(depth_3dgs.resize((width, height), Image.LANCZOS)).astype(np.float32)
            dp_arr = np.array(depth_pointcloud.resize((width, height), Image.LANCZOS)).astype(np.float32)
            if d3_arr.ndim == 3:
                d3_arr = d3_arr[:, :, 0]
            if dp_arr.ndim == 3:
                dp_arr = dp_arr[:, :, 0]

            depth_3dgs_tensor = torch.from_numpy(d3_arr).unsqueeze(0).unsqueeze(0).cuda()
            depth_pointcloud_tensor = torch.from_numpy(dp_arr).unsqueeze(0).unsqueeze(0).cuda()

            # Normalize depth to [0, 1] range
            depth_3dgs_tensor = (depth_3dgs_tensor - depth_3dgs_tensor.min()) / \
                (depth_3dgs_tensor.max() - depth_3dgs_tensor.min() + 1e-8)
            depth_pointcloud_tensor = (depth_pointcloud_tensor - depth_pointcloud_tensor.min()) / \
                (depth_pointcloud_tensor.max() - depth_pointcloud_tensor.min() + 1e-8)

        # render_pc for ControlNet: [0, 1] range
        if render_pc is not None:
            if isinstance(render_pc, str):
                render_pc = Image.open(render_pc).convert('RGB')
            render_pc_resized = render_pc.resize((width, height), Image.LANCZOS)
            render_pc_tensor = transforms.ToTensor()(render_pc_resized).unsqueeze(0).cuda()  # [1, 3, H, W]

        output_image = self.forward(
            x, depth_3dgs_tensor, depth_pointcloud_tensor, render_pc_tensor,
            timesteps, prompt, prompt_tokens
        )[:, 0]
        output_pil = transforms.ToPILImage()(output_image[0].cpu() * 0.5 + 0.5)
        output_pil = output_pil.resize((input_width, input_height), Image.LANCZOS)

        return output_pil
