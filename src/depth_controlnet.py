"""
Depth ControlNet for DepthFix3D
5-channel input:
  - depth_3dgs (1 channel)
  - depth_pc (1 channel)
  - render_pc (3 channels RGB)
"""

import torch
import torch.nn as nn
from diffusers import ControlNetModel
from typing import Tuple


class DepthControlNet(nn.Module):
    """
    Depth ControlNet: processes depth maps and point cloud rendering.

    Input channels (5 total):
      - depth_3dgs: 3DGS rendered depth [B, 1, H, W]
      - depth_pc: point cloud depth [B, 1, H, W]
      - render_pc: point cloud rendered RGB [B, 3, H, W]

    Args:
        unet: UNet model to copy structure from
        controlnet_conditioning_scale: scaling factor for ControlNet outputs
    """

    def __init__(
        self,
        unet=None,
        controlnet_conditioning_scale: float = 1.0,
    ):
        super().__init__()

        self.controlnet_conditioning_scale = controlnet_conditioning_scale

        if unet is not None:
            # Create ControlNet from UNet with 5-channel input
            # depth_3dgs (1) + depth_pc (1) + render_pc_rgb (3) = 5
            self.controlnet = ControlNetModel.from_unet(
                unet=unet,
                conditioning_channels=5,
            )
        else:
            self.controlnet = None

    @classmethod
    def from_unet(cls, unet, controlnet_conditioning_scale=1.0):
        """Create a depth ControlNet from an existing UNet."""
        model = cls(
            unet=unet,
            controlnet_conditioning_scale=controlnet_conditioning_scale
        )
        return model

    def forward(
        self,
        sample: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        depth_3dgs: torch.Tensor,
        depth_pointcloud: torch.Tensor,
        render_pc: torch.Tensor,
        return_dict: bool = False,
    ) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
        """
        Args:
            sample: latent tensor [B, 4, H, W]
            timestep: timestep tensor
            encoder_hidden_states: text embedding [B, seq_len, dim]
            depth_3dgs: 3DGS depth map [B, 1, H, W]
            depth_pointcloud: point cloud depth map [B, 1, H, W]
            render_pc: point cloud rendered RGB [B, 3, H, W]
            return_dict: whether to return dict

        Returns:
            down_block_res_samples: list of down block outputs
            mid_block_res_sample: middle block output
        """
        # Concat: depth_3dgs (1) + depth_pc (1) + render_pc (3) = 5 channels
        cond_input = torch.cat([depth_3dgs, depth_pointcloud, render_pc], dim=1)  # [B, 5, H, W]

        # Run through ControlNet
        down_block_res_samples, mid_block_res_sample = self.controlnet(
            sample=sample,
            timestep=timestep,
            encoder_hidden_states=encoder_hidden_states,
            controlnet_cond=cond_input,
            return_dict=False,
        )

        # Apply conditioning scale
        down_block_res_samples = [
            d * self.controlnet_conditioning_scale for d in down_block_res_samples
        ]
        mid_block_res_sample = mid_block_res_sample * self.controlnet_conditioning_scale

        return down_block_res_samples, mid_block_res_sample

    def set_conditioning_scale(self, scale: float):
        """Dynamically adjust the ControlNet influence strength."""
        self.controlnet_conditioning_scale = scale
