"""
Simple Trainer with DepthFix3D (Difix + ControlNet with depth control)

This trainer uses DepthFix3D model which extends Difix with a ControlNet
that takes additional depth control signals:
- depth_3dgs: depth rendered from current 3DGS model
- depth_pointcloud: depth rendered from Pi3X point cloud
- render_pc: RGB rendered from Pi3X point cloud

The point cloud is built once at initialization using Pi3X, then rendered
to novel views dynamically during each fix step.
"""

import json
import math
import os
import sys
import time
from dataclasses import dataclass, field
from collections import defaultdict
from typing import Dict, List, Optional, Tuple, Union

import imageio
import nerfview
import numpy as np
import torch
import torch.nn.functional as F
import tqdm
import tyro
import viser
import yaml
import random
import cv2
from PIL import Image
from copy import deepcopy
from datasets.colmap import Dataset, Parser
from datasets.traj import (
    generate_interpolated_path,
    generate_ellipse_path_z,
    generate_spiral_path,
)
from torch import Tensor
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.tensorboard import SummaryWriter
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from fused_ssim import fused_ssim
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
from typing_extensions import Literal, assert_never
from utils import AppearanceOptModule, CameraOptModule, knn, rgb_to_sh, set_random_seed
from lib_bilagrid import (
    BilateralGrid,
    slice,
    color_correct,
    total_variation_loss,
)

from gsplat.compression import PngCompression
from gsplat.distributed import cli
from gsplat.rendering import rasterization
from gsplat.strategy import DefaultStrategy, MCMCStrategy
from gsplat.optimizers import SelectiveAdam

from examples.utils import CameraPoseInterpolator

# Add Pi3 and Difix3D paths
sys.path.insert(0, "/moganshan/afs_a/fuyi/code/depthfix3d/Pi3")
sys.path.insert(0, "/moganshan/afs_a/fuyi/code/Difix3D/src")


@dataclass
class Config:
    # Disable viewer
    disable_viewer: bool = True
    # Path to the .pt files. If provide, it will skip training and run evaluation only.
    ckpt: Optional[List[str]] = None
    # Name of compression strategy to use
    compression: Optional[Literal["png"]] = None
    # Render trajectory path
    render_traj_path: str = "interp"

    # Path to the Mip-NeRF 360 dataset
    data_dir: str = "data/360_v2/garden"
    # Downsample factor for the dataset
    data_factor: int = 4
    # Directory to save results
    result_dir: str = "results/garden"
    # Every N images there is a test image
    test_every: int = 8
    # Random crop size for training (experimental)
    patch_size: Optional[int] = None
    # A global scaler that applies to the scene size related parameters
    global_scale: float = 1.0
    # Normalize the world space
    normalize_world_space: bool = True
    # Camera model
    camera_model: Literal["pinhole", "ortho", "fisheye"] = "pinhole"

    # Port for the viewer server
    port: int = 8080

    # Batch size for training. Learning rates are scaled automatically
    batch_size: int = 1
    # A global factor to scale the number of training steps
    steps_scaler: float = 1.0

    # Number of training steps
    max_steps: int = 60_000
    # Steps to evaluate the model
    eval_steps: List[int] = field(default_factory=lambda: [10000, 20000, 30000, 35000, 40000, 45000, 50000, 55000, 60000])
    # Steps to save the model
    save_steps: List[int] = field(default_factory=lambda: [10000, 20000, 30000, 40000, 45000, 50000, 55000, 60000])
    # Steps to fix the artifacts
    fix_steps: List[int] = field(default_factory=lambda: [3000, 6000, 8000, 10000, 12000, 14000, 16000, 18000, 20000, 22000, 24000, 26000, 28000, 30000, 32000, 34000, 36000, 38000, 40000, 42000, 44000, 46000, 48000, 50000, 52000, 54000, 56000, 58000])

    # Steps to fix test views (save only)
    test_fix_steps: List[int] = field(default_factory=lambda: [30000, 60000])

    # DepthFix3D model path
    depthfix3d_ckpt: str = "/moganshan/afs_a/fuyi/code/Difix3D/output_depthfix/controlnet_depthfix3d_20260124_212635/checkpoints/model_27501.pkl"
    # Base Difix model path (difix_ref)
    difix_base_path: str = "/moganshan/afs_a/fuyi/code/Difix3D/model/difix_ref"
    # Pi3X checkpoint path (None = use pretrained from HuggingFace)
    pi3x_ckpt: Optional[str] = None
    # Pi3X confidence threshold for point filtering
    pi3x_conf_threshold: float = 0.1
    # Pi3X edge filtering tolerance
    pi3x_edge_rtol: float = 0.03
    # Pi3X sampling interval for training images
    pi3x_interval: int = 1
    # Point cloud splatting size for rendering (0=single pixel)
    pc_splat_size: int = 1
    # Dilation iterations to fill holes in point cloud rendering
    pc_dilation: int = 2

    # Initialization strategy
    init_type: str = "sfm"
    # Initial number of GSs. Ignored if using sfm
    init_num_pts: int = 100_000
    # Initial extent of GSs as a multiple of the camera extent. Ignored if using sfm
    init_extent: float = 3.0
    # Degree of spherical harmonics
    sh_degree: int = 3
    # Turn on another SH degree every this steps
    sh_degree_interval: int = 1000
    # Initial opacity of GS
    init_opa: float = 0.1
    # Initial scale of GS
    init_scale: float = 1.0
    # Weight for SSIM loss
    ssim_lambda: float = 0.2
    # Weight for iterative 3d update
    novel_data_lambda: float = 0.3

    # Near plane clipping distance
    near_plane: float = 0.01
    # Far plane clipping distance
    far_plane: float = 1e10

    # Strategy for GS densification
    strategy: Union[DefaultStrategy, MCMCStrategy] = field(
        default_factory=DefaultStrategy
    )
    # Use packed mode for rasterization
    packed: bool = False
    # Use sparse gradients for optimization
    sparse_grad: bool = False
    # Use visible adam from Taming 3DGS
    visible_adam: bool = False
    # Anti-aliasing in rasterization
    antialiased: bool = False

    # Use random background for training
    random_bkgd: bool = False

    # Opacity regularization
    opacity_reg: float = 0.0
    # Scale regularization
    scale_reg: float = 0.0

    # Enable camera optimization
    pose_opt: bool = False
    pose_opt_lr: float = 1e-5
    pose_opt_reg: float = 1e-6
    pose_noise: float = 0.0

    # Enable appearance optimization
    app_opt: bool = False
    app_embed_dim: int = 16
    app_opt_lr: float = 1e-3
    app_opt_reg: float = 1e-6

    # Enable bilateral grid
    use_bilateral_grid: bool = False
    bilateral_grid_shape: Tuple[int, int, int] = (16, 16, 8)

    # Enable depth loss
    depth_loss: bool = False
    depth_lambda: float = 1e-2

    # Tensorboard settings
    tb_every: int = 100
    tb_save_image: bool = False

    lpips_net: Literal["vgg", "alex"] = "alex"

    def adjust_steps(self, factor: float):
        self.eval_steps = [int(i * factor) for i in self.eval_steps]
        self.save_steps = [int(i * factor) for i in self.save_steps]
        self.test_fix_steps = [int(i * factor) for i in self.test_fix_steps]
        self.max_steps = int(self.max_steps * factor)
        self.sh_degree_interval = int(self.sh_degree_interval * factor)

        strategy = self.strategy
        if isinstance(strategy, DefaultStrategy):
            strategy.refine_start_iter = int(strategy.refine_start_iter * factor)
            strategy.refine_stop_iter = int(strategy.refine_stop_iter * factor)
            strategy.reset_every = int(strategy.reset_every * factor)
            strategy.refine_every = int(strategy.refine_every * factor)
        elif isinstance(strategy, MCMCStrategy):
            strategy.refine_start_iter = int(strategy.refine_start_iter * factor)
            strategy.refine_stop_iter = int(strategy.refine_stop_iter * factor)
            strategy.refine_every = int(strategy.refine_every * factor)
        else:
            assert_never(strategy)


# =============================================================================
# Point Cloud Rendering Utilities (from render_test_views.py)
# =============================================================================

def estimate_similarity_transform(src_pts, dst_pts):
    """
    Estimate similarity transform (scale, rotation, translation) from src to dst.
    Used to align COLMAP coordinate system to Pi3X coordinate system.
    """
    # Centroids
    src_center = src_pts.mean(axis=0)
    dst_center = dst_pts.mean(axis=0)

    # Center the points
    src_centered = src_pts - src_center
    dst_centered = dst_pts - dst_center

    # Scale
    src_scale = np.sqrt((src_centered**2).sum(axis=1).mean())
    dst_scale = np.sqrt((dst_centered**2).sum(axis=1).mean())
    scale = dst_scale / (src_scale + 1e-8)

    # Rotation using SVD
    H = src_centered.T @ dst_centered
    U, S, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1
        R = Vt.T @ U.T

    # Translation
    t = dst_center - scale * R @ src_center

    return scale, R, t


def transform_pose_colmap_to_pi3x(c2w_colmap, scale, R_sim, t_sim):
    """
    Transform a COLMAP c2w pose to Pi3X coordinate system using similarity transform.
    The similarity transform is: p_pi3x = scale * R_sim @ p_colmap + t_sim
    """
    R_cam = c2w_colmap[:3, :3]
    t_cam = c2w_colmap[:3, 3]

    # Transform camera center
    t_pi3x = scale * R_sim @ t_cam + t_sim

    # Transform camera rotation
    R_pi3x = R_sim @ R_cam

    c2w_pi3x = np.eye(4, dtype=np.float32)
    c2w_pi3x[:3, :3] = R_pi3x
    c2w_pi3x[:3, 3] = t_pi3x

    return c2w_pi3x


def render_point_cloud_to_depth_cuda(points, colors, w2c, K, H, W, device='cuda', splat_size=0):
    """
    Render point cloud to depth map and color map using PyTorch (GPU accelerated).
    """
    if not torch.is_tensor(points):
        points = torch.from_numpy(points).float().to(device)
    if not torch.is_tensor(colors):
        colors = torch.from_numpy(colors).float().to(device)
    if not torch.is_tensor(w2c):
        w2c = torch.from_numpy(w2c).float().to(device)
    if not torch.is_tensor(K):
        K = torch.from_numpy(K).float().to(device)

    # Transform to camera coordinates
    points_h = torch.cat([points, torch.ones(points.shape[0], 1, device=device)], dim=1)
    points_cam = (w2c @ points_h.T).T[:, :3]

    # Filter points behind camera
    valid_mask = points_cam[:, 2] > 0.01
    points_cam = points_cam[valid_mask]
    colors_valid = colors[valid_mask]

    if len(points_cam) == 0:
        return np.zeros((H, W)), np.zeros((H, W, 3))

    # Project to image plane
    points_2d = (K @ points_cam.T).T
    points_2d = points_2d[:, :2] / points_2d[:, 2:3]

    # Get pixel coordinates
    u = torch.round(points_2d[:, 0]).long()
    v = torch.round(points_2d[:, 1]).long()
    z = points_cam[:, 2]

    # Filter points outside image
    margin = splat_size
    valid = (u >= margin) & (u < W - margin) & (v >= margin) & (v < H - margin)
    u, v, z = u[valid], v[valid], z[valid]
    colors_valid = colors_valid[valid]

    if len(u) == 0:
        return np.zeros((H, W)), np.zeros((H, W, 3))

    # Sort by depth (far to near)
    sort_idx = torch.argsort(-z)
    u, v, z = u[sort_idx], v[sort_idx], z[sort_idx]
    colors_valid = colors_valid[sort_idx]

    # Create maps
    depth_map = torch.zeros((H, W), device=device)
    color_map = torch.zeros((H, W, 3), device=device)

    if splat_size == 0:
        depth_map[v, u] = z
        color_map[v, u] = colors_valid
    else:
        for dy in range(-splat_size, splat_size + 1):
            for dx in range(-splat_size, splat_size + 1):
                if dx*dx + dy*dy <= splat_size*splat_size:
                    depth_map[v + dy, u + dx] = z
                    color_map[v + dy, u + dx] = colors_valid

    return depth_map.cpu().numpy(), color_map.cpu().numpy()


def fill_holes_with_dilation(depth_map, color_map, kernel_size=3, iterations=1):
    """Fill holes in depth and color maps using morphological dilation."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))

    filled_depth = depth_map.copy()
    for _ in range(iterations):
        dilated = cv2.dilate(filled_depth, kernel)
        mask = filled_depth == 0
        filled_depth[mask] = dilated[mask]

    filled_color = color_map.copy()
    for _ in range(iterations):
        for c in range(3):
            dilated = cv2.dilate(filled_color[:, :, c], kernel)
            mask = (filled_color[:, :, c] == 0) & (color_map.sum(axis=2) == 0)
            filled_color[:, :, c][mask] = dilated[mask]

    return filled_depth, filled_color


# =============================================================================
# Splat Creation
# =============================================================================

def create_splats_with_optimizers(
    parser: Parser,
    init_type: str = "sfm",
    init_num_pts: int = 100_000,
    init_extent: float = 3.0,
    init_opacity: float = 0.1,
    init_scale: float = 1.0,
    scene_scale: float = 1.0,
    sh_degree: int = 3,
    sparse_grad: bool = False,
    visible_adam: bool = False,
    batch_size: int = 1,
    feature_dim: Optional[int] = None,
    device: str = "cuda",
    world_rank: int = 0,
    world_size: int = 1,
) -> Tuple[torch.nn.ParameterDict, Dict[str, torch.optim.Optimizer]]:
    if init_type == "sfm":
        points = torch.from_numpy(parser.points).float()
        rgbs = torch.from_numpy(parser.points_rgb / 255.0).float()
    elif init_type == "random":
        points = init_extent * scene_scale * (torch.rand((init_num_pts, 3)) * 2 - 1)
        rgbs = torch.rand((init_num_pts, 3))
    else:
        raise ValueError("Please specify a correct init_type: sfm or random")

    dist2_avg = (knn(points, 4)[:, 1:] ** 2).mean(dim=-1)
    dist_avg = torch.sqrt(dist2_avg)
    scales = torch.log(dist_avg * init_scale).unsqueeze(-1).repeat(1, 3)

    points = points[world_rank::world_size]
    rgbs = rgbs[world_rank::world_size]
    scales = scales[world_rank::world_size]

    N = points.shape[0]
    quats = torch.rand((N, 4))
    opacities = torch.logit(torch.full((N,), init_opacity))

    params = [
        ("means", torch.nn.Parameter(points), 1.6e-4 / 10 * scene_scale),
        ("scales", torch.nn.Parameter(scales), 5e-3 / 5),
        ("quats", torch.nn.Parameter(quats), 1e-3 / 5),
        ("opacities", torch.nn.Parameter(opacities), 5e-2 / 5),
    ]

    if feature_dim is None:
        colors = torch.zeros((N, (sh_degree + 1) ** 2, 3))
        colors[:, 0, :] = rgb_to_sh(rgbs)
        params.append(("sh0", torch.nn.Parameter(colors[:, :1, :]), 2.5e-3 / 50))
        params.append(("shN", torch.nn.Parameter(colors[:, 1:, :]), 2.5e-3 / 20 / 50))
    else:
        features = torch.rand(N, feature_dim)
        params.append(("features", torch.nn.Parameter(features), 2.5e-3))
        colors = torch.logit(rgbs)
        params.append(("colors", torch.nn.Parameter(colors), 2.5e-3))

    splats = torch.nn.ParameterDict({n: v for n, v, _ in params}).to(device)
    BS = batch_size * world_size

    if sparse_grad:
        optimizer_class = torch.optim.SparseAdam
    elif visible_adam:
        optimizer_class = SelectiveAdam
    else:
        optimizer_class = torch.optim.Adam

    optimizers = {
        name: optimizer_class(
            [{"params": splats[name], "lr": lr * math.sqrt(BS), "name": name}],
            eps=1e-15 / math.sqrt(BS),
            betas=(1 - BS * (1 - 0.9), 1 - BS * (1 - 0.999)),
        )
        for name, _, lr in params
    }
    return splats, optimizers


class Runner:
    """Engine for training and testing with DepthFix3D."""

    def __init__(
        self, local_rank: int, world_rank: int, world_size: int, cfg: Config
    ) -> None:
        set_random_seed(42 + world_rank)

        self.cfg = cfg
        self.world_rank = world_rank
        self.world_size = world_size
        self.local_rank = local_rank
        self.device = f"cuda:{local_rank}"

        # Where to dump results
        os.makedirs(cfg.result_dir, exist_ok=True)

        # Setup output directories
        self.ckpt_dir = f"{cfg.result_dir}/ckpts"
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.stats_dir = f"{cfg.result_dir}/stats"
        os.makedirs(self.stats_dir, exist_ok=True)
        self.render_dir = f"{cfg.result_dir}/renders"
        os.makedirs(self.render_dir, exist_ok=True)

        # Tensorboard
        self.writer = SummaryWriter(log_dir=f"{cfg.result_dir}/tb")

        # Load data
        self.parser = Parser(
            data_dir=cfg.data_dir,
            factor=cfg.data_factor,
            normalize=cfg.normalize_world_space,
            test_every=cfg.test_every,
        )
        self.trainset = Dataset(
            self.parser,
            split="train",
            patch_size=cfg.patch_size,
            load_depths=cfg.depth_loss,
        )
        self.valset = Dataset(self.parser, split="val")
        self.scene_scale = self.parser.scene_scale * 1.1 * cfg.global_scale
        print("Scene scale:", self.scene_scale)

        # Model
        feature_dim = 32 if cfg.app_opt else None
        self.splats, self.optimizers = create_splats_with_optimizers(
            self.parser,
            init_type=cfg.init_type,
            init_num_pts=cfg.init_num_pts,
            init_extent=cfg.init_extent,
            init_opacity=cfg.init_opa,
            init_scale=cfg.init_scale,
            scene_scale=self.scene_scale,
            sh_degree=cfg.sh_degree,
            sparse_grad=cfg.sparse_grad,
            visible_adam=cfg.visible_adam,
            batch_size=cfg.batch_size,
            feature_dim=feature_dim,
            device=self.device,
            world_rank=world_rank,
            world_size=world_size,
        )
        print("Model initialized. Number of GS:", len(self.splats["means"]))

        # Densification Strategy
        self.cfg.strategy.check_sanity(self.splats, self.optimizers)

        if isinstance(self.cfg.strategy, DefaultStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state(
                scene_scale=self.scene_scale
            )
        elif isinstance(self.cfg.strategy, MCMCStrategy):
            self.strategy_state = self.cfg.strategy.initialize_state()
        else:
            assert_never(self.cfg.strategy)

        # Compression Strategy
        self.compression_method = None
        if cfg.compression is not None:
            if cfg.compression == "png":
                self.compression_method = PngCompression()
            else:
                raise ValueError(f"Unknown compression strategy: {cfg.compression}")

        self.pose_optimizers = []
        if cfg.pose_opt:
            self.pose_adjust = CameraOptModule(len(self.trainset)).to(self.device)
            self.pose_adjust.zero_init()
            self.pose_optimizers = [
                torch.optim.Adam(
                    self.pose_adjust.parameters(),
                    lr=cfg.pose_opt_lr * math.sqrt(cfg.batch_size),
                    weight_decay=cfg.pose_opt_reg,
                )
            ]
            if cfg.pose_noise > 0.0:
                self.pose_adjust.random_init(cfg.pose_noise)

        self.app_optimizers = []
        if cfg.app_opt:
            assert feature_dim is not None
            self.app_module = AppearanceOptModule(
                len(self.trainset), feature_dim, cfg.app_embed_dim, cfg.sh_degree
            ).to(self.device)
            # initialize the last layer to be zero so that the initial output is zero.
            torch.nn.init.zeros_(self.app_module.color_head[-1].weight)
            torch.nn.init.zeros_(self.app_module.color_head[-1].bias)
            self.app_optimizers = [
                torch.optim.Adam(
                    self.app_module.embeds.parameters(),
                    lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size) * 10.0,
                    weight_decay=cfg.app_opt_reg,
                ),
                torch.optim.Adam(
                    self.app_module.color_head.parameters(),
                    lr=cfg.app_opt_lr * math.sqrt(cfg.batch_size),
                ),
            ]
            if self.world_size > 1:
                self.app_module = DDP(self.app_module)

        self.bil_grid_optimizers = []
        if cfg.use_bilateral_grid:
            self.bil_grids = BilateralGrid(
                len(self.trainset),
                grid_X=cfg.bilateral_grid_shape[0],
                grid_Y=cfg.bilateral_grid_shape[1],
                grid_W=cfg.bilateral_grid_shape[2],
            ).to(self.device)
            self.bil_grid_optimizers = [
                torch.optim.Adam(
                    self.bil_grids.parameters(),
                    lr=2e-3 * math.sqrt(cfg.batch_size),
                    eps=1e-15,
                ),
            ]

        # Losses & Metrics
        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).to(self.device)
        self.psnr = PeakSignalNoiseRatio(data_range=1.0).to(self.device)
        self.lpips = LearnedPerceptualImagePatchSimilarity(
            net_type=cfg.lpips_net, normalize=True
        ).to(self.device)

        # Viewer
        if not cfg.disable_viewer:
            self.server = viser.ViserServer(port=cfg.port, verbose=False)
            self.viewer = nerfview.Viewer(
                server=self.server,
                render_fn=self._viewer_render_fn,
                mode="training",
            )

        # Initialize DepthFix3D model
        self._init_depthfix3d()

        # Initialize Pi3X point cloud
        self._init_pi3x_pointcloud()

        # Initialize pose interpolator for progressive fixing
        self.interpolator = CameraPoseInterpolator()
        self.current_novel_poses = self.parser.camtoworlds[self.trainset.indices]

        # Novel view data storage (using DataLoader like difix3d)
        self.novelloaders = []
        self.novelloaders_iter = []

    def _init_depthfix3d(self):
        """Initialize DepthFix3D model (Difix + ControlNet)."""
        print("=" * 60)
        print("Initializing DepthFix3D model...")
        print("=" * 60)

        from model import Difix

        # Load DepthFix3D model
        # Note: timestep=199 is used for single-step denoising (same as training)
        self.depthfix3d = Difix(
            pretrained_path=self.cfg.difix_base_path,
            use_depth_control=True,
            mv_unet=True,
            timestep=199,  # Must match training timestep
        )

        # Load ControlNet weights from checkpoint
        if os.path.exists(self.cfg.depthfix3d_ckpt):
            print(f"Loading ControlNet weights from: {self.cfg.depthfix3d_ckpt}")
            ckpt = torch.load(self.cfg.depthfix3d_ckpt, map_location="cpu")
            if "state_dict_controlnet" in ckpt:
                self.depthfix3d.depth_controlnet.load_state_dict(ckpt["state_dict_controlnet"])
                print("ControlNet weights loaded successfully!")
            else:
                print("Warning: No ControlNet weights found in checkpoint")
        else:
            print(f"Warning: DepthFix3D checkpoint not found: {self.cfg.depthfix3d_ckpt}")

        self.depthfix3d.set_eval()
        print("DepthFix3D model initialized and set to eval mode")

    def _init_pi3x_pointcloud(self):
        """Initialize Pi3X model and build point cloud from training images."""
        print("=" * 60)
        print("Building Pi3X point cloud from training images...")
        print("=" * 60)

        from pi3.utils.basic import load_multimodal_data
        from pi3.utils.geometry import depth_edge
        from pi3.models.pi3x import Pi3X

        # Load Pi3X model
        if self.cfg.pi3x_ckpt is not None:
            pi3x_model = Pi3X().to(self.device).eval()
            if self.cfg.pi3x_ckpt.endswith('.safetensors'):
                from safetensors.torch import load_file
                weight = load_file(self.cfg.pi3x_ckpt)
            else:
                weight = torch.load(self.cfg.pi3x_ckpt, map_location=self.device, weights_only=False)
            pi3x_model.load_state_dict(weight, strict=False)
        else:
            pi3x_model = Pi3X.from_pretrained("yyfz233/Pi3X").to(self.device).eval()

        # Prepare training image paths and poses
        train_indices = self.trainset.indices
        train_image_names = [self.parser.image_names[i] for i in train_indices]
        train_poses = self.parser.camtoworlds[train_indices]  # c2w matrices

        # Get intrinsics for each training image
        # Parser stores Ks_dict as {camera_id -> K} and camera_ids as list
        train_intrinsics = []
        for idx in train_indices:
            camera_id = self.parser.camera_ids[idx]
            K = self.parser.Ks_dict[camera_id].copy()
            train_intrinsics.append(K)
        train_intrinsics = np.stack(train_intrinsics, axis=0)

        # Prepare conditions for Pi3X
        conditions = dict(
            intrinsics=train_intrinsics,
            poses=train_poses,
            depths=None
        )

        # Load training images
        # Check if using directory-based split (images/train) or flat structure
        train_image_dir = os.path.join(self.cfg.data_dir, "images")
        if self.cfg.data_factor > 1:
            train_image_dir = os.path.join(self.cfg.data_dir, f"images_{self.cfg.data_factor}")

        # If train subdirectory exists, use it
        train_subdir = os.path.join(train_image_dir, "train")
        if os.path.isdir(train_subdir):
            train_image_dir = train_subdir

        imgs, conditions = load_multimodal_data(
            train_image_dir,
            conditions,
            interval=self.cfg.pi3x_interval,
            device=self.device
        )

        # Get processed image size
        _, _, _, H_pi3x, W_pi3x = imgs.shape
        print(f"Pi3X processed image size: {W_pi3x}x{H_pi3x}")

        # Run Pi3X inference
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        with torch.no_grad():
            with torch.amp.autocast('cuda', dtype=dtype):
                res = pi3x_model(imgs=imgs, **conditions)

        # Filter and extract point cloud
        masks = torch.sigmoid(res['conf'][..., 0]) > self.cfg.pi3x_conf_threshold
        if self.cfg.pi3x_edge_rtol > 0:
            non_edge = ~depth_edge(res['local_points'][..., 2], rtol=self.cfg.pi3x_edge_rtol)
            masks = torch.logical_and(masks, non_edge)
        masks = masks[0]

        self.pc_points = res['points'][0][masks].cpu().numpy()  # (M, 3)
        self.pc_colors = imgs[0].permute(0, 2, 3, 1)[masks].cpu().numpy()  # (M, 3)

        # Get Pi3X predicted camera poses for coordinate alignment
        pred_camera_poses = res['camera_poses'][0].cpu().numpy()  # (N, 4, 4)
        print(f"Extracted {len(self.pc_points)} points from Pi3X")

        # Estimate similarity transform from COLMAP to Pi3X coordinate system
        N_used = pred_camera_poses.shape[0]
        colmap_centers = train_poses[::self.cfg.pi3x_interval][:N_used, :3, 3]
        pi3x_centers = pred_camera_poses[:, :3, 3]

        self.pc_scale, self.pc_R, self.pc_t = estimate_similarity_transform(colmap_centers, pi3x_centers)
        print(f"Coordinate transform - Scale: {self.pc_scale:.4f}")

        # Verify transform accuracy
        transformed_centers = self.pc_scale * (colmap_centers @ self.pc_R.T) + self.pc_t
        transform_error = np.linalg.norm(transformed_centers - pi3x_centers, axis=1).mean()
        print(f"Transform verification error: {transform_error:.6f}")

        # Store Pi3X image size for intrinsics scaling
        self.pi3x_H = H_pi3x
        self.pi3x_W = W_pi3x

        # Clean up Pi3X model to free memory
        del pi3x_model, res, imgs
        torch.cuda.empty_cache()

        print("Pi3X point cloud built successfully!")

    def render_pointcloud_to_view(self, c2w: np.ndarray, K: np.ndarray, H: int, W: int):
        """
        Render point cloud to a given camera view.

        Args:
            c2w: camera-to-world matrix [4, 4] in COLMAP/3DGS coordinate system
            K: intrinsic matrix [3, 3]
            H, W: image dimensions

        Returns:
            depth_pc: depth map from point cloud [H, W]
            render_pc: RGB rendering from point cloud [H, W, 3]
        """
        # Transform pose from COLMAP to Pi3X coordinate system
        c2w_pi3x = transform_pose_colmap_to_pi3x(c2w, self.pc_scale, self.pc_R, self.pc_t)
        w2c_pi3x = np.linalg.inv(c2w_pi3x).astype(np.float32)

        # Scale intrinsics to Pi3X image size
        scale_x = self.pi3x_W / W
        scale_y = self.pi3x_H / H
        K_scaled = K.copy()
        K_scaled[0, 0] *= scale_x
        K_scaled[0, 2] *= scale_x
        K_scaled[1, 1] *= scale_y
        K_scaled[1, 2] *= scale_y

        # Render point cloud
        depth_pc, render_pc = render_point_cloud_to_depth_cuda(
            self.pc_points, self.pc_colors, w2c_pi3x, K_scaled,
            self.pi3x_H, self.pi3x_W,
            device=self.device, splat_size=self.cfg.pc_splat_size
        )

        # Fill holes with dilation
        if self.cfg.pc_dilation > 0:
            depth_pc, render_pc = fill_holes_with_dilation(
                depth_pc, render_pc,
                kernel_size=3, iterations=self.cfg.pc_dilation
            )

        # Resize to target resolution
        depth_pc = cv2.resize(depth_pc, (W, H), interpolation=cv2.INTER_LINEAR)
        render_pc = cv2.resize(render_pc, (W, H), interpolation=cv2.INTER_LINEAR)

        return depth_pc, render_pc

    def rasterize_splats(
        self,
        camtoworlds: Tensor,
        Ks: Tensor,
        width: int,
        height: int,
        masks: Optional[Tensor] = None,
        **kwargs,
    ) -> Tuple[Tensor, Tensor, Dict]:
        """Rasterize splats to images."""
        means = self.splats["means"]  # [N, 3]
        quats = self.splats["quats"]  # [N, 4]
        scales = torch.exp(self.splats["scales"])  # [N, 3]
        opacities = torch.sigmoid(self.splats["opacities"])  # [N,]

        image_ids = kwargs.pop("image_ids", None)
        if self.cfg.app_opt:
            colors = self.app_module(
                features=self.splats["features"],
                embed_ids=image_ids,
                dirs=means[None, :, :] - camtoworlds[:, None, :3, 3],
                sh_degree=kwargs.pop("sh_degree", self.cfg.sh_degree),
            )
            colors = colors + self.splats["colors"]
            colors = torch.sigmoid(colors)
        else:
            colors = torch.cat([self.splats["sh0"], self.splats["shN"]], 1)  # [N, K, 3]

        rasterize_mode = "antialiased" if self.cfg.antialiased else "classic"
        render_colors, render_alphas, info = rasterization(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=torch.linalg.inv(camtoworlds),  # [C, 4, 4]
            Ks=Ks,  # [C, 3, 3]
            width=width,
            height=height,
            packed=self.cfg.packed,
            absgrad=(
                self.cfg.strategy.absgrad
                if isinstance(self.cfg.strategy, DefaultStrategy)
                else False
            ),
            sparse_grad=self.cfg.sparse_grad,
            rasterize_mode=rasterize_mode,
            distributed=self.world_size > 1,
            camera_model=self.cfg.camera_model,
            **kwargs,
        )
        if masks is not None:
            render_colors[~masks] = 0
        return render_colors, render_alphas, info

    def find_nearest_ref_image(self, novel_pose: np.ndarray) -> int:
        """Find the nearest training image to a novel pose."""
        train_poses = self.parser.camtoworlds[self.trainset.indices]
        distances = []
        for train_pose in train_poses:
            dist = self.interpolator.compute_pose_distance(train_pose, novel_pose)
            distances.append(dist)
        return self.trainset.indices[np.argmin(distances)]

    @torch.no_grad()
    def fix(self, step: int):
        """
        Fix artifacts using DepthFix3D model.

        This method:
        1. Generates novel view poses (progressive shift toward test views)
        2. Renders 3DGS to novel views (RGB + depth)
        3. Renders point cloud to novel views (RGB + depth)
        4. Uses DepthFix3D to fix artifacts
        5. Stores fixed images for training
        """
        cfg = self.cfg
        device = self.device

        print(f"\n{'='*60}")
        print(f"Fixing artifacts at step {step}")
        print(f"{'='*60}")

        # Generate novel view poses
        if len(cfg.fix_steps) == 1:
            # Single fix: directly use test view poses
            novel_poses = self.parser.camtoworlds[self.valset.indices]
        else:
            # Progressive fix: shift current poses toward test views
            novel_poses = self.interpolator.shift_poses(
                self.current_novel_poses,
                self.parser.camtoworlds[self.valset.indices],
                distance=0.5
            )

        # Update current novel poses for next fix step
        self.current_novel_poses = novel_poses

        # Get image dimensions from first training image
        data = self.trainset[0]
        height, width = data["image"].shape[:2]

        # Process each novel view

        for idx, novel_pose in enumerate(tqdm.tqdm(novel_poses, desc="Fixing views")):
            # Get camera intrinsics (use first camera's intrinsics)
            first_camera_id = list(self.parser.Ks_dict.keys())[0]
            K = self.parser.Ks_dict[first_camera_id].copy()

            # 1. Render 3DGS to novel view
            c2w = torch.from_numpy(novel_pose).float().unsqueeze(0).to(device)
            K_tensor = torch.from_numpy(K).float().unsqueeze(0).to(device)

            renders, alphas, info = self.rasterize_splats(
                camtoworlds=c2w,
                Ks=K_tensor,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB+ED",  # RGB + Expected Depth
            )

            # Extract RGB and depth from 3DGS rendering
            render_3dgs = renders[0, ..., :3]  # [H, W, 3]
            depth_3dgs = renders[0, ..., 3:4]  # [H, W, 1]

            # 2. Render point cloud to novel view
            depth_pc, render_pc = self.render_pointcloud_to_view(
                novel_pose, K, height, width
            )

            # 3. Find nearest reference image
            ref_idx = self.find_nearest_ref_image(novel_pose)
            ref_data = self.trainset[self.trainset.indices.tolist().index(ref_idx)]
            ref_image = ref_data["image"].numpy() / 255.0  # [H, W, 3] numpy, 0-1

            # 4. Prepare inputs for DepthFix3D
            # =================================================================
            # Resolution handling:
            # - 3DGS training resolution: 540 x 960 (original)
            # - DepthFix3D requires: height and width must be multiples of 8
            # - 540 % 8 = 4 != 0, so we need to resize to 544 x 960 (or 536 x 960)
            # - After DepthFix3D, resize back to original 540 x 960
            # =================================================================

            original_height, original_width = height, width

            # Compute model input size (must be multiple of 8)
            model_height = ((height + 7) // 8) * 8  # Round up to nearest multiple of 8
            model_width = ((width + 7) // 8) * 8

            need_resize = (model_height != height) or (model_width != width)

            # Normalize depth maps to [0, 1]
            depth_3dgs_np = depth_3dgs.cpu().numpy()  # [H, W, 1]
            valid_mask_3dgs = depth_3dgs_np > 0
            if valid_mask_3dgs.sum() > 0:
                d_min = depth_3dgs_np[valid_mask_3dgs].min()
                d_max = depth_3dgs_np[valid_mask_3dgs].max()
                depth_3dgs_norm = (depth_3dgs_np - d_min) / (d_max - d_min + 1e-8)
                depth_3dgs_norm[~valid_mask_3dgs] = 0
            else:
                depth_3dgs_norm = depth_3dgs_np

            valid_mask_pc = depth_pc > 0
            if valid_mask_pc.sum() > 0:
                d_min = depth_pc[valid_mask_pc].min()
                d_max = depth_pc[valid_mask_pc].max()
                depth_pc_norm = (depth_pc - d_min) / (d_max - d_min + 1e-8)
                depth_pc_norm[~valid_mask_pc] = 0
            else:
                depth_pc_norm = depth_pc

            # Prepare numpy arrays for potential resize
            input_img = render_3dgs.cpu().numpy()  # [H, W, 3], 0-1

            # Save current novel render/depth outputs
            pred_path = f"{self.render_dir}/novel/{step}/Pred/{idx:04d}.png"
            os.makedirs(os.path.dirname(pred_path), exist_ok=True)
            imageio.imwrite(pred_path, (np.clip(input_img, 0, 1) * 255).astype(np.uint8))

            render_pc_path = f"{self.render_dir}/novel/{step}/RenderPC/{idx:04d}.png"
            os.makedirs(os.path.dirname(render_pc_path), exist_ok=True)
            imageio.imwrite(
                render_pc_path, (np.clip(render_pc, 0, 1) * 255).astype(np.uint8)
            )

            depth_3dgs_path = f"{self.render_dir}/novel/{step}/Depth3DGS/{idx:04d}.png"
            os.makedirs(os.path.dirname(depth_3dgs_path), exist_ok=True)
            depth_3dgs_vis = cv2.applyColorMap(
                (depth_3dgs_norm.squeeze() * 255).astype(np.uint8),
                cv2.COLORMAP_TURBO,
            )
            cv2.imwrite(depth_3dgs_path, depth_3dgs_vis)

            depth_pc_path = f"{self.render_dir}/novel/{step}/DepthPC/{idx:04d}.png"
            os.makedirs(os.path.dirname(depth_pc_path), exist_ok=True)
            depth_pc_vis = cv2.applyColorMap(
                (depth_pc_norm * 255).astype(np.uint8),
                cv2.COLORMAP_TURBO,
            )
            cv2.imwrite(depth_pc_path, depth_pc_vis)

            # Resize to model input size if needed
            if need_resize:
                input_img_resized = cv2.resize(input_img, (model_width, model_height), interpolation=cv2.INTER_LANCZOS4)
                ref_image_resized = cv2.resize(ref_image, (model_width, model_height), interpolation=cv2.INTER_LANCZOS4)
                depth_3dgs_resized = cv2.resize(depth_3dgs_norm.squeeze(), (model_width, model_height), interpolation=cv2.INTER_LINEAR)
                depth_pc_resized = cv2.resize(depth_pc_norm, (model_width, model_height), interpolation=cv2.INTER_LINEAR)
                render_pc_resized = cv2.resize(render_pc, (model_width, model_height), interpolation=cv2.INTER_LANCZOS4)
            else:
                input_img_resized = input_img
                ref_image_resized = ref_image
                depth_3dgs_resized = depth_3dgs_norm.squeeze()
                depth_pc_resized = depth_pc_norm
                render_pc_resized = render_pc

            # Prepare tensors for DepthFix3D
            # Input image: [B, V, C, H, W] where V=2 (input + ref)
            input_tensor = torch.from_numpy(input_img_resized).permute(2, 0, 1).float()  # [3, H, W]
            input_tensor = input_tensor * 2 - 1  # Normalize to [-1, 1]

            ref_tensor = torch.from_numpy(ref_image_resized).permute(2, 0, 1).float()  # [3, H, W]
            ref_tensor = ref_tensor * 2 - 1  # Normalize to [-1, 1]

            # Stack input and ref: [V=2, C, H, W]
            x = torch.stack([input_tensor, ref_tensor], dim=0).unsqueeze(0).to(device)  # [1, 2, 3, H, W]

            # Depth tensors: [B, 1, H, W]
            depth_3dgs_tensor = torch.from_numpy(depth_3dgs_resized).float().unsqueeze(0).unsqueeze(0).to(device)
            depth_pc_tensor = torch.from_numpy(depth_pc_resized).float().unsqueeze(0).unsqueeze(0).to(device)

            # Render PC tensor: [B, 3, H, W]
            render_pc_tensor = torch.from_numpy(render_pc_resized).permute(2, 0, 1).float().unsqueeze(0).to(device)

            # 5. Run DepthFix3D
            with torch.no_grad():
                output = self.depthfix3d.forward(
                    x=x,
                    depth_3dgs=depth_3dgs_tensor,
                    depth_pointcloud=depth_pc_tensor,
                    render_pc=render_pc_tensor,
                    prompt="remove degradation",
                )

            # Extract fixed image (only input view, not ref)
            fixed_img = output[0, 0]  # [3, H, W], range [-1, 1]
            fixed_img = (fixed_img.clamp(-1, 1) + 1) / 2  # Convert to [0, 1]
            fixed_img = fixed_img.permute(1, 2, 0).cpu().numpy()  # [H, W, 3]

            # Resize back to original resolution if needed
            if need_resize:
                fixed_img = cv2.resize(fixed_img, (original_width, original_height), interpolation=cv2.INTER_LANCZOS4)

            # 6. Store fixed image info (for reference, actual data loaded via DataLoader)
            # Note: We no longer use self.novel_data dict, using DataLoader instead

            # Save fixed image to disk
            fixed_img_path = f"{self.render_dir}/novel/{step}/Fixed/{idx:04d}.png"
            os.makedirs(os.path.dirname(fixed_img_path), exist_ok=True)
            imageio.imwrite(fixed_img_path, (fixed_img * 255).astype(np.uint8))

            # Save alpha mask to disk
            alpha_mask = alphas[0].cpu().numpy()  # [H, W, 1]
            alpha_mask_path = f"{self.render_dir}/novel/{step}/Alpha/{idx:04d}.png"
            os.makedirs(os.path.dirname(alpha_mask_path), exist_ok=True)
            alpha_mask_uint8 = (alpha_mask.squeeze() * 255).astype(np.uint8)
            Image.fromarray(alpha_mask_uint8, mode='L').save(alpha_mask_path)


        # Build Dataset and DataLoader for novel views (like difix3d)
        print(f"Building DataLoader for {len(novel_poses)} fixed views...")
        parser = deepcopy(self.parser)
        parser.test_every = 0
        parser.use_split_dirs = False  # Disable directory-based split for novel dataset
        parser.image_paths = [f"{self.render_dir}/novel/{step}/Fixed/{i:04d}.png" for i in range(len(novel_poses))]
        parser.image_names = [os.path.basename(p) for p in parser.image_paths]
        parser.alpha_mask_paths = [f"{self.render_dir}/novel/{step}/Alpha/{i:04d}.png" for i in range(len(novel_poses))]
        parser.camtoworlds = novel_poses
        parser.camera_ids = [parser.camera_ids[0]] * len(novel_poses)

        dataset = Dataset(parser, split="train")
        dataloader = torch.utils.data.DataLoader(
            dataset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        self.novelloaders.append(dataloader)
        self.novelloaders_iter.append(iter(dataloader))

        print(f"Fixed {len(novel_poses)} views, saved to {self.render_dir}/novel/{step}")
        print(f"Novel DataLoaders: {len(self.novelloaders)}")

    @torch.no_grad()
    def fix_test_only(self, step: int):
        """
        Fix test-set views using DepthFix3D and save results only.
        This does NOT feed results back into 3DGS training.
        """
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank

        # Only run once in multi-GPU distributed setting
        if world_rank != 0:
            return

        print(f"\n{'='*60}")
        print(f"Fixing test views at step {step} (save-only)")
        print(f"{'='*60}")

        valloader = torch.utils.data.DataLoader(
            self.valset, batch_size=1, shuffle=False, num_workers=1
        )

        metrics = defaultdict(list)

        for i, data in enumerate(tqdm.tqdm(valloader, desc="Fixing test views")):
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            masks = data["mask"].to(device) if "mask" in data else None
            height, width = pixels.shape[1:3]

            renders, alphas, _ = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                masks=masks,
                render_mode="RGB+ED",
            )

            render_3dgs = renders[0, ..., :3]
            depth_3dgs = renders[0, ..., 3:4]

            novel_pose = camtoworlds.squeeze(0).cpu().numpy()
            K = Ks.squeeze(0).cpu().numpy()

            depth_pc, render_pc = self.render_pointcloud_to_view(
                novel_pose, K, height, width
            )

            # Nearest train ref (same rule as find_nearest_ref.py)
            ref_idx = self.find_nearest_ref_image(novel_pose)
            if not hasattr(self, "_train_index_to_pos"):
                self._train_index_to_pos = {
                    int(idx): pos for pos, idx in enumerate(self.trainset.indices.tolist())
                }
            ref_pos = self._train_index_to_pos.get(int(ref_idx), 0)
            ref_data = self.trainset[ref_pos]
            ref_image = ref_data["image"].numpy() / 255.0
            if ref_image.shape[0] != height or ref_image.shape[1] != width:
                ref_image = cv2.resize(ref_image, (width, height), interpolation=cv2.INTER_LANCZOS4)

            original_height, original_width = height, width
            model_height = ((height + 7) // 8) * 8
            model_width = ((width + 7) // 8) * 8
            need_resize = (model_height != height) or (model_width != width)

            depth_3dgs_np = depth_3dgs.cpu().numpy()
            valid_mask_3dgs = depth_3dgs_np > 0
            if valid_mask_3dgs.sum() > 0:
                d_min = depth_3dgs_np[valid_mask_3dgs].min()
                d_max = depth_3dgs_np[valid_mask_3dgs].max()
                depth_3dgs_norm = (depth_3dgs_np - d_min) / (d_max - d_min + 1e-8)
                depth_3dgs_norm[~valid_mask_3dgs] = 0
            else:
                depth_3dgs_norm = depth_3dgs_np

            valid_mask_pc = depth_pc > 0
            if valid_mask_pc.sum() > 0:
                d_min = depth_pc[valid_mask_pc].min()
                d_max = depth_pc[valid_mask_pc].max()
                depth_pc_norm = (depth_pc - d_min) / (d_max - d_min + 1e-8)
                depth_pc_norm[~valid_mask_pc] = 0
            else:
                depth_pc_norm = depth_pc

            input_img = render_3dgs.cpu().numpy()

            if need_resize:
                input_img_resized = cv2.resize(input_img, (model_width, model_height), interpolation=cv2.INTER_LANCZOS4)
                ref_image_resized = cv2.resize(ref_image, (model_width, model_height), interpolation=cv2.INTER_LANCZOS4)
                depth_3dgs_resized = cv2.resize(depth_3dgs_norm.squeeze(), (model_width, model_height), interpolation=cv2.INTER_LINEAR)
                depth_pc_resized = cv2.resize(depth_pc_norm, (model_width, model_height), interpolation=cv2.INTER_LINEAR)
                render_pc_resized = cv2.resize(render_pc, (model_width, model_height), interpolation=cv2.INTER_LANCZOS4)
            else:
                input_img_resized = input_img
                ref_image_resized = ref_image
                depth_3dgs_resized = depth_3dgs_norm.squeeze()
                depth_pc_resized = depth_pc_norm
                render_pc_resized = render_pc

            # DepthFix3D inputs
            input_tensor = torch.from_numpy(input_img_resized).permute(2, 0, 1).float()
            input_tensor = input_tensor * 2 - 1
            ref_tensor = torch.from_numpy(ref_image_resized).permute(2, 0, 1).float()
            ref_tensor = ref_tensor * 2 - 1

            x = torch.stack([input_tensor, ref_tensor], dim=0).unsqueeze(0).to(device)
            depth_3dgs_tensor = torch.from_numpy(depth_3dgs_resized).float().unsqueeze(0).unsqueeze(0).to(device)
            depth_pc_tensor = torch.from_numpy(depth_pc_resized).float().unsqueeze(0).unsqueeze(0).to(device)
            render_pc_tensor = torch.from_numpy(render_pc_resized).permute(2, 0, 1).float().unsqueeze(0).to(device)

            output = self.depthfix3d.forward(
                x=x,
                depth_3dgs=depth_3dgs_tensor,
                depth_pointcloud=depth_pc_tensor,
                render_pc=render_pc_tensor,
                prompt="remove degradation",
            )

            fixed_img = output[0, 0]
            fixed_img = (fixed_img.clamp(-1, 1) + 1) / 2
            fixed_img = fixed_img.permute(1, 2, 0).cpu().numpy()

            if need_resize:
                fixed_img = cv2.resize(fixed_img, (original_width, original_height), interpolation=cv2.INTER_LANCZOS4)

            dataset_idx = int(data["image_id"].item())
            global_idx = int(self.valset.indices[dataset_idx])
            image_name = os.path.basename(self.parser.image_names[global_idx])

            base_dir = f"{self.render_dir}/test_fix/{step}"
            pred_path = f"{base_dir}/Pred/{image_name}"
            fixed_path = f"{base_dir}/Fixed/{image_name}"
            depth_3dgs_path = f"{base_dir}/Depth3DGS/{image_name}"
            depth_pc_path = f"{base_dir}/DepthPC/{image_name}"
            render_pc_path = f"{base_dir}/RenderPC/{image_name}"
            alpha_path = f"{base_dir}/Alpha/{image_name}"
            ref_path = f"{base_dir}/Ref/{image_name}"
            gt_path = f"{base_dir}/GT/{image_name}"

            os.makedirs(os.path.dirname(pred_path), exist_ok=True)
            os.makedirs(os.path.dirname(fixed_path), exist_ok=True)
            os.makedirs(os.path.dirname(depth_3dgs_path), exist_ok=True)
            os.makedirs(os.path.dirname(depth_pc_path), exist_ok=True)
            os.makedirs(os.path.dirname(render_pc_path), exist_ok=True)
            os.makedirs(os.path.dirname(alpha_path), exist_ok=True)
            os.makedirs(os.path.dirname(ref_path), exist_ok=True)
            os.makedirs(os.path.dirname(gt_path), exist_ok=True)

            imageio.imwrite(pred_path, (np.clip(input_img, 0, 1) * 255).astype(np.uint8))
            imageio.imwrite(fixed_path, (fixed_img * 255).astype(np.uint8))
            imageio.imwrite(render_pc_path, (np.clip(render_pc, 0, 1) * 255).astype(np.uint8))
            imageio.imwrite(ref_path, (np.clip(ref_image, 0, 1) * 255).astype(np.uint8))
            imageio.imwrite(gt_path, (pixels.squeeze(0).cpu().numpy() * 255).astype(np.uint8))

            depth_3dgs_vis = cv2.applyColorMap(
                (depth_3dgs_norm.squeeze() * 255).astype(np.uint8),
                cv2.COLORMAP_TURBO,
            )
            cv2.imwrite(depth_3dgs_path, depth_3dgs_vis)

            depth_pc_vis = cv2.applyColorMap(
                (depth_pc_norm * 255).astype(np.uint8),
                cv2.COLORMAP_TURBO,
            )
            cv2.imwrite(depth_pc_path, depth_pc_vis)

            alpha_mask = alphas[0].cpu().numpy()
            alpha_mask_uint8 = (alpha_mask.squeeze() * 255).astype(np.uint8)
            Image.fromarray(alpha_mask_uint8, mode='L').save(alpha_path)

            fixed_img = np.clip(fixed_img, 0.0, 1.0)
            fixed_p = torch.from_numpy(fixed_img).permute(2, 0, 1).unsqueeze(0).to(device)
            pixels_p = pixels.permute(0, 3, 1, 2)
            metrics["psnr"].append(self.psnr(fixed_p, pixels_p))
            metrics["ssim"].append(self.ssim(fixed_p, pixels_p))
            metrics["lpips"].append(self.lpips(fixed_p, pixels_p))

        stats = {k: torch.stack(v).mean().item() for k, v in metrics.items()} if metrics else {}
        stats.update({"num_GS": len(self.splats["means"])})

        with open(f"{self.stats_dir}/test_fix_step{step:04d}.json", "w") as f:
            json.dump(stats, f)

        for k, v in stats.items():
            self.writer.add_scalar(f"test_fix/{k}", v, step)
        self.writer.flush()

        print(
            f"Test-fix done. PSNR: {stats.get('psnr', 0):.3f}, SSIM: {stats.get('ssim', 0):.4f}, "
            f"LPIPS: {stats.get('lpips', 0):.3f}"
        )

    def train(self, step: int = 0):
        """Main training loop."""
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank
        world_size = self.world_size

        # Dump config
        if world_rank == 0:
            with open(f"{cfg.result_dir}/cfg.yml", "w") as f:
                yaml.dump(vars(cfg), f)

        max_steps = cfg.max_steps
        init_step = step

        # Schedulers (like difix3d: only for means, pose_opt, bilateral_grid)
        schedulers = [
            # means has a learning rate schedule, that end at 0.01 of the initial value
            torch.optim.lr_scheduler.ExponentialLR(
                self.optimizers["means"], gamma=0.01 ** (1.0 / max_steps)
            ),
        ]
        if cfg.pose_opt:
            # pose optimization has a learning rate schedule
            schedulers.append(
                torch.optim.lr_scheduler.ExponentialLR(
                    self.pose_optimizers[0], gamma=0.01 ** (1.0 / max_steps)
                )
            )
        if cfg.use_bilateral_grid:
            # bilateral grid has a learning rate schedule. Linear warmup for 1000 steps.
            schedulers.append(
                torch.optim.lr_scheduler.ChainedScheduler(
                    [
                        torch.optim.lr_scheduler.LinearLR(
                            self.bil_grid_optimizers[0],
                            start_factor=0.01,
                            total_iters=1000,
                        ),
                        torch.optim.lr_scheduler.ExponentialLR(
                            self.bil_grid_optimizers[0], gamma=0.01 ** (1.0 / max_steps)
                        ),
                    ]
                )
            )

        trainloader = torch.utils.data.DataLoader(
            self.trainset,
            batch_size=cfg.batch_size,
            shuffle=True,
            num_workers=4,
            persistent_workers=True,
            pin_memory=True,
        )
        trainloader_iter = iter(trainloader)

        # Training loop
        global_tic = time.time()
        pbar = tqdm.tqdm(range(init_step, max_steps))

        for step in pbar:
            if not cfg.disable_viewer:
                while self.viewer.state.status == "paused":
                    time.sleep(0.01)
                self.viewer.lock.acquire()
                tic = time.time()

            # Sample training data (like difix3d: 70% original, 30% novel)
            if len(self.novelloaders) == 0 or random.random() < 0.7:
                try:
                    data = next(trainloader_iter)
                except StopIteration:
                    trainloader_iter = iter(trainloader)
                    data = next(trainloader_iter)
                is_novel_data = False
            else:
                try:
                    data = next(self.novelloaders_iter[-1])
                except StopIteration:
                    self.novelloaders_iter[-1] = iter(self.novelloaders[-1])
                    data = next(self.novelloaders_iter[-1])
                is_novel_data = True

            camtoworlds = camtoworlds_gt = data["camtoworld"].to(device)  # [B, 4, 4]
            Ks = data["K"].to(device)  # [B, 3, 3]
            pixels = data["image"].to(device) / 255.0  # [B, H, W, 3]
            num_train_rays_per_step = (
                pixels.shape[0] * pixels.shape[1] * pixels.shape[2]
            )
            image_ids = data["image_id"].to(device)
            masks = data["mask"].to(device) if "mask" in data else None  # [B, H, W]
            alpha_masks = data["alpha_mask"].to(device) if "alpha_mask" in data else None  # [B, H, W, 1]

            height, width = pixels.shape[1:3]

            if cfg.depth_loss:
                points = data["points"].to(device)  # [B, M, 2]
                depths_gt = data["depths"].to(device)  # [B, M]

            # Apply pose adjustment if enabled
            if cfg.pose_opt:
                camtoworlds = self.pose_adjust(camtoworlds, image_ids)

            # sh schedule
            sh_degree_to_use = min(step // cfg.sh_degree_interval, cfg.sh_degree)

            # Forward pass
            if cfg.random_bkgd:
                bkgd = torch.rand(1, 3, device=device)
            else:
                bkgd = None

            renders, alphas, info = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree_to_use,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                image_ids=image_ids,
                render_mode="RGB+ED" if cfg.depth_loss else "RGB",
                masks=masks,
            )

            if renders.shape[-1] == 4:
                colors, depths = renders[..., :3], renders[..., 3:4]
            else:
                colors, depths = renders, None

            if cfg.use_bilateral_grid:
                grid_y, grid_x = torch.meshgrid(
                    (torch.arange(height, device=self.device) + 0.5) / height,
                    (torch.arange(width, device=self.device) + 0.5) / width,
                    indexing="ij",
                )
                grid_xy = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
                colors = slice(self.bil_grids, grid_xy, colors, image_ids)["rgb"]

            if cfg.random_bkgd:
                colors = colors + bkgd * (1.0 - alphas)

            # Apply alpha mask for novel data (like difix3d)
            if is_novel_data and alpha_masks is not None:
                colors = colors * (alpha_masks > 0.5).float()
                pixels = pixels * (alpha_masks > 0.5).float()

            # step_pre_backward (like difix3d)
            self.cfg.strategy.step_pre_backward(
                params=self.splats,
                optimizers=self.optimizers,
                state=self.strategy_state,
                step=step,
                info=info,
            )

            # Loss computation
            l1loss = F.l1_loss(colors, pixels)
            ssimloss = 1.0 - fused_ssim(
                colors.permute(0, 3, 1, 2), pixels.permute(0, 3, 1, 2), padding="valid"
            )
            loss = l1loss * (1.0 - cfg.ssim_lambda) + ssimloss * cfg.ssim_lambda

            # Depth loss in disparity space (like difix3d)
            if cfg.depth_loss and depths is not None and not is_novel_data:
                # Query depths from rendered depth map
                points_query = torch.stack(
                    [
                        points[:, :, 0] / (width - 1) * 2 - 1,
                        points[:, :, 1] / (height - 1) * 2 - 1,
                    ],
                    dim=-1,
                )  # normalize to [-1, 1]
                grid = points_query.unsqueeze(2)  # [B, M, 1, 2]
                depths_rendered = F.grid_sample(
                    depths.permute(0, 3, 1, 2), grid, align_corners=True
                )  # [B, 1, M, 1]
                depths_rendered = depths_rendered.squeeze(3).squeeze(1)  # [B, M]
                # calculate loss in disparity space (like difix3d)
                disp = torch.where(depths_rendered > 0.0, 1.0 / depths_rendered, torch.zeros_like(depths_rendered))
                disp_gt = 1.0 / depths_gt  # [B, M]
                depthloss = F.l1_loss(disp, disp_gt) * self.scene_scale
                loss += depthloss * cfg.depth_lambda

            if cfg.use_bilateral_grid:
                tvloss = 10 * total_variation_loss(self.bil_grids.grids)
                loss += tvloss

            # Regularizations
            if cfg.opacity_reg > 0.0:
                loss = (
                    loss
                    + cfg.opacity_reg
                    * torch.abs(torch.sigmoid(self.splats["opacities"])).mean()
                )
            if cfg.scale_reg > 0.0:
                loss = (
                    loss
                    + cfg.scale_reg * torch.abs(torch.exp(self.splats["scales"])).mean()
                )

            # Apply loss weight based on data source (like difix3d)
            if is_novel_data:
                loss = loss * cfg.novel_data_lambda
            else:
                loss = loss * 1.5

            # Backward pass
            loss.backward()

            desc = f"loss={loss.item():.3f}| " f"sh degree={sh_degree_to_use}| "
            if cfg.depth_loss and not is_novel_data:
                desc += f"depth loss={depthloss.item():.6f}| "
            if cfg.pose_opt and cfg.pose_noise > 0:
                pose_err = F.l1_loss(camtoworlds_gt, camtoworlds)
                desc += f"pose err={pose_err.item():.6f}| "
            pbar.set_description(desc)

            # Tensorboard logging (like difix3d)
            if world_rank == 0 and cfg.tb_every > 0 and step % cfg.tb_every == 0:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                self.writer.add_scalar("train/loss", loss.item(), step)
                self.writer.add_scalar("train/l1loss", l1loss.item(), step)
                self.writer.add_scalar("train/ssimloss", ssimloss.item(), step)
                self.writer.add_scalar("train/num_GS", len(self.splats["means"]), step)
                self.writer.add_scalar("train/mem", mem, step)
                if cfg.depth_loss and not is_novel_data:
                    self.writer.add_scalar("train/depthloss", depthloss.item(), step)
                if cfg.use_bilateral_grid:
                    self.writer.add_scalar("train/tvloss", tvloss.item(), step)
                if cfg.tb_save_image:
                    canvas = torch.cat([pixels, colors], dim=2).detach().cpu().numpy()
                    canvas = canvas.reshape(-1, *canvas.shape[2:])
                    self.writer.add_image("train/render", canvas, step)
                self.writer.flush()

            # Optimizer step
            for optimizer in self.optimizers.values():
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.pose_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.app_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for optimizer in self.bil_grid_optimizers:
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
            for scheduler in schedulers:
                scheduler.step()

            # Densification
            if isinstance(self.cfg.strategy, DefaultStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    packed=cfg.packed,
                )
            elif isinstance(self.cfg.strategy, MCMCStrategy):
                self.cfg.strategy.step_post_backward(
                    params=self.splats,
                    optimizers=self.optimizers,
                    state=self.strategy_state,
                    step=step,
                    info=info,
                    lr=schedulers[0].get_last_lr()[0],
                )
            else:
                assert_never(self.cfg.strategy)

            # Save checkpoint before updating the model (like difix3d)
            if step in [i - 1 for i in cfg.save_steps] or step == max_steps - 1:
                mem = torch.cuda.max_memory_allocated() / 1024**3
                stats = {
                    "mem": mem,
                    "ellipse_time": time.time() - global_tic,
                    "num_GS": len(self.splats["means"]),
                }
                print("Step: ", step, stats)
                with open(
                    f"{self.stats_dir}/train_step{step:04d}_rank{self.world_rank}.json",
                    "w",
                ) as f:
                    json.dump(stats, f)
                self.save_ckpt(step)

            # Evaluation (like difix3d: step in [i - 1 for i in cfg.eval_steps])
            if step in [i - 1 for i in cfg.eval_steps]:
                self.eval(step)

            # Run fixer (like difix3d: step in [i - 1 for i in cfg.fix_steps])
            if step in [i - 1 for i in cfg.fix_steps]:
                self.fix(step)

            # Run test-set fix (save-only)
            if step in [i - 1 for i in cfg.test_fix_steps]:
                self.fix_test_only(step)

            # Run compression (like difix3d)
            if cfg.compression is not None and step in [i - 1 for i in cfg.eval_steps]:
                self.run_compression(step=step)

            if not cfg.disable_viewer:
                self.viewer.lock.release()
                num_train_steps_per_sec = 1.0 / (time.time() - tic)
                num_train_rays_per_sec = num_train_rays_per_step * num_train_steps_per_sec
                self.viewer.state.num_train_rays_per_sec = num_train_rays_per_sec
                self.viewer.update(step, num_train_rays_per_step)

        # Cleanup (no separate final eval/save - already handled in loop)
        if world_rank == 0:
            self.writer.close()

        total_time = time.time() - global_tic
        print(f"Training complete in {total_time / 60:.2f} minutes")

    @torch.no_grad()
    def eval(self, step: int, stage: str = "val"):
        """Entry for evaluation."""
        print("Running evaluation...")
        cfg = self.cfg
        device = self.device
        world_rank = self.world_rank
        world_size = self.world_size

        valloader = torch.utils.data.DataLoader(
            self.valset, batch_size=1, shuffle=False, num_workers=1
        )
        ellipse_time = 0
        metrics = defaultdict(list)
        for i, data in enumerate(tqdm.tqdm(valloader)):
            camtoworlds = data["camtoworld"].to(device)
            Ks = data["K"].to(device)
            pixels = data["image"].to(device) / 255.0
            masks = data["mask"].to(device) if "mask" in data else None
            height, width = pixels.shape[1:3]

            torch.cuda.synchronize()
            tic = time.time()
            colors, alphas, _ = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                masks=masks,
            )  # [1, H, W, 3]
            torch.cuda.synchronize()
            ellipse_time += time.time() - tic

            colors = torch.clamp(colors, 0.0, 1.0)
            canvas_list = [pixels, colors]

            if world_rank == 0:
                # write images
                pixels_path = f"{self.render_dir}/val/{step}/GT/{i:04d}.png"
                os.makedirs(os.path.dirname(pixels_path), exist_ok=True)
                pixels_canvas = pixels.squeeze(0).cpu().numpy()
                pixels_canvas = (pixels_canvas * 255).astype(np.uint8)
                imageio.imwrite(pixels_path, pixels_canvas)

                colors_path = f"{self.render_dir}/val/{step}/Pred/{i:04d}.png"
                os.makedirs(os.path.dirname(colors_path), exist_ok=True)
                colors_canvas = colors.squeeze(0).cpu().numpy()
                colors_canvas = (colors_canvas * 255).astype(np.uint8)
                imageio.imwrite(colors_path, colors_canvas)

                alphas_path = f"{self.render_dir}/val/{step}/Alpha/{i:04d}.png"
                os.makedirs(os.path.dirname(alphas_path), exist_ok=True)
                alphas_canvas = (alphas < 0.5).squeeze(0).cpu().numpy()
                alphas_canvas = (alphas_canvas * 255).astype(np.uint8)
                Image.fromarray(alphas_canvas.squeeze(), mode='L').save(alphas_path)

                pixels_p = pixels.permute(0, 3, 1, 2)  # [1, 3, H, W]
                colors_p = colors.permute(0, 3, 1, 2)  # [1, 3, H, W]
                metrics["psnr"].append(self.psnr(colors_p, pixels_p))
                metrics["ssim"].append(self.ssim(colors_p, pixels_p))
                metrics["lpips"].append(self.lpips(colors_p, pixels_p))

        if world_rank == 0:
            ellipse_time /= len(valloader)

            stats = {k: torch.stack(v).mean().item() for k, v in metrics.items()}
            stats.update(
                {
                    "ellipse_time": ellipse_time,
                    "num_GS": len(self.splats["means"]),
                }
            )
            print(
                f"PSNR: {stats['psnr']:.3f}, SSIM: {stats['ssim']:.4f}, LPIPS: {stats['lpips']:.3f} "
                f"Time: {stats['ellipse_time']:.3f}s/image "
                f"Number of GS: {stats['num_GS']}"
            )
            # save stats as json
            with open(f"{self.stats_dir}/{stage}_step{step:04d}.json", "w") as f:
                json.dump(stats, f)
            # save stats to tensorboard
            for k, v in stats.items():
                self.writer.add_scalar(f"{stage}/{k}", v, step)
            self.writer.flush()

    def save_ckpt(self, step: int):
        """Save checkpoint (like difix3d format)."""
        cfg = self.cfg
        world_size = self.world_size

        data = {"step": step, "splats": self.splats.state_dict()}
        if cfg.pose_opt:
            if world_size > 1:
                data["pose_adjust"] = self.pose_adjust.module.state_dict()
            else:
                data["pose_adjust"] = self.pose_adjust.state_dict()
        if cfg.app_opt:
            if world_size > 1:
                data["app_module"] = self.app_module.module.state_dict()
            else:
                data["app_module"] = self.app_module.state_dict()

        ckpt_path = f"{self.ckpt_dir}/ckpt_{step}_rank{self.world_rank}.pt"
        torch.save(data, ckpt_path)
        print(f"Checkpoint saved to {ckpt_path}")

    @torch.no_grad()
    def render_traj(self, step: int, camtoworlds_all=None, batch_size=8, tag="novel"):
        """Entry for trajectory rendering."""
        print("Running trajectory rendering...")
        cfg = self.cfg
        device = self.device

        if camtoworlds_all is None:
            camtoworlds_all = self.parser.camtoworlds[5:-5]
            if cfg.render_traj_path == "interp":
                camtoworlds_all = generate_interpolated_path(
                    camtoworlds_all, 1
                )  # [N, 3, 4]
            elif cfg.render_traj_path == "ellipse":
                height = camtoworlds_all[:, 2, 3].mean()
                camtoworlds_all = generate_ellipse_path_z(
                    camtoworlds_all, height=height
                )  # [N, 3, 4]
            elif cfg.render_traj_path == "spiral":
                camtoworlds_all = generate_spiral_path(
                    camtoworlds_all,
                    bounds=self.parser.bounds * self.scene_scale,
                    spiral_scale_r=self.parser.extconf["spiral_radius_scale"],
                )
            else:
                raise ValueError(
                    f"Render trajectory type not supported: {cfg.render_traj_path}"
                )

            camtoworlds_all = np.concatenate(
                [
                    camtoworlds_all,
                    np.repeat(
                        np.array([[[0.0, 0.0, 0.0, 1.0]]]), len(camtoworlds_all), axis=0
                    ),
                ],
                axis=1,
            )  # [N, 4, 4]

        camtoworlds_all = torch.from_numpy(camtoworlds_all).float().to(device)
        K = torch.from_numpy(list(self.parser.Ks_dict.values())[0]).float().to(device)
        width, height = list(self.parser.imsize_dict.values())[0]

        for i in tqdm.trange(0, len(camtoworlds_all), batch_size, desc="Rendering trajectory"):
            camtoworlds = camtoworlds_all[i : i + batch_size]
            Ks = K[None].repeat(camtoworlds.shape[0], 1, 1)

            renders, alphas, _ = self.rasterize_splats(
                camtoworlds=camtoworlds,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=cfg.sh_degree,
                near_plane=cfg.near_plane,
                far_plane=cfg.far_plane,
                render_mode="RGB+ED",
            )  # [B, H, W, 4]

            for j in range(renders.shape[0]):
                colors = torch.clamp(renders[j, ..., 0:3], 0.0, 1.0)  # [H, W, 3]
                depths = renders[j, ..., 3:4]  # [H, W, 1]
                depths = (depths - depths.min()) / (depths.max() - depths.min())

                idx = i + j
                colors_path = f"{self.render_dir}/{tag}/{step}/Pred/{idx:04d}.png"
                os.makedirs(os.path.dirname(colors_path), exist_ok=True)
                colors_canvas = colors.cpu().numpy()
                colors_canvas = (colors_canvas * 255).astype(np.uint8)
                imageio.imwrite(colors_path, colors_canvas)

                alphas_path = f"{self.render_dir}/{tag}/{step}/Alpha/{idx:04d}.png"
                os.makedirs(os.path.dirname(alphas_path), exist_ok=True)
                alphas_canvas = alphas[j].float().cpu().numpy()
                alphas_canvas = (alphas_canvas * 255).astype(np.uint8)
                Image.fromarray(alphas_canvas.squeeze(), mode='L').save(alphas_path)

    @torch.no_grad()
    def run_compression(self, step: int):
        """Entry for running compression."""
        print("Running compression...")
        world_rank = self.world_rank

        compress_dir = f"{self.cfg.result_dir}/compression/rank{world_rank}"
        os.makedirs(compress_dir, exist_ok=True)

        self.compression_method.compress(compress_dir, self.splats)

        # evaluate compression
        splats_c = self.compression_method.decompress(compress_dir)
        for k in splats_c.keys():
            self.splats[k].data = splats_c[k].to(self.device)
        self.eval(step=step, stage="compress")

    def _viewer_render_fn(
        self, camera_state: nerfview.CameraState, img_wh: Tuple[int, int]
    ):
        """Render function for viewer."""
        W, H = img_wh
        c2w = camera_state.c2w
        K = camera_state.get_K(img_wh)
        c2w = torch.from_numpy(c2w).float().to(self.device).unsqueeze(0)
        K = torch.from_numpy(K).float().to(self.device).unsqueeze(0)

        renders, _, _ = self.rasterize_splats(
            camtoworlds=c2w,
            Ks=K,
            width=W,
            height=H,
            sh_degree=self.cfg.sh_degree,
            near_plane=self.cfg.near_plane,
            far_plane=self.cfg.far_plane,
        )
        return renders[0, ..., :3].cpu().numpy()


def main(local_rank: int, world_rank: int, world_size: int, cfg: Config):
    """Main entry point."""
    if world_size > 1 and not cfg.disable_viewer:
        cfg.disable_viewer = True
        if world_rank == 0:
            print("Viewer is disabled in distributed training.")

    runner = Runner(local_rank, world_rank, world_size, cfg)

    if cfg.ckpt is not None:
        # Load checkpoint and resume training (like difix3d)
        ckpts = [
            torch.load(file, map_location=runner.device, weights_only=True)
            for file in cfg.ckpt
        ]
        for k in runner.splats.keys():
            runner.splats[k].data = torch.cat([ckpt["splats"][k] for ckpt in ckpts])
        step = ckpts[0]["step"]
        runner.train(step=step)
    else:
        runner.train()

    if not cfg.disable_viewer:
        print("Viewer running... Ctrl+C to exit.")
        time.sleep(1000000)


if __name__ == "__main__":
    cfg = tyro.cli(Config)

    if cfg.steps_scaler != 1.0:
        cfg.adjust_steps(cfg.steps_scaler)

    cli(main, cfg, verbose=True)
