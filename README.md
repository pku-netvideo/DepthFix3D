# DepthFix3D

**Artifact Removal in 3D Reconstructed Images with Depth-Guided ControlNet**

DepthFix3D removes rendering artifacts (floaters, blur, distortion) from 3D Gaussian Splatting (3DGS) reconstructed images. It extends [Difix3D](https://github.com/PeterWang512/Difix3D) with a depth-guided ControlNet that takes 3DGS depth, point cloud depth, and point cloud rendered RGB as additional guidance signals, improving 3D consistency in artifact removal.

<!-- TODO: uncomment when teaser image is ready
![Teaser](assets/teaser.png)
-->

## Architecture

```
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
```

**Key components:**
- **Multi-view UNet** (`mv_unet.py`): cross-view attention between input and reference views
- **Depth ControlNet** (`depth_controlnet.py`): 5-channel input (depth_3dgs + depth_pc + render_pc RGB)
- **VAE with skip connections** (`model.py`): encoder-to-decoder skip connections preserve high-frequency details
- **Single-step denoising**: based on SD-Turbo, only 1 diffusion step at timestep=199

## Installation

```bash
# Clone the repository
git clone https://github.com/<your-org>/DepthFix3D.git
cd DepthFix3D

# Install dependencies
pip install -r requirements.txt
```

**Requirements:** Python >= 3.8, CUDA-enabled GPU, PyTorch >= 2.0

## Model Weights

Download the pretrained checkpoint:

<!-- TODO: replace with actual links -->
| Model | Link | Size |
|-------|------|------|
| DepthFix3D (full) | [HuggingFace](https://huggingface.co/<your-org>/DepthFix3D) | ~3.7 GB |

```bash
# Download from HuggingFace
huggingface-cli download <your-org>/DepthFix3D --local-dir checkpoints/
```

## Usage

### Basic Inference (CLI)

```bash
# Without depth guidance (Difix-style)
python src/inference_depthfix3d.py \
    --input_image assets/example_input.png \
    --ref_image assets/example_ref.png \
    --model_path <path-to-difix-model-dir-or-pkl> \
    --output_dir output

# With depth-guided ControlNet
python src/inference_depthfix3d.py \
    --input_image assets/example_input.png \
    --ref_image assets/example_ref.png \
    --render_pc assets/example_render_pc.png \
    --depth_3dgs assets/example_depth_3dgs.png \
    --depth_pointcloud assets/example_depth_pc.png \
    --model_path <path-to-difix-model-dir> \
    --controlnet_path checkpoints/depthfix3d.pkl \
    --output_dir output

# Batch processing (pass directories instead of single files)
python src/inference_depthfix3d.py \
    --input_image <input-dir> \
    --ref_image <ref-dir> \
    --depth_3dgs <depth-3dgs-dir> \
    --depth_pointcloud <depth-pc-dir> \
    --render_pc <render-pc-dir> \
    --model_path <model-path> \
    --controlnet_path <controlnet-path> \
    --output_dir output \
    --video  # save as mp4
```

### Python API

```python
from src.model import DepthFix3D
from PIL import Image

# Initialize model
model = DepthFix3D(
    pretrained_path="<path-to-difix-model-dir>",
    controlnet_path="checkpoints/depthfix3d.pkl",
    mv_unet=True,
    use_depth_control=True,
)
model.set_eval()

# Run inference
output = model.sample(
    image=Image.open("assets/example_input.png").convert("RGB"),
    height=576,
    width=1024,
    ref_image=Image.open("assets/example_ref.png").convert("RGB"),
    render_pc=Image.open("assets/example_render_pc.png").convert("RGB"),
    depth_3dgs=Image.open("assets/example_depth_3dgs.png"),
    depth_pointcloud=Image.open("assets/example_depth_pc.png"),
    prompt="remove degradation",
)
output.save("output.png")
```

### Integration with 3DGS Training

See `examples/gsplat/` for an example of integrating DepthFix3D into a 3DGS training pipeline using [gsplat](https://github.com/nerfstudio-project/gsplat).

## Input Format

| Input | Shape | Description |
|-------|-------|-------------|
| `input_image` | H x W x 3 | Degraded 3DGS rendered image (RGB) |
| `ref_image` | H x W x 3 | Clean reference from a nearby viewpoint (RGB) |
| `render_pc` | H x W x 3 | Point cloud rendered RGB image |
| `depth_3dgs` | H x W x 1 | 3DGS rendered depth map (16-bit PNG recommended) |
| `depth_pointcloud` | H x W x 1 | Point cloud depth map (16-bit PNG recommended) |

Depth maps are automatically normalized to [0, 1] during inference.

## Acknowledgements

This project builds upon:
- [Difix3D](https://github.com/PeterWang512/Difix3D) — base architecture for multi-view artifact removal
- [Stable Diffusion Turbo](https://huggingface.co/stabilityai/sd-turbo) — base diffusion model
- [diffusers](https://github.com/huggingface/diffusers) — diffusion pipeline framework
- [gsplat](https://github.com/nerfstudio-project/gsplat) — 3DGS training example

## Citation

```bibtex
@article{depthfix3d,
    title={DepthFix3D: Artifact Removal in 3D Reconstructed Images with Depth Guidance},
    author={TODO},
    year={2025},
}
```

## License

This project is licensed under the [Apache License 2.0](LICENSE).
