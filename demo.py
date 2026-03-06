from src.pipeline_depthfix3d import DepthFix3DPipeline
from src.depth_controlnet import DepthControlNet
from diffusers.utils import load_image

# Load the pipeline
pipe = DepthFix3DPipeline.from_pretrained(
    "path/to/depthfix3d/model",
    trust_remote_code=True,
)
pipe.to("cuda")

# Load input images
input_image = load_image("assets/example_input.png")
ref_image = load_image("assets/example_ref.png")
render_pc = load_image("assets/example_render_pc.png")
prompt = "remove degradation"

# --- Option 1: Without ControlNet (basic Difix-style) ---
output_image = pipe(
    prompt,
    image=input_image,
    ref_image=ref_image,
    render_pc=render_pc,
    num_inference_steps=1,
    timesteps=[199],
    guidance_scale=0.0,
).images[0]
output_image.save("example_output_no_depth.png")

# --- Option 2: With ControlNet depth guidance ---
# Load depth maps as tensors [1, 1, H, W] normalized to [0, 1]
import torch
from torchvision import transforms
from PIL import Image

T_depth = transforms.Compose([
    transforms.Resize((576, 1024), interpolation=Image.LANCZOS),
    transforms.ToTensor(),
])

depth_3dgs = T_depth(Image.open("assets/example_depth_3dgs.png").convert("L")).unsqueeze(0).cuda()
depth_pointcloud = T_depth(Image.open("assets/example_depth_pc.png").convert("L")).unsqueeze(0).cuda()

# Normalize to [0, 1]
depth_3dgs = (depth_3dgs - depth_3dgs.min()) / (depth_3dgs.max() - depth_3dgs.min() + 1e-8)
depth_pointcloud = (depth_pointcloud - depth_pointcloud.min()) / (depth_pointcloud.max() - depth_pointcloud.min() + 1e-8)

# Initialize ControlNet
from diffusers import UNet2DConditionModel
unet = pipe.unet
controlnet = DepthControlNet.from_unet(unet=unet, controlnet_conditioning_scale=1.0)
controlnet.to("cuda")
# Load ControlNet weights if available:
# controlnet.load_state_dict(torch.load("path/to/controlnet_weights.pt"))

output_image = pipe(
    prompt,
    image=input_image,
    ref_image=ref_image,
    render_pc=render_pc,
    depth_3dgs=depth_3dgs,
    depth_pointcloud=depth_pointcloud,
    controlnet=controlnet,
    num_inference_steps=1,
    timesteps=[199],
    guidance_scale=0.0,
).images[0]
output_image.save("example_output_with_depth.png")
