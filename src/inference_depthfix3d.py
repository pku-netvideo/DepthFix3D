import os
import imageio
import argparse
import numpy as np
from PIL import Image
from glob import glob
from tqdm import tqdm
from model import DepthFix3D


if __name__ == "__main__":
    # Argument parser
    parser = argparse.ArgumentParser(description="DepthFix3D Inference Script")
    parser.add_argument('--input_image', type=str, required=True, help='Path to the input image or directory')
    parser.add_argument('--ref_image', type=str, default=None, help='Path to the reference image or directory')
    parser.add_argument('--render_pc', type=str, default=None, help='Path to the point cloud rendered image or directory')
    parser.add_argument('--depth_3dgs', type=str, default=None, help='Path to the 3DGS depth map or directory')
    parser.add_argument('--depth_pointcloud', type=str, default=None, help='Path to the point cloud depth map or directory')
    parser.add_argument('--height', type=int, default=576, help='Height of the input image')
    parser.add_argument('--width', type=int, default=1024, help='Width of the input image')
    parser.add_argument('--prompt', type=str, default='remove degradation', help='The prompt to be used')
    parser.add_argument('--model_path', type=str, required=True,
                        help='Path to Difix model directory (e.g., difix_ref/) or .pkl checkpoint')
    parser.add_argument('--controlnet_path', type=str, default=None,
                        help='Path to ControlNet .pkl checkpoint (required when model_path is a directory)')
    parser.add_argument('--output_dir', type=str, default='output', help='Directory to save the output')
    parser.add_argument('--seed', type=int, default=42, help='Random seed to be used')
    parser.add_argument('--timestep', type=int, default=199, help='Diffusion timestep')
    parser.add_argument('--video', action='store_true', help='If the input is a video')
    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Determine if depth control is enabled
    use_depth = args.depth_3dgs is not None and args.depth_pointcloud is not None

    # Initialize the model
    model = DepthFix3D(
        pretrained_path=args.model_path,
        controlnet_path=args.controlnet_path,
        timestep=args.timestep,
        mv_unet=True,
        use_depth_control=use_depth,
    )
    model.set_eval()

    # Load input images
    if os.path.isdir(args.input_image):
        input_images = sorted(glob(os.path.join(args.input_image, "*.png")))
    else:
        input_images = [args.input_image]

    # Load reference images if provided
    ref_images = None
    if args.ref_image is not None:
        if os.path.isdir(args.ref_image):
            ref_images = sorted(glob(os.path.join(args.ref_image, "*")))
        else:
            ref_images = [args.ref_image]
        assert len(input_images) == len(ref_images), \
            "Number of input images and reference images should be the same"

    # Load render_pc images if provided
    render_pc_images = None
    if args.render_pc is not None:
        if os.path.isdir(args.render_pc):
            render_pc_images = sorted(glob(os.path.join(args.render_pc, "*")))
        else:
            render_pc_images = [args.render_pc]
        assert len(input_images) == len(render_pc_images), \
            "Number of input images and render_pc images should be the same"

    # Load depth images if provided
    depth_3dgs_images = None
    depth_pc_images = None
    if use_depth:
        if os.path.isdir(args.depth_3dgs):
            depth_3dgs_images = sorted(glob(os.path.join(args.depth_3dgs, "*")))
        else:
            depth_3dgs_images = [args.depth_3dgs]

        if os.path.isdir(args.depth_pointcloud):
            depth_pc_images = sorted(glob(os.path.join(args.depth_pointcloud, "*")))
        else:
            depth_pc_images = [args.depth_pointcloud]

        assert len(input_images) == len(depth_3dgs_images), \
            "Number of input images and depth_3dgs images should be the same"
        assert len(input_images) == len(depth_pc_images), \
            "Number of input images and depth_pointcloud images should be the same"

    # Process images
    output_images = []
    for i, input_image in enumerate(tqdm(input_images, desc="Processing images")):
        image = Image.open(input_image).convert('RGB')
        ref_image = Image.open(ref_images[i]).convert('RGB') if ref_images is not None else None
        render_pc = Image.open(render_pc_images[i]).convert('RGB') if render_pc_images is not None else None
        depth_3dgs = Image.open(depth_3dgs_images[i]) if depth_3dgs_images is not None else None
        depth_pc = Image.open(depth_pc_images[i]) if depth_pc_images is not None else None

        output_image = model.sample(
            image,
            height=args.height,
            width=args.width,
            ref_image=ref_image,
            render_pc=render_pc,
            depth_3dgs=depth_3dgs,
            depth_pointcloud=depth_pc,
            prompt=args.prompt,
        )
        output_images.append(output_image)

    # Save outputs
    if args.video:
        # Save as video
        video_path = os.path.join(args.output_dir, "output.mp4")
        writer = imageio.get_writer(video_path, fps=30)
        for output_image in tqdm(output_images, desc="Saving video"):
            writer.append_data(np.array(output_image))
        writer.close()
    else:
        # Save as individual images
        for i, output_image in enumerate(tqdm(output_images, desc="Saving images")):
            output_image.save(os.path.join(args.output_dir, os.path.basename(input_images[i])))
