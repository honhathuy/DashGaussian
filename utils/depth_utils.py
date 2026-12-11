from tqdm import tqdm
import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from Depth_Anything_V2.depth_anything_v2.dpt import DepthAnythingV2
import torch
import numpy as np
import cv2
import os
from read_write_model import *


def get_scale_for_single_image(image_key, cameras, images, points3d, mono_depth_map):
    """
    Calculates the (scale, offset) factors for a single image by comparing
    COLMAP inverse depths (1 / Z) to a provided monocular inverse-depth map
    (e.g., DepthAnythingV2).
    """
    image_meta = images[image_key]
    camera_meta = cameras[image_meta.camera_id]

    # Get the 3D points visible in this camera view
    pts_3d_idx = image_meta.point3D_ids
    valid_mask = (pts_3d_idx != -1)
    
    if valid_mask.sum() == 0:
        return None # No COLMAP points visible in this image

    visible_pts_3d_idx = pts_3d_idx[valid_mask]
    visible_xys = image_meta.xys[valid_mask]
    
    # Get the corresponding 3D points from the point cloud
    colmap_pts = np.array([points3d[pt_id].xyz for pt_id in visible_pts_3d_idx])

    # Transform points to the camera's coordinate system
    R = qvec2rotmat(image_meta.qvec)
    T = image_meta.tvec
    pts_in_camera_frame = colmap_pts @ R.T + T
    
    # Get the depth from the Z-coordinate (depth is positive)
    colmap_depths = pts_in_camera_frame[:, 2]

    # Ensure monocular depth map is float32
    mono_depth_map = mono_depth_map.astype(np.float32)

    # Remap/sample the monocular depth at the exact locations of the COLMAP keypoints
    # We need to scale the keypoint coordinates if the depth map resolution differs
    h, w = mono_depth_map.shape[:2]
    scale_x = w / camera_meta.width
    scale_y = h / camera_meta.height
    
    remap_coords = visible_xys.copy()
    remap_coords[:, 0] *= scale_x
    remap_coords[:, 1] *= scale_y

    map1 = remap_coords[:, 0].astype(np.float32)
    map2 = remap_coords[:, 1].astype(np.float32)

    mono_depths_at_keypoints = cv2.remap(
        mono_depth_map,
        map1, # Now guaranteed to be float32
        map2, # Now guaranteed to be float32
        interpolation=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE
    ).flatten()

    # Filter for valid depth pairs (COLMAP depth > 0; mono inverse depth >= 0)
    valid_depth_mask = (colmap_depths > 0) & (mono_depths_at_keypoints > 0)
    
    if valid_depth_mask.sum() < 10:
        return None # Not enough corresponding points to be reliable

    inv_colmap_depths = 1.0 / colmap_depths[valid_depth_mask]
    mono_invdepths = mono_depths_at_keypoints[valid_depth_mask]
    
    # Align inverse depth (disparity) with scale and offset using median & MAD
    t_colmap = np.median(inv_colmap_depths)
    s_colmap = np.mean(np.abs(inv_colmap_depths - t_colmap))

    t_mono = np.median(mono_invdepths)
    s_mono = np.mean(np.abs(mono_invdepths - t_mono))

    if s_mono <= 1e-8 or (inv_colmap_depths.max() - inv_colmap_depths.min()) <= 1e-3:
        return None

    scale = s_colmap / s_mono
    offset = t_colmap - t_mono * scale
    
    return scale, offset


def calculate_global_depth_scale(base_dir):
    """
    Computes per-image aligned metric depth maps (in COLMAP scale) from
    DepthAnythingV2's inverse-depth predictions.
    
    Returns:
        (1.0, depth_maps): scale factor (1.0 since depth_maps are already aligned)
        and a dict mapping image_name -> metric depth map [H, W] float32.
    """

    cam_intrinsics, images_metas, points3d = read_model(os.path.join(base_dir, "sparse", "0"), ext=f".bin")

    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
        'vitb': {'encoder': 'vitb', 'features': 128, 'out_channels': [96, 192, 384, 768]},
        'vitl': {'encoder': 'vitl', 'features': 256, 'out_channels': [256, 512, 1024, 1024]},
        'vitg': {'encoder': 'vitg', 'features': 384, 'out_channels': [1536, 1536, 1536, 1536]}
    }

    encoder = 'vitl' # or 'vits', 'vitb', 'vitg'

    depth_model = DepthAnythingV2(**model_configs[encoder])
    depth_model.load_state_dict(torch.load(f'utils/Depth_Anything_V2/checkpoints/depth_anything_v2_{encoder}.pth', map_location='cpu'))
    depth_model = depth_model.to('cuda').eval()

    print("Calculating aligned depth maps...")
    
    all_scales = []
    all_offsets = []
    raw_invdepth_maps = {}
    per_image_params = {}
    
    # 2. Loop through all images registered in COLMAP
    for image_key in tqdm(images_metas.keys(), desc="Processing images for depth scale"):
        image_name = images_metas[image_key].name
        image_path = f"{base_dir}/images/{image_name}"
        
        # Load the image (infer_image expects BGR from cv2.imread)
        image = cv2.imread(image_path)

        # 3. Call DepthAnythingV2 to get the inverse-depth (disparity) map
        mono_depth_map = depth_model.infer_image(image).astype(np.float32)
        raw_invdepth_maps[image_name] = mono_depth_map

        # 4. Fit scale & offset for this single image
        params = get_scale_for_single_image(
            image_key,
            cam_intrinsics,
            images_metas,
            points3d,
            mono_depth_map
        )
        
        if params is not None and params[0] > 0:
            scale, offset = params
            all_scales.append(scale)
            all_offsets.append(offset)
            per_image_params[image_name] = (scale, offset)

    if not all_scales:
        raise RuntimeError("Could not compute depth scale. Check COLMAP and depth data.")

    # Fallback global median parameters for views with too few COLMAP points
    fallback_scale = float(np.median(all_scales))
    fallback_offset = float(np.median(all_offsets))

    # 5. Convert each image's aligned inverse depth to metric depth Z
    depth_maps = {}
    for image_name, mono_invdepth in raw_invdepth_maps.items():
        scale, offset = per_image_params.get(image_name, (fallback_scale, fallback_offset))
        aligned_invdepth = mono_invdepth * scale + offset
        valid_inv = aligned_invdepth > 1e-4
        metric_depth = np.zeros_like(aligned_invdepth, dtype=np.float32)
        metric_depth[valid_inv] = 1.0 / aligned_invdepth[valid_inv]
        depth_maps[image_name] = metric_depth

    print(f"Computed median inverse-depth scale: {fallback_scale}, offset: {fallback_offset}")
    return 1.0, depth_maps