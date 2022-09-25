# Copyright 2022 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


from ctypes import sizeof
from typing import List, Tuple
import numpy as np
import torch
import torch.nn.functional as F
from kornia.filters import gaussian_blur2d, box_blur, median_blur
from kornia.filters.kernels import get_binary_kernel2d
from .morphology import erosion
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter
from .pcd import linear_interpolation, create_pcd_renderer
from pytorch3d.structures import Pointclouds
import cv2

def edge_detector(img):
    #define the vertical filter
    vertical_filter = [[-1,-2,-1], [0,0,0], [1,2,1]]

    #define the horizontal filter
    horizontal_filter = [[-1,0,1], [-2,0,2], [-1,0,1]]
    
    print("depth shape !@@@@@@@@@@@@")
    print(depth.shape)

    #get the dimensions of the image
    n,m,d = img.shape

    #initialize the edges image
    edges_img = img.copy()

    #loop over all pixels in the image
    for row in range(3, n-2):
        for col in range(3, m-2):
            
            #create little local 3x3 box
            local_pixels = img[row-1:row+2, col-1:col+2, 0]
            
            #apply the vertical filter
            vertical_transformed_pixels = vertical_filter*local_pixels
            #remap the vertical score
            vertical_score = vertical_transformed_pixels.sum()/4
            
            #apply the horizontal filter
            horizontal_transformed_pixels = horizontal_filter*local_pixels
            #remap the horizontal score
            horizontal_score = horizontal_transformed_pixels.sum()/4
            
            #combine the horizontal and vertical scores into a total edge score
            edge_score = (vertical_score**2 + horizontal_score**2)**.5
            
            #insert this edge score into the edges image
            edges_img[row, col] = [edge_score]*3

    #remap the values in the 0-1 range in case they went out of bounds
    edges_img = edges_img/edges_img.max()
    return edges_img


# from rederer.py
def apply_scale_shift(depth, scale, shift):
        disp = 1. / torch.clamp(depth, min=1e-3)
        disp = scale * disp + shift
        return 1 / torch.clamp(disp, min=1e-3*scale)

def feature_extraction(args, rgba_layers, mask_layers, depth_layers, model):
    rgba_layers_in = rgba_layers.squeeze(1)

    if args.use_inpainting_mask_for_feature:
        rgba_layers_in = torch.cat([rgba_layers_in, mask_layers.squeeze(1)], dim=1)

    if args.use_depth_for_feature:
        rgba_layers_in = torch.cat([rgba_layers_in, 1. / torch.clamp(depth_layers.squeeze(1), min=1.)], dim=1)
    featmaps = model.feature_net(rgba_layers_in)
    return featmaps

def compute_weight_for_two_frame_blending(time, disp1, disp2, alpha1, alpha2):
        alpha = 4
        weight1 = (1 - time) * torch.exp(alpha*disp1) * alpha1
        weight2 = time * torch.exp(alpha*disp2) * alpha2
        sum_weight = torch.clamp(weight1 + weight2, min=1e-6)
        out_weight1 = weight1 / sum_weight
        out_weight2 = weight2 / sum_weight
        return out_weight1, out_weight2
    
def render_pcd(pts1, pts2, rgbs1, rgbs2, feats1, feats2, mask, side_ids, R=None, t=None, 
               time=0, args=None, h=0, w=0, tgt_intrinsic=None, model=None, device=None):
    
        pts = linear_interpolation(pts1, pts2, time)
        rgbs = linear_interpolation(rgbs1, rgbs2, time)
        feats = linear_interpolation(feats1, feats2, time)
       
        
        rgb_feat = torch.cat([rgbs, feats], dim=-1)
       

        num_sides = side_ids.max() + 1
        assert num_sides == 1 or num_sides == 2
        

        if R is None:
            R = torch.eye(3, device=device)
        if t is None:
            t = torch.zeros(3, device=device)

        pts_ = (R.mm(pts.T) + t.unsqueeze(-1)).T
        if args.adaptive_pts_radius:
            radius = args.point_radius / min(h, w) * 2.0 * pts[..., -1][None] / \
                     torch.clamp(pts_[..., -1][None], min=1e-6)
        else:
            radius = args.point_radius / min(h, w) * 2.0

        if args.vary_pts_radius and np.random.choice([0, 1], p=[0.6, 0.4]):
            if type(radius) == torch.Tensor:
                factor = 1 + (0.2 * (torch.rand_like(radius) - 0.5))
            else:
                factor = 1 + (0.2 * (np.random.rand() - 0.5))
            radius *= factor

        if args.use_mask_for_decoding:
            rgb_feat = torch.cat([rgb_feat, mask], dim=-1)

        if args.use_depth_for_decoding:
            disp = normalize_0_1(1. / torch.clamp(pts_[..., [-1]], min=1e-6))
            rgb_feat = torch.cat([rgb_feat, disp], dim=-1)

        global_out_list = []
        direct_color_out_list = []
        meta = {}
        
        for j in range(num_sides):
            mask_side = side_ids == j
            renderer = create_pcd_renderer(h, w, tgt_intrinsic.squeeze()[:3, :3],
                                           radius=radius[:, mask_side] if type(radius) == torch.Tensor else radius, args=args)
            all_pcd_j = Pointclouds(points=[pts_[mask_side]], features=[rgb_feat[mask_side]])
            global_out_j = renderer(all_pcd_j)
            all_colored_pcd_j = Pointclouds(points=[pts_[mask_side]], features=[rgbs[mask_side]])
            direct_rgb_out_j = renderer(all_colored_pcd_j)

            global_out_list.append(global_out_j)
            direct_color_out_list.append(direct_rgb_out_j)

        w1, w2 = compute_weight_for_two_frame_blending(time,
                                                            global_out_list[0][..., [-1]],
                                                            global_out_list[-1][..., [-1]],
                                                            global_out_list[0][..., [3]],
                                                            global_out_list[-1][..., [3]]
                                                            )
        direct_rgb_out = w1 * direct_color_out_list[0] + w2 * direct_color_out_list[-1]
        pred_rgb = model.img_decoder(global_out_list[0].permute(0, 3, 1, 2),
                                          global_out_list[-1].permute(0, 3, 1, 2),
                                          time)

        direct_rgb = direct_rgb_out[..., :3].permute(0, 3, 1, 2)
      
        
        acc = 0.5 * (global_out_list[0][..., [3]] + global_out_list[-1][..., [3]]).permute(0, 3, 1, 2)
        meta['acc'] = acc
        return pred_rgb, direct_rgb, meta
        # return pred_rgb, direct_rgb
 
def get_reprojection_mask(pts, R, t, src_img1, h, w, tgt_intrinsic):
        pts1_ = (R.mm(pts.T) + t.unsqueeze(-1)).T
        mask1 = torch.ones_like(src_img1[:, :1].reshape(-1, 1))
        mask_renderer = create_pcd_renderer(h, w, tgt_intrinsic.squeeze()[:3, :3],
                                            radius=1.0 / min(h, w) * 4.)
        mask_pcd = Pointclouds(points=[pts1_], features=[mask1])
        mask = mask_renderer(mask_pcd).permute(0, 3, 1, 2)
        mask = F.max_pool2d(mask, kernel_size=7, stride=1, padding=3)
        return mask   

# from demo.py
def process_boundary_mask(mask):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    closing = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=5)
    dilation = cv2.dilate(closing, kernel, iterations=1, borderType=cv2.BORDER_CONSTANT, borderValue=0.)
    return dilation


# original script in the following
def float2uint8(x):
    return (255. * x).astype(np.uint8)


def float2uint16(x):
    return (65535 * x).astype(np.uint16)


def normalize_0_1(x):
    x_min, x_max = x.min(), x.max()
    return (x - x_min) / (x_max - x_min)


def homogenize_np(coord):
    """
    append ones in the last dimension
    :param coord: [...., 2/3]
    :return: homogenous coordinates
    """
    return np.concatenate([coord, np.ones_like(coord[..., :1])], axis=-1)


def homogenize_pt(coord):
    return torch.cat([coord, torch.ones_like(coord[..., :1])], dim=-1)


def get_coord_grids_pt(h, w, device, homogeneous=False):
    """
    create pxiel coordinate grid
    :param h: height
    :param w: weight
    :param device: device
    :param homogeneous: if homogeneous coordinate
    :return: coordinates [h, w, 2]
    """
    y = torch.arange(0, h).to(device)
    x = torch.arange(0, w).to(device)
    grid_y, grid_x = torch.meshgrid(y, x)
    if homogeneous:
        return torch.stack([grid_x, grid_y, torch.ones_like(grid_x)], dim=-1)
    return torch.stack([grid_x, grid_y], dim=-1)  # [h, w, 2]


def normalize_for_grid_sample(coords, h, w):
    device = coords.device
    coords_normed = coords / torch.tensor([w-1., h-1.]).to(device) * 2. - 1.
    return coords_normed


def unproject_pts_np(intrinsics, coords, depth):
    if coords.shape[-1] == 2:
        coords = homogenize_np(coords)
    intrinsics = intrinsics.squeeze()[:3, :3]
    coords = np.linalg.inv(intrinsics).dot(coords.T) * depth.reshape(1, -1)
    return coords.T   # [n, 3]


def unproject_pts_pt(intrinsics, coords, depth):
    if coords.shape[-1] == 2:
        coords = homogenize_pt(coords)
    intrinsics = intrinsics.squeeze()[:3, :3]
    coords = torch.inverse(intrinsics).mm(coords.T) * depth.reshape(1, -1)
    return coords.T   # [n, 3]


def pixel2cam(depth, pixel_coords, intrinsics, is_homogeneous=True):
    """Transforms coordinates in the pixel frame to the camera frame.
    Args:
    depth: [batch, height, width]
    pixel_coords: homogeneous pixel coordinates [batch, 3, height, width]
    intrinsics: camera intrinsics [batch, 3, 3]
    is_homogeneous: return in homogeneous coordinates
    Returns:
    Coords in the camera frame [batch, 3 (4 if homogeneous), height, width]
    """
    if depth.ndim == 4:
        assert depth.shape[1] == 1
        depth = depth.squeeze(1)
    batch, height, width = depth.shape
    depth = depth.reshape(batch, 1, -1)
    pixel_coords = pixel_coords.reshape(batch, 3, -1)
    cam_coords = torch.inverse(intrinsics).bmm(pixel_coords) * depth
    if is_homogeneous:
        ones = torch.ones_like(depth)
        cam_coords = torch.cat([cam_coords, ones], dim=1)
    cam_coords = cam_coords.reshape(batch, -1, height, width)
    return cam_coords


def transform_pts_in_3D(pts, pose, return_homogeneous=False):
    '''
    :param pts: nx3, tensor
    :param pose: 4x4, tensor
    :return: nx3 or nx4, tensor
    '''
    pts_h = homogenize_pt(pts)
    pose = pose.squeeze()
    assert pose.shape == (4, 4)
    transformed_pts_h = pose.mm(pts_h.T).T  # [n, 4]
    if return_homogeneous:
        return transformed_pts_h
    return transformed_pts_h[..., :3]


def crop_boundary(x, ratio):
    h, w = x.shape[-2:]
    crop_h = int(h * ratio)
    crop_w = int(w * ratio)
    return x[:, :, crop_h:h-crop_h, crop_w:w-crop_w]


def masked_smooth_filter(x, mask, kernel_size=9, sigma=1):
    '''
    :param x: [B, n, h, w]
    :param mask: [B, 1, h, w]
    :return: [B, n, h, w]
    '''
    x_ = x * mask
    x_ = box_blur(x_, (kernel_size, kernel_size), border_type='constant')
    mask_ = box_blur(mask, (kernel_size, kernel_size), border_type='constant')
    x_ = x_ / torch.clamp(mask_, min=1e-6)
    mask_bool = (mask.repeat(1, x.shape[1], 1, 1) > 1e-6).float()
    out = mask_bool * x + (1. - mask_bool) * x_
    return out, mask_


def remove_noise_in_dpt_disparity(disparity, kernel_size=5):
    return median_filter(disparity, size=kernel_size)


def _compute_zero_padding(kernel_size: Tuple[int, int]) -> Tuple[int, int]:
    r"""Utility function that computes zero padding tuple."""
    computed: List[int] = [(k - 1) // 2 for k in kernel_size]
    return computed[0], computed[1]


def masked_median_blur(input, mask, kernel_size=9):
    assert input.shape == mask.shape
    if not isinstance(input, torch.Tensor):
        raise TypeError(f"Input type is not a torch.Tensor. Got {type(input)}")

    if not len(input.shape) == 4:
        raise ValueError(f"Invalid input shape, we expect BxCxHxW. Got: {input.shape}")

    padding: Tuple[int, int] = _compute_zero_padding((kernel_size, kernel_size))

    # prepare kernel
    kernel: torch.Tensor = get_binary_kernel2d((kernel_size, kernel_size)).to(input)
    b, c, h, w = input.shape

    # map the local window to single vector
    features: torch.Tensor = F.conv2d(input.reshape(b * c, 1, h, w), kernel, padding=padding, stride=1)
    masks: torch.Tensor = F.conv2d(mask.reshape(b * c, 1, h, w), kernel, padding=padding, stride=1)
    features = features.view(b, c, -1, h, w).permute(0, 1, 3, 4, 2)  # BxCxxHxWx(K_h * K_w)
    min_value, max_value = features.min(), features.max()
    masks = masks.view(b, c, -1, h, w).permute(0, 1, 3, 4, 2)  # BxCxHxWx(K_h * K_w)
    index_invalid = (1 - masks).nonzero(as_tuple=True)
    index_b, index_c, index_h, index_w, index_k = index_invalid
    features[(index_b[::2], index_c[::2], index_h[::2], index_w[::2], index_k[::2])] = min_value
    features[(index_b[1::2], index_c[1::2], index_h[1::2], index_w[1::2], index_k[1::2])] = max_value
    # compute the median along the feature axis
    median: torch.Tensor = torch.median(features, dim=-1)[0]

    return median


def define_camera_path(num_frames, x, y, z, path_type='circle', return_t_only=False):
    generic_pose = np.eye(4)
    tgt_poses = []
    if path_type == 'straight-line':
        corner_points = np.array([[0, 0, 0], [(0 + x) * 0.5, (0 + y) * 0.5, (0 + z) * 0.5], [x, y, z]])
        corner_t = np.linspace(0, 1, len(corner_points))
        t = np.linspace(0, 1, num_frames)
        cs = interp1d(corner_t, corner_points, axis=0, kind='quadratic')
        spline = cs(t)
        xs, ys, zs = [xx.squeeze() for xx in np.split(spline, 3, 1)]
    elif path_type == 'double-straight-line':
        corner_points = np.array([[-x, -y, -z], [0, 0, 0], [x, y, z]])
        corner_t = np.linspace(0, 1, len(corner_points))
        t = np.linspace(0, 1, num_frames)
        cs = interp1d(corner_t, corner_points, axis=0, kind='quadratic')
        spline = cs(t)
        xs, ys, zs = [xx.squeeze() for xx in np.split(spline, 3, 1)]
    elif path_type == 'circle':
        xs, ys, zs = [], [], []
        for frame_id, bs_shift_val in enumerate(np.arange(-2.0, 2.0, (4./num_frames))):
            xs += [np.cos(bs_shift_val * np.pi) * 1 * x]
            ys += [np.sin(bs_shift_val * np.pi) * 1 * y]
            zs += [np.cos(bs_shift_val * np.pi/2.) * 1 * z]
        xs, ys, zs = np.array(xs), np.array(ys), np.array(zs)
    elif path_type == 'debug':
        xs = np.array([x, 0, -x, 0, 0])
        ys = np.array([0, y, 0, -y, 0])
        zs = np.array([0, 0, 0, 0, z])
    else:
        raise NotImplementedError

    xs, ys, zs = np.array(xs), np.array(ys), np.array(zs)
    if return_t_only:
        return np.stack([xs, ys, zs], axis=1)  # [n, 3]
    for xx, yy, zz in zip(xs, ys, zs):
        tgt_poses.append(generic_pose * 1.)
        tgt_poses[-1][:3, -1] = np.array([xx, yy, zz])
    return tgt_poses