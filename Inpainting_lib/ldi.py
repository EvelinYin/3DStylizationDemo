import numpy as np
import argparse
import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'
from tqdm import tqdm
import yaml
import time
from mesh import write_ldi
from utils import get_MiDaS_samples, read_MiDaS_depth
import torch
import cv2
from skimage.transform import resize
import imageio
import copy
import scipy.io as sio
from networks import Inpaint_Color_Net, Inpaint_Depth_Net, Inpaint_Edge_Net
from MiDaS.run import run_depth
from boostmonodepth_utils import run_boostmonodepth
from MiDaS.monodepth_net import MonoDepthNet
import MiDaS.MiDaS_utils as MiDaS_utils
from bilateral_filtering import sparse_bilateral_filtering
from dpt_utils import read_pfm

parser = argparse.ArgumentParser()
parser.add_argument('--config', type=str, default='argument.yml',help='Configure of post processing')
args = parser.parse_args()

config = yaml.load(open(args.config, 'r'))
os.makedirs(config['depth_folder'], exist_ok=True)
os.makedirs(config['ldi_folder'], exist_ok=True)
os.makedirs(os.path.join(config['ldi_folder'], 'image'), exist_ok=True)
os.makedirs(os.path.join(config['ldi_folder'], 'ldi'), exist_ok=True)
sample_list = get_MiDaS_samples(config['src_folder'], config['depth_folder'], config, config['specific'])
normal_canvas, all_canvas = None, None

if isinstance(config["gpu_ids"], int) and (config["gpu_ids"] >= 0):
    device = config["gpu_ids"]
else:
    device = "cpu"

print(f"running on device {device}")

print(f"Loading edge model at {time.time()}")
depth_edge_model = Inpaint_Edge_Net(init_weights=True)
depth_edge_weight = torch.load(config['depth_edge_model_ckpt']
,
                               map_location=torch.device(device))
depth_edge_model.load_state_dict(depth_edge_weight)
depth_edge_model.eval()
depth_edge_model = depth_edge_model.to(device)

print(f"Loading depth model at {time.time()}")
depth_feat_model = Inpaint_Depth_Net()
depth_feat_weight = torch.load(config['depth_feat_model_ckpt'],
                               map_location=torch.device(device))
depth_feat_model.load_state_dict(depth_feat_weight, strict=True)
depth_feat_model.eval()
depth_feat_model = depth_feat_model.to(device)

print(f"Loading rgb model at {time.time()}")
rgb_model = Inpaint_Color_Net()
rgb_feat_weight = torch.load(config['rgb_feat_model_ckpt'],
                             map_location=torch.device(device))
rgb_model.load_state_dict(rgb_feat_weight)
rgb_model.eval()
rgb_model = rgb_model.to(device)

exist_pcd = os.listdir(os.path.join(config['ldi_folder'], 'ldi'))
print(len(sample_list))
for idx in tqdm(range(len(sample_list))):
    depth = None
    sample = sample_list[idx]
    print("Current Source ==> ", sample['src_pair_name'])
    mesh_fi = os.path.join(config['mesh_folder'], sample['src_pair_name'] +'.ply')
    image = imageio.imread(sample['ref_img_fi'])

    print(f"Running depth extraction at {time.time()}")
    if config['use_boostmonodepth'] is True:
        run_boostmonodepth(sample['ref_img_fi'], config['src_folder'], config['depth_folder'])
    elif config['require_midas'] is True:
        run_depth([sample['ref_img_fi']], config['src_folder'], config['depth_folder'],
                  config['MiDaS_model_ckpt'], MonoDepthNet, MiDaS_utils, target_w=640)

    if 'npy' in config['depth_format']:
        config['output_h'], config['output_w'] = np.load(sample['depth_fi']).shape[:2]
    elif 'exr' in config['depth_format']:
        data = cv2.imread(sample['depth_fi'], cv2.IMREAD_UNCHANGED)
        config['output_h'], config['output_w'] = data.shape[:2]
    elif 'pfm' in config['depth_format']:
        data, _ = read_pfm(sample['depth_fi'])
        config['output_h'], config['output_w'] = data.shape[:2]
    else:
        config['output_h'], config['output_w'] = imageio.imread(sample['depth_fi']).shape[:2]
    frac = config['longer_side_len'] / max(config['output_h'], config['output_w'])
    config['output_h'], config['output_w'] = int(config['output_h'] * frac), int(config['output_w'] * frac)
    config['original_h'], config['original_w'] = config['output_h'], config['output_w']
    if image.ndim == 2:
        image = image[..., None].repeat(3, -1)
    if np.sum(np.abs(image[..., 0] - image[..., 1])) == 0 and np.sum(np.abs(image[..., 1] - image[..., 2])) == 0:
        config['gray_image'] = True
    else:
        config['gray_image'] = False
    image = cv2.resize(image, (config['output_w'], config['output_h']), interpolation=cv2.INTER_AREA)
    depth = read_MiDaS_depth(sample['depth_fi'], 3.0, config['output_h'], config['output_w'])
    
    if config['sparse_iter'] > 0:
        vis_photos, vis_depths = sparse_bilateral_filtering(depth.copy(), image.copy(), config, num_iter=config['sparse_iter'], spdb=False)
        depth = vis_depths[-1]

    print(f"Writing LDI (and basically doing everything) at {time.time()}")
    xyz, rgb, image = write_ldi(image,
                            depth,
                            sample['int_mtx'],
                            config,
                            rgb_model,
                            depth_edge_model,
                            depth_edge_model,
                            depth_feat_model)

    h, w = config['original_h'], config['original_w']
    print('original height {:d}, width {:d}'.format(h, w))
    ph, pw = image.shape[:2]
    print('outpainted height {:d}, width {:d}'.format(ph, pw))
    y = xyz[:, 0] - (ph - h) // 2
    x = xyz[:, 1] - (pw - w) // 2
    xyz[:, 0], xyz[:, 1] = x, y
    xyz[:, -1] *= -1
    out = {'uv': xyz[..., :2].astype(np.int16), 
           'z': xyz[..., 2:].astype(np.float32), 
           'rgb': rgb, 
           'h': h, 
           'w': w, 
           'full_h': image.shape[0], 
           'full_w': image.shape[1], 
           'fov': 60}
    sio.savemat(os.path.join(config['ldi_folder'], 'ldi', '{:s}.mat'.format(sample['src_pair_name'])), out, do_compression=True)
    cv2.imwrite(os.path.join(config['ldi_folder'], 'image', '{:s}.png'.format(sample['src_pair_name'])), image[..., ::-1])
    torch.cuda.empty_cache()