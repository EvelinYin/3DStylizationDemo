import numpy as np
import argparse
import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'
from tqdm import tqdm
import yaml
import time
from mesh import write_ldi
from utils import get_MiDaS_samples
import torch
import cv2
from skimage.transform import resize
import imageio
import copy
import scipy.io as sio
from networks import Inpaint_Color_Net, Inpaint_Depth_Net, Inpaint_Edge_Net
from bilateral_filtering import sparse_bilateral_filtering

os.environ['CUDA_VISIBLE_DEVICES'] = '1'

def read_LeReS_depth(depth, depth_rescale=10., h=None, w=None):
    disp = 1. / depth
    disp = cv2.blur(disp / disp.max(), ksize=(3, 3)) * disp.max()
    if h is not None and w is not None:
        disp = resize(disp / disp.max(), (h, w), order=1) * disp.max()
    depth = depth_rescale / disp
    return depth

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
depth_edge_weight = torch.load(config['depth_edge_model_ckpt'],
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

for idx in tqdm(range(len(sample_list))):
    sample = sample_list[idx]
    if (sample['src_pair_name'] + '.mat') in exist_pcd:
        print('skip {:s}'.format(sample['src_pair_name']))
        continue
    print("Current Source ==> ", sample['src_pair_name'])
    image = imageio.imread(sample['ref_img_fi'])

    # config['output_h'], config['output_w'] = np.load(sample['depth_fi']).shape[:2]
    sample['depth_fi'] = sample['depth_fi'][:-4]
    mat = sio.loadmat(sample['depth_fi'])
    depth, fov = mat['depth'], mat['fov']
    config['output_h'], config['output_w'] = depth.shape[:2]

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
    depth = read_LeReS_depth(depth, 2., config['output_h'], config['output_w'])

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
           'fov': fov}
    sio.savemat(os.path.join(config['ldi_folder'], 'ldi', '{:s}.mat'.format(sample['src_pair_name'])), out, do_compression=True)
    cv2.imwrite(os.path.join(config['ldi_folder'], 'image', '{:s}.png'.format(sample['src_pair_name'])), image[..., ::-1])
    torch.cuda.empty_cache()