import yaml
import os
from utils import get_MiDaS_samples, read_MiDaS_depth
from tqdm import tqdm
import imageio
import time
from dpt_utils import read_pfm
import numpy as np
import cv2
from bilateral_filtering import sparse_bilateral_filtering

def paint_run(args):
    # inpainting config
    config = yaml.load(open(args.config, 'r'))

    os.makedirs(config['mesh_folder'], exist_ok=True)
    os.makedirs(config['video_folder'], exist_ok=True)
    os.makedirs(config['depth_folder'], exist_ok=True)

    # input folder list
    sample_list = get_MiDaS_samples(config['src_folder'], config['depth_folder'], config, config['specific'])

    # check gpu or cpu
    if isinstance(config["gpu_ids"], int) and (config["gpu_ids"] >= 0):
        device = config["gpu_ids"]
    else:
        device = "cpu"

    print(f"running on device {device}")


    #  inpainting
    for idx in tqdm(range(len(sample_list))):
        depth = None
        sample = sample_list[idx]
        print("Current Source ==> ", sample['src_pair_name'])
        mesh_fi = os.path.join(config['mesh_folder'], sample['src_pair_name'] +'.ply')
        image = imageio.imread(sample['ref_img_fi'])

        print(f"Running depth extraction at {time.time()}")

        data, _ = read_pfm(sample['depth_fi'])
        config['output_h'], config['output_w'] = data.shape[:2]

        if image.ndim == 2:
            image = image[..., None].repeat(3, -1)
        if np.sum(np.abs(image[..., 0] - image[..., 1])) == 0 and np.sum(np.abs(image[..., 1] - image[..., 2])) == 0:
            config['gray_image'] = True
        else:
            config['gray_image'] = False
        
        image = cv2.resize(image, (config['output_w'], config['output_h']), interpolation=cv2.INTER_NEAREST)
        depth = read_MiDaS_depth(sample['depth_fi'], 3.0, config['output_h'], config['output_w'])
        mean_loc_depth = depth[depth.shape[0]//2, depth.shape[1]//2]

        if not(config['load_ply'] is True and os.path.exists(mesh_fi)):
            vis_photos, vis_depths = sparse_bilateral_filtering(depth.copy(), image.copy(), config, num_iter=config['sparse_iter'], spdb=False)
            depth = vis_depths[-1]
            model = None
            torch.cuda.empty_cache()