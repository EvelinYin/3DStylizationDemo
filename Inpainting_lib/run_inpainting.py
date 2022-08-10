# from asyncio.windows_events import NULL
import yaml
import os
os.environ['MKL_THREADING_LAYER'] = 'GNU'
from .utils import get_MiDaS_samples, read_MiDaS_depth
from tqdm import tqdm
import imageio
import time
from .dpt_utils import read_pfm
import numpy as np
import cv2
from .bilateral_filtering import sparse_bilateral_filtering
import torch
from .networks import Inpaint_Color_Net, Inpaint_Depth_Net, Inpaint_Edge_Net
from .mesh import write_ply, read_ply, output_3d_photo
import copy
from .mesh import write_ldi, create_mesh
import scipy.io as sio
from sklearn.cluster import AgglomerativeClustering
import sys
sys.path.append("..")
from Midas_lib.utils import write_depth
import skimage.measure
from new_inpainting.inpainter import Inpainter, resize_img
from scipy.ndimage import median_filter
import torchvision
from new_inpainting.utils import (
    unproject_pts_pt, 
    get_coord_grids_pt, 
    apply_scale_shift, 
    feature_extraction, 
    render_pcd,
    get_reprojection_mask,
    define_camera_path,
    process_boundary_mask,
    homogenize_pt)
from new_inpainting.model import SpaceTimeModel
import torch.nn.functional as F
from scipy.spatial import procrustes
import struct

def paint_run(args, name_dir):
    # inpainting config
    config = yaml.load(open(args.config, 'r'), Loader=yaml.FullLoader)

    os.makedirs(config['mesh_folder'], exist_ok=True)
    os.makedirs(config['video_folder'], exist_ok=True)
    os.makedirs(config['depth_folder'], exist_ok=True)

    os.makedirs(config['depth_folder'], exist_ok=True)
    os.makedirs(config['ldi_folder'], exist_ok=True)
    os.makedirs(os.path.join(config['ldi_folder'], 'image'), exist_ok=True)
    os.makedirs(os.path.join(config['ldi_folder'], 'ldi'), exist_ok=True)

    # input folder list
    sample_list = get_MiDaS_samples(config['LST_folder'], config['depth_folder'], config, config['specific'], name_dir=name_dir)
    # normal_canvas, all_canvas = None, None

    # check gpu or cpu
    if isinstance(config["gpu_ids"], int) and (config["gpu_ids"] >= 0):
        device = config["gpu_ids"]
    else:
        device = "cpu"

    print(f"running on device {device}")



    # load model outside the loop
    print(f"Loading edge model at {time.time()}")
    depth_edge_model = Inpaint_Edge_Net(init_weights=True)
    depth_edge_weight = torch.load(config['depth_edge_model_ckpt'],
                                map_location=torch.device(device))
    depth_edge_model.load_state_dict(depth_edge_weight)
    depth_edge_model = depth_edge_model.to(device)
    depth_edge_model.eval()

    print(f"Loading depth model at {time.time()}")
    depth_feat_model = Inpaint_Depth_Net()
    depth_feat_weight = torch.load(config['depth_feat_model_ckpt'],
                                map_location=torch.device(device))
    depth_feat_model.load_state_dict(depth_feat_weight, strict=True)
    depth_feat_model = depth_feat_model.to(device)
    depth_feat_model.eval()
    depth_feat_model = depth_feat_model.to(device)
    print(f"Loading rgb model at {time.time()}")
    rgb_model = Inpaint_Color_Net()
    rgb_feat_weight = torch.load(config['rgb_feat_model_ckpt'],
                                map_location=torch.device(device))
    rgb_model.load_state_dict(rgb_feat_weight)
    rgb_model.eval()
    rgb_model = rgb_model.to(device)
    graph = None
    
    type_check = "" 
    count_type = 0
    # TODO: change length
    #  inpainting
    # for idx in tqdm(range(len(sample_list))):
    for idx in tqdm(range(len(sample_list))):
        depth = None
        sample = sample_list[idx]
        
        print("Current Source ==> ", sample['src_pair_name'])
        mesh_fi = os.path.join(config['mesh_folder'], sample['src_pair_name'] +'.ply')
        image = imageio.imread(sample['ref_img_fi'])

        print(f"Running depth extraction at {time.time()}")

        data, _ = read_pfm(sample['depth_fi'])
        config['output_h'], config['output_w'] = data.shape[:2]
        config['original_h'], config['original_w'] = config['output_h'], config['output_w']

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
            print("Start Running 3D_Photo ...")

            # write ply
            
            # print(f"Writing depth ply (and basically doing everything) at {time.time()}")
            # rt_info = write_ply(image,
            #                   depth,
            #                   sample['int_mtx'],
            #                   mesh_fi,
            #                   config,
            #                   rgb_model,
            #                   depth_edge_model,
            #                   depth_edge_model,
            #                   depth_feat_model)
            
            
            # if rt_info is False:
            #     continue
            
            # rgb_model = None
            # color_feat_model = None
            # depth_edge_model = None
            # depth_feat_model = None
            torch.cuda.empty_cache()
        
        # if config['save_ply'] is True or config['load_ply'] is True:
            # verts, colors, faces, Height, Width, hFov, vFov = read_ply(mesh_fi)
            # exist_pcd = os.listdir(os.path.join(config['ldi_folder'], 'ldi'))
            
            
            # new inpainting
            video_out_folder = os.path.join(args.input_dir, 'out')
            os.makedirs(video_out_folder, exist_ok=True)
            
            model = SpaceTimeModel(args)
            if model.start_step == 0:
                raise Exception('no pretrained model found! please check the model path.')
            
            # img = imageio.imread(sample['ref_img_fi']) / 255.
            rs_img = image
            # rs_img = resize_img(img, 1)
            # sample['depth_fi']
            # my_depth = imageio.imread(os.path.join(config['depth_folder'], '1.png')) / 65535.
            
            rs_depth = depth
            print("+++++++++++++++++++")
            print(depth)
            # dpt = median_filter(dpt, size=5)
            # dpt = 1. / np.maximum(dpt, 1e-2)
            
            
            # rs_depth = resize_img(dpt,1)
            rs_depth = torchvision.transforms.ToTensor()(rs_depth).float()[None]
            rs_img = torchvision.transforms.ToTensor()(rs_img).float()[None]
            # depth_bins = get_depth_bins(depth=rs_depth)
            
            device = "cuda:{}".format(args.local_rank)
            # kernel = torch.ones(5, 5, device="cuda:{}".format(args.local_rank))
            inpainter = Inpainter(args)
            scale_shift = torch.tensor([1., 0.]).float()[None][0]
            rs_depth = apply_scale_shift(rs_depth, scale_shift[0], scale_shift[1])
            rgba_layers, depth_layers, mask_layers = inpainter.sequential_inpainting(rs_img, rs_depth)
            
            
           
            
            
            
            h, w = config['original_h'], config['original_w']
            coord1 = get_coord_grids_pt(h, w, device=device).float()
            print("[][][][][][][][][][][][]")
            print(coord1)
            
            
            intrinsics = torch.from_numpy(sample['int_mtx'])
            # intrinsics = np.array([[max(h, w), 0, w // 2],
            #                [0, max(h, w), h // 2],
            #                [0, 0, 1]])
            
            # a = np.array([[max(h, w), 0, w // 2],
            #                [0, max(h, w), h // 2],
            #                [0, 0, 1]])
            
            
         
            
            # intrinsics = torch.from_numpy(intrinsics).float()[None]
            intrinsics = intrinsics.cuda()
            coord1 = coord1.cuda()
            rs_depth = rs_depth.cuda()
            
            # pts1 = unproject_pts_pt(intrinsics, coord1.reshape(-1, 2), rs_depth.flatten())
            
            depth_layers = apply_scale_shift(depth_layers, scale_shift[0], scale_shift[1])
            print("*******************")
            print(depth_layers.shape)
            print(rgba_layers.shape)
            
            num_layers = len(rgba_layers)

            all_pts = []
            all_rgbas = []
            all_feats = []
            all_masks = []
            all_pts = []
            all_rgbas = []
            all_feats = []
            all_masks = []
            
            all_depth = []
            
            coord = []

            for i in range(num_layers):
                alpha_i = rgba_layers[i][:, -1] > 0.5
                rgba_i = rgba_layers[i]
                mask_i = mask_layers[i]
                pts1_i = unproject_pts_pt(intrinsics, coord1.reshape(-1, 2), depth_layers[i].flatten())
                pts1_i = pts1_i.reshape(1, h, w, 3)
                all_pts.append(pts1_i[alpha_i])
                all_rgbas.append(rgba_i.permute(0, 2, 3, 1)[alpha_i])
                all_masks.append(mask_i.permute(0, 2, 3, 1)[alpha_i])
                
                all_depth.append(depth_layers[i].permute(0, 2, 3, 1)[alpha_i])
                print("/////////////////")
                print(depth_layers[i].permute(0, 2, 3, 1)[alpha_i].shape)
                print(rgba_i.permute(0, 2, 3, 1))
                print(coord.append(coord1.cpu().numpy()))
                print(torch.tensor(coord.append(coord1)).shape)
                # print(torch.stack(coord.append(coord1)).shape)
                print("......")
                print(coord1.permute(0, 2, 1)[alpha_i])
                print("......")
                # print((homogenize_pt(coord1.reshape(-1, 2)).T*depth_layers[i].flatten().reshape(1, -1)).T)
                

            print(all_depth[0].shape)
            print(all_pts[0].shape)
            all_pts = torch.cat(all_pts)
            all_rgbas = torch.cat(all_rgbas)
            all_masks = torch.cat(all_masks)
            all_depth = torch.cat(all_depth)
            
            
  
            
            # all_side_ids = torch.zeros_like(all_masks.squeeze(), dtype=torch.long)
            
            # print(all_side_ids.shape)
            
            all_pts = all_pts.cpu().numpy()
            all_rgbas = all_rgbas[:, :3]
            all_rgbas = all_rgbas.cpu().numpy()
            all_rgbas = cv2.normalize(all_rgbas, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)
            
            all_depth = all_depth.cpu().numpy()
            print("=================")
            print(all_pts.shape)
            print(all_pts[:, 0].max())
            print(all_rgbas.shape)
            print(all_depth.shape)
            
           
            
            
            # print(f"Writing LDI (and basically doing everything) at {time.time()}")
            # xyz, rgb, image = write_ldi(image,
            #                         depth,
            #                         sample['int_mtx'],
            #                         config,
            #                         rgb_model,
            #                         depth_edge_model,
            #                         depth_edge_model,
            #                         depth_feat_model)

            # h, w = config['original_h'], config['original_w']
            # print('original height {:d}, width {:d}'.format(h, w))
            # ph, pw = image.shape[:2]
            # print('outpainted height {:d}, width {:d}'.format(ph, pw))
            # y = xyz[:, 0] - (ph - h) // 2
            # x = xyz[:, 1] - (pw - w) // 2
            # xyz[:, 0], xyz[:, 1] = x, y
            # xyz[:, -1] *= -1
            
            # print("++++++++++++++")
            # print(xyz.shape)
            # print(rgb.shape)
            # print(xyz[..., 2:].shape)
            # print(xyz[:,1].max())

            # mtx1, mtx2, disparity = procrustes(all_pts, xyz)
            # print(round(disparity))
            
            
            # h, w = config['original_h'], config['original_w']
            # print('original height {:d}, width {:d}'.format(h, w))
            # ph, pw = image.shape[:2]
            # print('outpainted height {:d}, width {:d}'.format(ph, pw))
            # y = all_pts[:, 0] - (ph - h) // 2
            # x = all_pts[:, 1] - (pw - w) // 2
            # all_pts[:, 0], all_pts[:, 1] = x, y
            # all_pts[:,-1] *= -1
            
            # coordinates = coord1.reshape(-1, 2).cpu().numpy()
            # coordinates = coord1.cpu().numpy()
            # coordinates = coordinates[:,:,0]
            # coordinates = np.reshape(coordinates, (-1, 3))
            coordinates = get_coord_grids_pt(h, w, device=device).float()
            print(coordinates.shape)
            print(all_depth.shape)
            print(num_layers)
            
            out = {'uv': coordinates[..., :2].astype(np.int16), 
                'z': all_depth.astype(np.float32), 
                'rgb': all_rgbas, 
                'h': h, 
                'w': w, 
                'full_h': image.shape[0], 
                'full_w': image.shape[1], 
                'fov': 60}
            
            type_check = sample['src_pair_name']
            print(type_check)
            # sio.savemat(os.path.join(config['ldi_folder'], 'ldi', '{:s}.mat'.format(sample['src_pair_name'])), out, do_compression=True)
            # cv2.imwrite(os.path.join(config['ldi_folder'], 'image', '{:s}.png'.format(sample['src_pair_name'])), image[..., ::-1])
            sio.savemat(os.path.join(config['ldi_folder'], 'ldi', '{:s}.mat'.format(type_check)), out, do_compression=True)
            cv2.imwrite(os.path.join(config['ldi_folder'], 'image', '{:s}.png'.format(type_check)), image[..., ::-1])
            
            return 0
            
            
            # pcd = o3d.geometry.PointCloud()
            # pcd.points = o3d.utility.Vector3dVector(all_pts)
            # o3d.io.write_point_cloud("./picture_mesh.ply", pcd)
            
            
            # print("\\\\\\\\\\\\\\\\\\\\")
            # print(xyz.max())
            # print(xyz.min())
            
            
            
            # new render
            # num_frames = [60, 60, 60, 90]
            # video_paths = ['up-down', 'zoom-in', 'side', 'circle']
            # Ts = [
            #     define_camera_path(num_frames[0], 0., -0.08, 0., path_type='double-straight-line', return_t_only=True),
            #     define_camera_path(num_frames[1], 0., 0., -0.24, path_type='straight-line', return_t_only=True),
            #     define_camera_path(num_frames[2], -0.09, 0, -0, path_type='double-straight-line', return_t_only=True),
            #     define_camera_path(num_frames[3], -0.04, -0.04, -0.09, path_type='circle', return_t_only=True),
            # ]
            # crop = 32
            # # tgt_intrinsic = torch.from_numpy(sample['int_mtx']).float()[None]

            # for j, T in enumerate(Ts):
            #     T = torch.from_numpy(T).float().to(device)
            #     time_steps = np.linspace(0, 1, num_frames[j])
            #     frames = []
            #     for i, t_step in tqdm(enumerate(time_steps), total=len(time_steps),
            #                         desc='generating video of {} camera trajectory'.format(video_paths[j])):
            #         pred_img, _, meta = render_pcd(all_pts, all_pts,
            #                                              all_rgbas, all_rgbas,
            #                                              all_feats, all_feats,
            #                                              all_masks, all_side_ids,
            #                                              None, T[i], 0, args, h, w, intrinsics, model, device)
            #         frame = (255. * pred_img.detach().cpu().squeeze().permute(1, 2, 0).numpy()).astype(np.uint8)
            #         # mask out fuzzy image boundaries due to no outpainting
            #         img_boundary_mask = (meta['acc'] > 0.5).detach().cpu().squeeze().numpy().astype(np.uint8)
            #         img_boundary_mask_cleaned = process_boundary_mask(img_boundary_mask)
            #         frame = frame * img_boundary_mask_cleaned[..., None]
            #         frame = frame[crop:-crop, crop:-crop]
            #         frames.append(frame)

            #     root = 'video_new'
            #     os.makedirs(root, exist_ok=True)
            #     save_name = args.name + '_' + args.motion
            #     save_path = os.path.join(root, save_name)
                
            #     # video_out_file = os.path.join(video_out_folder, '{}_{}-{}-{}.mp4'.format(
            #     #     video_paths[j], scene_id, frame_id1, frame_id2))

            #     video_out_file = os.path.join(root, '{}_{}.mp4'.format(
            #         video_paths[j], save_name))
            #     imageio.mimwrite(video_out_file, frames, fps=25, quality=8)

            #     print('space-time videos have been saved in {}.'.format(root))
                
                
                
            #     return 0

            
            
 
            
            
            
            # input_mesh, xy2depth, image, depth = create_mesh(depth, image, sample['int_mtx'], config)
            
            # out = {'uv': all_pts[..., :2].astype(np.int16), 
            #     'z': all_pts[..., 2:].astype(np.float32), 
            #     'rgb': all_rgbas, 
            #     'h': h, 
            #     'w': w, 
            #     'full_h': image.shape[0], 
            #     'full_w': image.shape[1], 
            #     'fov': 60}
            
            # type_check = sample['src_pair_name']
            # print(type_check)
            # # sio.savemat(os.path.join(config['ldi_folder'], 'ldi', '{:s}.mat'.format(sample['src_pair_name'])), out, do_compression=True)
            # # cv2.imwrite(os.path.join(config['ldi_folder'], 'image', '{:s}.png'.format(sample['src_pair_name'])), image[..., ::-1])
            # sio.savemat(os.path.join(config['ldi_folder'], 'ldi', '{:s}.mat'.format(type_check)), out, do_compression=True)
            # cv2.imwrite(os.path.join(config['ldi_folder'], 'image', '{:s}.png'.format(type_check)), image[..., ::-1])
            
            # torch.cuda.empty_cache()
            
            return 0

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
            
            print("i donnnnnnnnt understand!!!!!!!!!!!!")
            # if(type_check != "" and type_check == sample['src_pair_name']):
            #     count_type += 1
            #     type_check+="_"
            #     type_check+= str(count_type)
            # else:
            #     count_type = 0
            # if(type_check == ""):
                # type_check = sample['src_pair_name']
            type_check = sample['src_pair_name']
            print(type_check)
            # sio.savemat(os.path.join(config['ldi_folder'], 'ldi', '{:s}.mat'.format(sample['src_pair_name'])), out, do_compression=True)
            # cv2.imwrite(os.path.join(config['ldi_folder'], 'image', '{:s}.png'.format(sample['src_pair_name'])), image[..., ::-1])
            sio.savemat(os.path.join(config['ldi_folder'], 'ldi', '{:s}.mat'.format(type_check)), out, do_compression=True)
            cv2.imwrite(os.path.join(config['ldi_folder'], 'image', '{:s}.png'.format(type_check)), image[..., ::-1])
            
            torch.cuda.empty_cache()



        # print(f"Making video at {time.time()}")
        # videos_poses, video_basename = copy.deepcopy(sample['tgts_poses']), sample['tgt_name']
        # top = (config.get('original_h') // 2 - sample['int_mtx'][1, 2] * config['output_h'])
        # left = (config.get('original_w') // 2 - sample['int_mtx'][0, 2] * config['output_w'])
        # down, right = top + config['output_h'], left + config['output_w']
        # border = [int(xx) for xx in [top, down, left, right]]
        # normal_canvas, all_canvas = output_3d_photo(verts.copy(), colors.copy(), faces.copy(), copy.deepcopy(Height), copy.deepcopy(Width), copy.deepcopy(hFov), copy.deepcopy(vFov),
        #                     copy.deepcopy(sample['tgt_pose']), sample['video_postfix'], copy.deepcopy(sample['ref_pose']), copy.deepcopy(config['video_folder']),
        #                     image.copy(), copy.deepcopy(sample['int_mtx']), config, image,
        #                     videos_poses, video_basename, config.get('original_h'), config.get('original_w'), border=border, depth=depth, normal_canvas=normal_canvas, all_canvas=all_canvas,
        #                     mean_loc_depth=mean_loc_depth)