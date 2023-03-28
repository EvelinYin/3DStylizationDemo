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
    apply_scale_shift)
from new_inpainting.model import SpaceTimeModel
import time
import torchvision.utils as vutils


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
    print(config['style_folder'])
    print(config['depth_folder'])
    sample_list = get_MiDaS_samples(config['style_folder'], config['depth_folder'], config, config['specific'], name_dir=name_dir)
    
    # normal_canvas, all_canvas = None, None

    # check gpu or cpu
    if isinstance(config["gpu_ids"], int) and (config["gpu_ids"] >= 0):
        device = config["gpu_ids"]
    else:
        device = "cpu"

    print(f"running on device {device}")
    
    type_check = "" 
    count_type = 0
    # TODO: change length
    #  inpainting
    # for idx in tqdm(range(len(sample_list))):
    
    
      # load model outside the loop
    # print(f"Loading edge model at {time.time()}")
    # depth_edge_model = Inpaint_Edge_Net(init_weights=True)
    # depth_edge_weight = torch.load(config['depth_edge_model_ckpt'],
    #                             map_location=torch.device(device))
    # depth_edge_model.load_state_dict(depth_edge_weight)
    # depth_edge_model = depth_edge_model.to(device)
    # depth_edge_model.eval()

    # print(f"Loading depth model at {time.time()}")
    # depth_feat_model = Inpaint_Depth_Net()
    # depth_feat_weight = torch.load(config['depth_feat_model_ckpt'],
    #                             map_location=torch.device(device))
    # depth_feat_model.load_state_dict(depth_feat_weight, strict=True)
    # depth_feat_model = depth_feat_model.to(device)
    # depth_feat_model.eval()
    # depth_feat_model = depth_feat_model.to(device)
    # print(f"Loading rgb model at {time.time()}")
    # rgb_model = Inpaint_Color_Net()
    # rgb_feat_weight = torch.load(config['rgb_feat_model_ckpt'],
    #                             map_location=torch.device(device))
    # rgb_model.load_state_dict(rgb_feat_weight)
    # rgb_model.eval()
    # rgb_model = rgb_model.to(device)
    # graph = None
    
    # type_check = "" 
    # count_type = 0
    
    
    
    t0 = time.time()
    io_time = 0
    
    for idx in tqdm(range(len(sample_list))):
        t2 = time.time()
        depth = None
        sample = sample_list[idx]
        
        print("Current Source ==> ", sample['src_pair_name'])
        mesh_fi = os.path.join(config['mesh_folder'], sample['src_pair_name'] +'.ply')
        image = imageio.imread(sample['ref_img_fi'])
        

        print(f"Running depth extraction at {time.time()}")

        data, _ = read_pfm(sample['depth_fi'])
        
        
        # with open('depth_data.txt', 'w') as fp:
        #     for sublist in depth_png:
        #         if sublist is not None:    # filter out None items
        #             print(*sublist, file=fp)
        
        config['output_h'], config['output_w'] = data.shape[:2]
        config['original_h'], config['original_w'] = config['output_h'], config['output_w']

        if image.ndim == 2:
            image = image[..., None].repeat(3, -1)
        if np.sum(np.abs(image[..., 0] - image[..., 1])) == 0 and np.sum(np.abs(image[..., 1] - image[..., 2])) == 0:
            config['gray_image'] = True
        else:
            config['gray_image'] = False
        
        
        image = cv2.resize(image, (config['output_w'], config['output_h']), interpolation=cv2.INTER_NEAREST)
        
                    
        depth, disp= read_MiDaS_depth(sample['depth_fi'], 3.0, config['output_h'], config['output_w'])
        
        
        # TODO: delete
        test_layer_d = imageio.imread("."+sample['depth_fi'].split(".")[1]+".png") / 65535.
        test_layer_d = median_filter(test_layer_d, size=5)
        test_layer_d = 1. / np.maximum(test_layer_d, 1e-2)
              

        #TODO: check if able to convert disp_og into three dimension       
        # disp_og = depth / depth.max()
        # disp_og *= (255.0/disp_og.max())
        # disp_og = disp_og.astype(np.uint8)
        cv2.imwrite(os.path.join('./layered_depth', 'disparity.png'), cv2.normalize(disp, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F))
        depth_png = cv2.normalize(disp, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)
        
        
        # with open('depth_readed.txt', 'w') as fp:
        #     for sublist in depth_png:
        #         if sublist is not None:    # filter out None items
        #             print(*sublist, file=fp)
        
        
        mean_loc_depth = depth[depth.shape[0]//2, depth.shape[1]//2]

        if not(config['load_ply'] is True and os.path.exists(mesh_fi)):
            vis_photos, vis_depths = sparse_bilateral_filtering(depth.copy(), image.copy(), config, num_iter=config['sparse_iter'], spdb=False)
            
            depth = vis_depths[-1]
            model = None
            torch.cuda.empty_cache()
            print("Start Running 3D_Photo ...")
            t3 = time.time()
            io_time+=(t3-t2)
            
            
            # old inpainting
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
            # out = {'uv': xyz[..., :2].astype(np.int16), 
            #     'z': xyz[..., 2:].astype(np.float32), 
            #     'rgb': rgb, 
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
            
            # new inpainting
            
            video_out_folder = os.path.join(args.input_dir, 'out')
            os.makedirs(video_out_folder, exist_ok=True)
            
            model = SpaceTimeModel(args)
            if model.start_step == 0:
                raise Exception('no pretrained model found! please check the model path.')
            
            rs_img = image    
            rs_depth = depth

     
            rs_depth = torchvision.transforms.ToTensor()(rs_depth).float()[None]
            rs_img = torchvision.transforms.ToTensor()(rs_img).float()[None]

            
            
            device = "cuda:{}".format(args.local_rank)
            
            # img_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            sobel_x = cv2.Sobel(depth_png, cv2.CV_64F, 1, 0, ksize=5) # X kernel
            sobel_y = cv2.Sobel(depth_png, cv2.CV_64F, 0, 1, ksize=5) # Y kernel  
            
            abs_grad_x = cv2.convertScaleAbs(sobel_x)
            abs_grad_y = cv2.convertScaleAbs(sobel_y)
        
            edges = cv2.addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0)
            print("sobelllllllllllllllllll")
            print(edges.max())
            print(edges.min())
            
            cv2.imwrite('edge_k5.png', edges)
            
            
            # normalized edges
            # edges_norm = np.divide(edges,255)
            
            # edges_norm = edges / edges.max()
            # depth_norm = depth_png / depth_png.max()
            # edge_resp = np.multiply(edges_norm, depth_norm)
            
            
            # edge_thd = np.quantile(edge_resp, .95)
            edge_thd = np.quantile(edges, .95)
            print(edge_thd)
            # edge_thd = 123
            edges = edges >= edge_thd
            print("edge mask shape @@@@@@@@@@@@@@@@")
            print(edges.shape)
            
            
            # with open('edges_sobel.txt', 'w') as fp:
            #     for sublist in edges:
            #         if sublist is not None:    # filter out None items
            #             print(*sublist, file=fp)
            
            edges = torchvision.transforms.ToTensor()(edges).float()[None].cuda()
            depth_png = torchvision.transforms.ToTensor()(depth_png ).float()[None].cuda()
            # edges, _ = edges.min(dim=1)
            # edges_norm, _ = edges_norm.min(dim=1)
            print(edges.shape)
            
           
            inpainter = Inpainter(args)
            scale_shift = torch.tensor([1., 0.]).float()[None][0]
            rs_depth = apply_scale_shift(rs_depth, scale_shift[0], scale_shift[1])
            
            # layered_depth = depth
            # # print(test_dd.shape)
            # # layered_depth = (test_dd.permute(0, 2, 3, 1)[0, :, :, 0]).cpu().numpy()
            # # layered_depth = (tmp_d.permute(0, 2, 3, 1)[0, :, :, 0]*alpha_i[0, :, :]).cpu().numpy()
            # # layered_depth = ((2**(8*2))-1) * (layered_depth - layered_depth.min()) / (layered_depth.max() - layered_depth.min())
            # layered_depth = ((2**(8*2))-1) * (layered_depth - layered_depth.min()) / (layered_depth.max() - layered_depth.min())
            # cv2.imwrite(os.path.join('./layered_depth', 'test_dd.png'), layered_depth.astype("uint16"))
            
            # TODO: delete!
            test_layer_d = resize_img(test_layer_d, 1)
            test_layer_d = torchvision.transforms.ToTensor()(test_layer_d).float()[None].cuda()
            rs_depth = test_layer_d
            
            
            rgba_layers, depth_layers, mask_layers = inpainter.sequential_inpainting(rs_img, rs_depth, edges, depth_png)

            h, w = config['original_h'], config['original_w']
            coord1 = get_coord_grids_pt(h, w, device=device).float()
        
            
            
            intrinsics = torch.from_numpy(sample['int_mtx'])

            intrinsics = intrinsics.cuda()
            coord1 = coord1.cuda()
            rs_depth = rs_depth.cuda()

            
            depth_layers = apply_scale_shift(depth_layers, scale_shift[0], scale_shift[1])
            
            
            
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
            
            all_coord = []
            
            coord = []
            coord.append(coord1)
            coord = torch.stack(coord)
            print(num_layers)
            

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
                all_coord.append(coord[alpha_i])
                
                # save layered depth
                
                
                tmp_d = 1. / depth_layers[i]
                
                tmp_d = (tmp_d[0, 0, :, :]* alpha_i[0, :, :]).cpu().numpy()
                tmp_d = cv2.normalize(tmp_d, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)
                print(tmp_d.max())
                print(tmp_d.min())
                # tmp_d = tmp_d * alpha_i[0, :, :].cpu().numpy()
                
                # print((depth_layers[i].permute(0, 2, 3, 1)[0, :, :, 0]*alpha_i[0, :, :]).cpu().numpy().shape)
                # layered_depth = (depth_layers[i].permute(0, 2, 3, 1)[0, :, :, 0]*alpha_i[0, :, :]).cpu().numpy()
                cv2.imwrite(os.path.join('./layered_depth', 'layer_inpainted', '{:s}.png'.format(str(i))), tmp_d)
                
                tmp_r = ((rgba_i*alpha_i).permute(0, 2, 3, 1)[0]).cpu().numpy()
                tmp_r = cv2.normalize(tmp_r, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)
                imageio.imwrite(os.path.join('./layered_depth/rgb_inpainted', '{:s}.png'.format(str(i))), tmp_r) 
                
                

            
            
            all_pts = torch.cat(all_pts)
            all_rgbas = torch.cat(all_rgbas)
            all_masks = torch.cat(all_masks)
            all_depth = torch.cat(all_depth)
            all_coord = torch.cat(all_coord)

            
            all_pts = all_pts.cpu().numpy()
            all_rgbas = all_rgbas[:, :3]
            all_rgbas = all_rgbas.cpu().numpy()
            all_rgbas = cv2.normalize(all_rgbas, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)
            
            
            all_depth = all_depth.cpu().numpy()     
            all_coord = all_coord.cpu().numpy()
            
            
           
            
            out = {'uv': all_coord[..., :2].astype(np.int16), 
                'z': all_depth.astype(np.float32), 
                'rgb': all_rgbas, 
                'h': h, 
                'w': w, 
                'full_h': image.shape[0], 
                'full_w': image.shape[1], 
                'fov': 60}
            
            type_check = sample['src_pair_name']

            # sio.savemat(os.path.join(config['ldi_folder'], 'ldi', '{:s}.mat'.format(sample['src_pair_name'])), out, do_compression=True)
            # cv2.imwrite(os.path.join(config['ldi_folder'], 'image', '{:s}.png'.format(sample['src_pair_name'])), image[..., ::-1])
            sio.savemat(os.path.join(config['ldi_folder'], 'ldi', '{:s}.mat'.format(type_check)), out, do_compression=True)
            cv2.imwrite(os.path.join(config['ldi_folder'], 'image', '{:s}.png'.format(type_check)), image[..., ::-1])
            torch.cuda.empty_cache()
            
    torch.cuda.synchronize()
    t1 = time.time()
    avg_t = (t1-t0-io_time)/len(sample_list)
    print('Inpainting average process time: {:1f}'.format(avg_t))
    
    
    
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