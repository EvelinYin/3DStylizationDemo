import torch
from kornia.filters import gaussian_blur2d
from .morphology import opening, erosion, dilation
from .networks.inpainting_nets import Inpaint_Depth_Net, Inpaint_Color_Net
from .utils import masked_median_blur
from .depth_layering import get_depth_bins
import cv2
import torchvision
import numpy as np
import os
import imageio

# method from data_utils.py
def resize_img(img, ds_factor, w_out=None, h_out=None):
    h, w = img.shape[:2]
    if w_out is None and h_out is None:
        if ds_factor == 1:
            return img
        if ds_factor > 1:
            interpolation_method = cv2.INTER_LINEAR
        else:
            interpolation_method = cv2.INTER_AREA
        img = cv2.resize(img, (int(w*ds_factor), int(h*ds_factor)), interpolation=interpolation_method)
    else:
        if w_out > w:
            interpolation_method = cv2.INTER_LINEAR
        else:
            interpolation_method = cv2.INTER_AREA
        img = cv2.resize(img, (int(w_out), int(h_out)), interpolation=interpolation_method)
    return img

def refine_near_depth_discontinuity(depth, alpha, kernel_size=11, edges=None):
    '''
    median filtering the depth discontinuity boundary
    '''
    depth = depth * alpha
    depth_median_blurred = masked_median_blur(depth, alpha, kernel_size=kernel_size) * alpha
    alpha_eroded = erosion(alpha, kernel=torch.ones(kernel_size, kernel_size).to(alpha.device), engine = 'convolution', edge_i = edges)
    # if(edges != None):
    #     alpha_eroded = (1. - alpha_eroded) * edges
    #     alpha_eroded = 1. - alpha_eroded
    depth[alpha_eroded == 0] = depth_median_blurred[alpha_eroded == 0]
    return depth


def define_inpainting_bbox(alpha, border=40):
    '''
    define the bounding box for inpainting
    :param alpha: alpha map [1, 1, h, w]
    :param border: the minimum distance from a valid pixel to the border of the bbox
    :return: [1, 1, h, w], a 0/1 map that indicates the inpainting region
    '''
    assert alpha.ndim == 4 and alpha.shape[:2] == (1, 1)
    x, y = torch.nonzero(alpha)[:, -2:].T
    h, w = alpha.shape[-2:]
    row_min, row_max = x.min(), x.max()
    col_min, col_max = y.min(), y.max()
    out = torch.zeros_like(alpha)
    x0, x1 = max(row_min - border, 0), min(row_max + border, h - 1)
    y0, y1 = max(col_min - border, 0), min(col_max + border, w - 1)
    out[:, :, x0:x1, y0:y1] = 1
    return out


class Inpainter():
    def __init__(self, args, device='cuda'):
        self.args = args
        self.device = device
        print("Loading depth model...")
        depth_feat_model = Inpaint_Depth_Net()
        depth_feat_weight = torch.load('inpainting_ckpts/depth-model.pth', map_location=torch.device(device))
        depth_feat_model.load_state_dict(depth_feat_weight)
        depth_feat_model = depth_feat_model.to(device)
        depth_feat_model.eval()
        self.depth_feat_model = depth_feat_model.to(device)
        print("Loading rgb model...")
        rgb_model = Inpaint_Color_Net()
        rgb_feat_weight = torch.load('inpainting_ckpts/color-model.pth', map_location=torch.device(device))
        rgb_model.load_state_dict(rgb_feat_weight)
        rgb_model.eval()
        self.rgb_model = rgb_model.to(device)

        # kernels
        self.context_erosion_kernel = torch.ones(10, 10).to(self.device)
        self.alpha_kernel = torch.ones(3, 3).to(self.device)

    @staticmethod
    def process_depth_for_network(depth, context, log_depth=True):
        if log_depth:
            log_depth = torch.log(depth + 1e-8) * context
            mean_depth = torch.mean(log_depth[context > 0])
            zero_mean_depth = (log_depth - mean_depth) * context
        else:
            zero_mean_depth = depth
            mean_depth = 0
        return zero_mean_depth, mean_depth

    @staticmethod
    def deprocess_depth(zero_mean_depth, mean_depth, log_depth=True):
        if log_depth:
            depth = torch.exp(zero_mean_depth + mean_depth)
        else:
            depth = zero_mean_depth
        return depth

    def inpaint_rgb(self, holes, context, context_rgb, edge):
        # inpaint rgb
        with torch.no_grad():
            inpainted_rgb = self.rgb_model.forward_3P(holes, context, context_rgb, edge,
                                                      unit_length=128, cuda=self.device)
        inpainted_rgb = inpainted_rgb.detach() * holes + context_rgb
        inpainted_a = holes + context
        inpainted_a = opening(inpainted_a, self.alpha_kernel)
        inpainted_rgba = torch.cat([inpainted_rgb, inpainted_a], dim=1)
        return inpainted_rgba

    def inpaint_depth(self, depth, holes, context, edge, depth_range):
        zero_mean_depth, mean_depth = self.process_depth_for_network(depth, context)
        with torch.no_grad():
            inpainted_depth = self.depth_feat_model.forward_3P(holes, context, zero_mean_depth, edge,
                                                               unit_length=128, cuda=self.device)
        inpainted_depth = self.deprocess_depth(inpainted_depth.detach(), mean_depth)
        inpainted_depth[context > 0.5] = depth[context > 0.5]
        inpainted_depth = gaussian_blur2d(inpainted_depth, (3, 3), (1.5, 1.5))
        inpainted_depth[context > 0.5] = depth[context > 0.5]
        # if the inpainted depth in the background is smaller that the foreground depth,
        # then the inpainted content will mistakenly occlude the foreground.
        # Clipping the inpainted depth in this situation.
        mask_wrong_depth_ordering = inpainted_depth < depth
        inpainted_depth[mask_wrong_depth_ordering] = depth[mask_wrong_depth_ordering] * 1.01
        inpainted_depth = torch.clamp(inpainted_depth, min=min(depth_range)*0.9)
        return inpainted_depth

    def sequential_inpainting(self, rgb, depth, edges, disp):
        '''
        :param rgb: [1, 3, H, W]
        :param depth: [1, 1, H, W]
        :return: rgba_layers: [N, 1, 3, H, W]: the inpainted RGBA layers
                 depth_layers: [N, 1, 1, H, W]: the inpainted depth layers
                 mask_layers:  [N, 1, 1, H, W]: the original alpha layers (before inpainting)
        '''
        
        
 
        depth = depth.cuda()
        rgb=rgb.cuda()
     
        
        
        depth_bins = get_depth_bins(depth, num_bins=3)
        
        
        
        

        num_bins = len(depth_bins) - 1
        
                # save layered depth
        
        for i in range(num_bins):
            alpha_i = (depth >= depth_bins[i]) * (depth < depth_bins[i+1])
            alpha_i = alpha_i.float()
            tmp_d = 1. / depth
            tmp_d = tmp_d[0, 0, :, :].cpu().numpy()
            tmp_d = cv2.normalize(tmp_d, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)
            tmp_d = tmp_d * alpha_i[0, 0, :, :].cpu().numpy()
            cv2.imwrite(os.path.join('./layered_depth', 'layer_og', '{:s}.png'.format(str(i))), tmp_d)
            
            all_rgbas = ((rgb*alpha_i).permute(0, 2, 3, 1)[0]).cpu().numpy()
            all_rgbas = cv2.normalize(all_rgbas, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)
            imageio.imwrite(os.path.join('./layered_depth/rgbs', '{:s}.png'.format(str(i))), all_rgbas) 
                

        
        print(">>>>>>>>>>>>--------")
        print(depth_bins)
        print(rgb.shape)
        print(edges.shape)
        
        # edges = edges * edges_norm
        # thd = torch.quantile(edges_norm, 0.95)
        # print(thd)
        # edges_norm = edges*edges_norm
        
        
        test = torch.tensor([254]).cuda()
        test = test.repeat(edges.shape[2], edges.shape[3])
        ones = torch.tensor([1]).cuda()
        test = test*edges
        test = test+ones
        print("============+++++========")
        print(test.max())
        print(test.min())
        print(test.shape)
        cv2.imwrite(os.path.join('./context_holes', 'edges_mask.png'), test[0][0].cpu().numpy())
        
        # TODO: mulyiply edges with norm edges
        # edges = erosion(edges, torch.ones(3, 3).to(self.device), engine = 'convolution', min_to_max=True)
        edges = dilation(edges, torch.ones(10, 10).to(self.device), engine = 'convolution')
        print("aiheihehehahahahahahahahah")
        print(edges.max())
        print(edges.min())
        # cv2.imwrite('edge_k5.png', edges)
        
        test = torch.tensor([254]).cuda()
        test = test.repeat(edges.shape[2], edges.shape[3])
        ones = torch.tensor([1]).cuda()
        test = test*edges
        test = test+ones
        print("============+++++========")
        print(test.max())
        print(test.min())
        print(test.shape)
        
        cv2.imwrite(os.path.join('./context_holes', 'dedge_mask.png'), test[0][0].cpu().numpy())
        
        edges = 1. - edges
        
     

        
        
        
        # edges = dilation(edges, self.context_erosion_kernel, engine = 'convolution')
        
   
        
      
        
        
        
        # uint8_depth = np.uint8(depth.cpu().numpy()[0][0])
        
        # with open('depth_uint8.txt', 'w') as fp:
        #     for sublist in uint8_depth:
        #         if sublist is not None:    # filter out None items
        #             print(*sublist, file=fp)
        
        # edges = cv2.Canny(image=uint8_depth, threshold1=1, threshold2=100)
        # cv2.imwrite('edge.png', edges)
        # edges = edges == 255
        # edges = torchvision.transforms.ToTensor()(edges).float()[None].cuda()
        # print(edges)
    
        
        rgba_layers = []
        depth_layers = []
        mask_layers = []
        

        for i in range(num_bins):
            alpha_i = (depth >= depth_bins[i]) * (depth < depth_bins[i+1])
            alpha_i = alpha_i.float()

            edge_i = edges * alpha_i
            

            if i == 0:
                rgba_i = torch.cat([rgb*alpha_i, alpha_i], dim=1)
                rgba_layers.append(rgba_i)
                
                print(rgba_i.shape)
                # all_rgbas = rgba_i[:, :3]
                # all_rgbas = (rgba_i.permute(0, 2, 3, 1)).cpu().numpy()
                # all_rgbas = all_rgbas[0, :, :, :3]
                all_rgbas = ((rgb*alpha_i).permute(0, 2, 3, 1)[0]).cpu().numpy()
                all_rgbas = cv2.normalize(all_rgbas, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)
                imageio.imwrite(os.path.join('./layered_depth/rgb_eroded', 'color_0.png'), all_rgbas) 
                # cv2.imwrite(os.path.join('./layered_depth', 'color_0.png'), all_rgbas)
                
                depth_i = refine_near_depth_discontinuity(depth, alpha_i, edges= edge_i)
                depth_layers.append(depth_i)
                mask_layers.append(alpha_i)
                pre_alpha = alpha_i.bool()
                pre_inpainted_depth = depth * alpha_i
                
                
                # tmp_d = 1. / depth
                # tmp_d = tmp_d[0, 0, :, :].cpu().numpy()
                # tmp_d = cv2.normalize(tmp_d, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)
                # tmp_d = tmp_d * alpha_i[0, 0, :, :].cpu().numpy() * depth_i[0, 0, :, :].float().cpu().numpy()
                
                # cv2.imwrite(os.path.join('./layered_depth', 'layer_erosion', '{:s}.png'.format(str(i))), tmp_d)
                
                
                # green = torch.tensor([[0, 250, 68]]).cuda()
                # green = green.repeat(alpha_i_eroded.shape[2], alpha_i_eroded.shape[3], 1)
                # # print(green.shape)
                # rgb_filter = ((1. - alpha_i) + alpha_i_eroded)
                # rgb_filter = (rgb*(1. - rgb_filter)).permute(0, 2, 3, 1)[0]
                # rgb_filter = (rgb_filter!=0).float()
                # rgb_filter_rev = 1. - rgb_filter
                # green = (rgb_filter * green).cpu().numpy()
                # all_rgbas = cv2.normalize(all_rgbas, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)      
                # print("====")
                # t = all_rgbas * rgb_filter_rev.cpu().numpy()
                # all_rgbas = t + green
                # print(all_rgbas.shape)
                # imageio.imwrite(os.path.join('./layered_depth/rgbs', '{:s}.png'.format(str(i))), all_rgbas) 
            else:
                
                alpha_i_eroded = erosion(alpha_i, self.context_erosion_kernel, engine = 'convolution', edge_i = edge_i)
                print("23333333333333666666666")
                print((depth >= depth_bins[i]).shape)
                if alpha_i_eroded.sum() < 10:
                    continue
                
                all_rgbas = ((rgb*alpha_i_eroded).permute(0, 2, 3, 1)[0]).cpu().numpy()
                all_rgbas = cv2.normalize(all_rgbas, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)
                imageio.imwrite(os.path.join('./layered_depth/rgb_eroded', '{:s}.png'.format(str(i))), all_rgbas) 
                
                context = erosion((depth >= depth_bins[i]).float(), self.context_erosion_kernel, engine = 'convolution', edge_i= edge_i)
               
                
                test = torch.tensor([254]).cuda()
                test = test.repeat(context.shape[2], context.shape[3])
                ones = torch.tensor([1]).cuda()
                test = test*edge_i
                test = test+ones
                # print("============+++++========")
                # print(test.max())
                # print(test.min())
                # print(test.shape)
                
                cv2.imwrite(os.path.join('./context_holes/edge_i', '{:s}.png'.format(str(i))), test[0][0].cpu().numpy())
                
                # context=context_holes

                tmp_d = 1. / depth
                tmp_d = tmp_d[0, 0, :, :].cpu().numpy()
                tmp_d = cv2.normalize(tmp_d, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)
                tmp_d = tmp_d * alpha_i_eroded[0, 0, :, :].cpu().numpy() * context[0, 0, :, :].cpu().numpy()
                cv2.imwrite(os.path.join('./layered_depth', 'layer_erosion', '{:s}.png'.format(str(i))), tmp_d)
               
                
               
                context = context.cuda()
                holes = 1. - context
                bbox = define_inpainting_bbox(context, border=40)
                holes *= bbox
                edge = torch.zeros_like(holes)
                context_rgb = rgb * context
                
                # Original code
                # all_rgbas = (context_rgb.permute(0, 2, 3, 1)).cpu().numpy()
                # all_rgbas = all_rgbas[0, :, :, :3]
                
                yellow = torch.tensor([[255, 255, 0]]).cuda()
                yellow = yellow.repeat(alpha_i_eroded.shape[2], alpha_i_eroded.shape[3], 1)
                test = (1. - edges)*alpha_i
                test = (rgb*test).permute(0, 2, 3, 1)[0]
                test = (test!=0).float()
                test_rev = 1. - test
                yellow = (test * yellow).cpu().numpy() 
                
                print("rgbbbbbbbbbbbbbbbbbbbbbb")
                green = torch.tensor([[0, 250, 68]]).cuda()
                green = green.repeat(alpha_i_eroded.shape[2], alpha_i_eroded.shape[3], 1)
                # print(green.shape)
                rgb_filter = ((1. - alpha_i) + alpha_i_eroded)
                rgb_filter = (rgb*(1. - rgb_filter)).permute(0, 2, 3, 1)[0]
                rgb_filter = (rgb_filter!=0).float()
                rgb_filter_rev = 1. - rgb_filter
                green = (rgb_filter * green).cpu().numpy()
                all_rgbas = cv2.normalize(all_rgbas, None, alpha = 0, beta = 255, norm_type = cv2.NORM_MINMAX, dtype = cv2.CV_32F)      
                print("====")
                t1 = all_rgbas * test_rev.cpu().numpy()
                all_rgbas = t1 + yellow
                t = all_rgbas * rgb_filter_rev.cpu().numpy()
                all_rgbas = t + green
                print(all_rgbas.shape)
                imageio.imwrite(os.path.join('./layered_depth/rgbs', '{:s}.png'.format(str(i))), all_rgbas) 
                
                
                
                # .......
                # print((.permute(0, 2, 3, 1)[0, :, :, 0]*alpha_i[0, :, :]).cpu().numpy().shape)
                # layered_depth = (depth_layers[i].permute(0, 2, 3, 1)[0, :, :, 0]*alpha_i[0, :, :]).cpu().numpy()
                # layered_depth = ((2**(8*2))-1) * (layered_depth - layered_depth.min()) / (layered_depth.max() - layered_depth.min())
                
                # cv2.imwrite(os.path.join('./layered_depth', 'layer', '{:s}.png'.format(str(i))), layered_depth.astype("uint16"))
                
                # inpaint depth
                inpainted_depth_i = self.inpaint_depth(depth, holes, context, edge, (depth_bins[i], depth_bins[i+1]))
                depth_near_mask = (inpainted_depth_i < depth_bins[i+1]).float()
                # inpaint rgb
                inpainted_rgba_i = self.inpaint_rgb(holes, context, context_rgb, edge)
                if i < num_bins - 1:
                    # only keep the content whose depth is smaller than the upper limit of the current layer
                    # otherwise the inpainted content on the far-depth edge will falsely occlude the next layer.
                    inpainted_rgba_i *= depth_near_mask
                    inpainted_depth_i = refine_near_depth_discontinuity(inpainted_depth_i, inpainted_rgba_i[:, [-1]])

                inpainted_alpha_i = inpainted_rgba_i[:, [-1]].bool()
                mask_wrong_ordering = (inpainted_depth_i <= pre_inpainted_depth) * inpainted_alpha_i
                inpainted_depth_i[mask_wrong_ordering] = pre_inpainted_depth[mask_wrong_ordering] * 1.05
                
                # print("&&&&&&&&&&&&&&&&&&&&&&&&&&&&&")
                # print(inpainted_depth_i.shape)

                rgba_layers.append(inpainted_rgba_i)
                depth_layers.append(inpainted_depth_i)
                mask_layers.append(context * depth_near_mask)   # original mask

                pre_alpha[inpainted_alpha_i] = True
                pre_inpainted_depth[inpainted_alpha_i > 0] = inpainted_depth_i[inpainted_alpha_i > 0]

        rgba_layers = torch.stack(rgba_layers)
        depth_layers = torch.stack(depth_layers)
        mask_layers = torch.stack(mask_layers)
        

        return rgba_layers, depth_layers, mask_layers