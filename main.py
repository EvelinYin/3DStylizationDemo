import argparse
from LST_libs.run_LST import LST_run
from Midas_lib.run_depth import depth_run
from Inpainting_lib.run_inpainting import paint_run
from Render_lib.run_render import render_run
from AdaAttN.run_style  import adaattn_run
import torch
from new_inpainting.config import config_parser
# TODO:delete
import glob
import os

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument('-o', '--depth_out', 
        default='depth_out',
        help='folder for output images'
    )

    parser.add_argument('-m', '--model_weights', 
        default=None,
        help='path to the trained weights of model'
    )

    parser.add_argument('-t', '--model_type', 
        # default='dpt_large',
        default='dpt_large',
        help='model type: dpt_large, dpt_hybrid, midas_v21_large or midas_v21_small'
    )

    parser.add_argument("--vgg_dir", default='models/vgg_r41.pth',
                        help='pre-trained encoder path')
    parser.add_argument("--decoder_dir", default='models/dec_r41.pth',
                        help='pre-trained decoder path')
    parser.add_argument("--matrixPath", default='models/r41.pth',
                        help='pre-trained model path')
    
    parser.add_argument("--stylePath", default="data/style/",
                        help='path to style image')
    parser.add_argument("--contentPath", default="data/content/",
                        help='path to frames')

    parser.add_argument("--outf", default="LST_out/",
                        help='path to transferred images')
    parser.add_argument("--batchSize", type=int,default=1,
                        help='batch size')
    parser.add_argument('--loadSize', type=int, default=700,
                        help='scale image size')
    parser.add_argument('--fineSize', type=int, default=700,
                        help='crop image size')
    parser.add_argument("--layer", default="r41",
                        help='which features to transfer, either r31 or r41')

    # inpainting argument
    parser.add_argument('--config', type=str, default='argument.yml',help='Configure of post processing')

    parser.add_argument('--optimize', dest='optimize', action='store_true')
    parser.add_argument('--no-optimize', dest='optimize', action='store_false')
    parser.set_defaults(optimize=True)

     # render set up
    parser.add_argument('-n', '--name', type=str, default='ldi_render', 
                        help='job name')
    parser.add_argument('-g', '--gpu', type=str, default='0', 
                        help='GPU device ID')

    parser.add_argument('-ldi', '--ldi_path', type=str, default = './ldi/ldi/33.mat',
                        help='LDI path')

    parser.add_argument('-fov', '--fov', type=float, default=None,
                        help='output (vertical) field of view')
    
    parser.add_argument('-cam', '--motion', type=str, default='ken_burns', 
                        choices=('zoom', 'dolly_zoom', 'ken_burns', 
                                 'swing', 'circle', 'static'),
                        help='camera motion')
    
    parser.add_argument('-x', '--x_lim', type=float, nargs='+', 
                        default=[-0.02, 0.02], help='left / right bounds')
    parser.add_argument('-y', '--y_lim', type=float, nargs='+',
                        default=[-0.02, 0.02], help='top / bottom bounds')
    parser.add_argument('-z', '--z_lim', type=float, nargs='+',
                        default=[0, 0.05], help='near / far bounds')
    
    parser.add_argument('-f', '--n_frames', type=int, 
                        default=90, help='number of frames')
    parser.add_argument('-aa', '--anti_aliasing', action='store_true',
                        help='if True, apply anti-aliasing')
    # parser.add_argument('--config', type=str, default='argument.yml',help='Configure of post processing')
    
    #AdaAttn
#     --content_path datasets/contents \
# --style_path datasets/styles \
# --name AdaAttN \
# --model adaattn \
# --dataset_mode unaligned \
# --load_size 512 \
# --crop_size 512 \
# --image_encoder_path checkpoints/vgg_normalised.pth \
# --gpu_ids 0 \
# --skip_connection_3 \
# --shallow_layer 


    # parser.add_argument('--name', default="AdaAttN")
    # parser.add_argument('--name', default="AdaAttN")
    # parser.add_argument('--name', default="AdaAttN")
    
    # new inpainting
    args = config_parser(parser)

    
    # args = parser.parse_args()

    # depth model
    if args.model_weights is None:
        args.model_weights = "models/dpt_large-midas-2f21e586.pt"
        # args.model_weights = "models/midas_v21_small-70d6b9c8.pt"

    # set torch options
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    # compute depth maps
    # depth_run(args.contentPath, args.depth_out, args.model_weights, args.model_type, args.optimize)

    # compute LST
    # LST_run(parser)
    
    #AdaAttn
    # adaattn_run()
    
    
    name_dir = {}
    # img_names = glob.glob(os.path.join(args.contentPath, "*"))
    # num_images = len(img_names)
    # for ind, img_name in enumerate(img_names):
    #     filename = os.path.splitext(os.path.basename(img_name))[0]
    #     name_dir[args.contentPath+filename] = filename
    # print(name_dir)
    
    img_names = glob.glob(os.path.join(args.contentPath, "*"))
    sty_names = glob.glob(os.path.join(args.stylePath, "*"))
    num_images = len(img_names)
    for ind, img_name in enumerate(img_names):
        for ind, sty_name in enumerate(sty_names):
            filename = os.path.splitext(os.path.basename(img_name))[0]
            stylename = os.path.splitext(os.path.basename(sty_name))[0]
            name_dir[args.outf+stylename+"_"+filename] = filename
            print("ooooo")
            print(filename)

    print(name_dir)
    

    # compute inpainting
    paint_run(args, name_dir)

    

    # print("Inpainting finished")

    # run render
    render_run(args) 



