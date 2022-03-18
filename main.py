import argparse
from LST_libs.run_LST import LST_run
from Midas_lib.run_depth import depth_run
import torch


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    # parser.add_argument('-i', '--input_path', 
    #     default='input',
    #     help='folder with input images'
    # )

    parser.add_argument('-o', '--depth_out', 
        default='depth',
        help='folder for output images'
    )

    parser.add_argument('-m', '--model_weights', 
        default=None,
        help='path to the trained weights of model'
    )

    parser.add_argument('-t', '--model_type', 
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

    parser.add_argument("--outf", default="Artistic/",
                        help='path to transferred images')
    parser.add_argument("--batchSize", type=int,default=1,
                        help='batch size')
    parser.add_argument('--loadSize', type=int, default=256,
                        help='scale image size')
    parser.add_argument('--fineSize', type=int, default=256,
                        help='crop image size')
    parser.add_argument("--layer", default="r41",
                        help='which features to transfer, either r31 or r41')

    parser.add_argument('--optimize', dest='optimize', action='store_true')
    parser.add_argument('--no-optimize', dest='optimize', action='store_false')
    parser.set_defaults(optimize=True)

    args = parser.parse_args()

    default_models = {
        "midas_v21_small": "weights/midas_v21_small-70d6b9c8.pt",
        "midas_v21": "weights/midas_v21-f6b98070.pt",
        "dpt_large": "models/dpt_large-midas-2f21e586.pt",
        "dpt_hybrid": "weights/dpt_hybrid-midas-501f0c75.pt",
    }

    if args.model_weights is None:
        args.model_weights = "models/dpt_large-midas-2f21e586.pt"
        # args.model_weights = default_models[args.model_type]

    # set torch options
    torch.backends.cudnn.enabled = True
    torch.backends.cudnn.benchmark = True

    # compute depth maps
    depth_run(args.contentPath, args.depth_out, args.model_weights, args.model_type, args.optimize)

    # comput LST
    LST_run(parser)