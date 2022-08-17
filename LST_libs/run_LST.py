import os
import torch
import argparse
from .Loader import Dataset
from .Matrix import MulLayer
import torchvision.utils as vutils
import torch.backends.cudnn as cudnn
#from libs.utils import print_options
import sys
# sys.path.insert(1, os.path.join(sys.path[0], '..'))
from .models import encoder3,encoder4,decoder3,decoder4
import time

def LST_run(parser):
    ################# PREPARATIONS #################
    opt = parser.parse_args()
    opt.cuda = torch.cuda.is_available()
    os.makedirs(opt.outf,exist_ok=True)
    cudnn.benchmark = True

    ################# DATA #################
    content_dataset = Dataset(opt.contentPath,opt.loadSize,opt.fineSize,test=True)
    content_loader = torch.utils.data.DataLoader(dataset=content_dataset,
                                                batch_size = opt.batchSize,
                                                shuffle = False,
                                                num_workers = 1)
    style_dataset = Dataset(opt.stylePath,opt.loadSize,opt.fineSize,test=True)
    style_loader = torch.utils.data.DataLoader(dataset=style_dataset,
                                            batch_size = opt.batchSize,
                                            shuffle = False,
                                            num_workers = 1)


    ################# DATA #################
    content_dataset = Dataset(opt.contentPath,opt.loadSize,opt.fineSize,test=True)
    content_loader = torch.utils.data.DataLoader(dataset=content_dataset,
                                                batch_size = opt.batchSize,
                                                shuffle = False,
                                                num_workers = 0)
    style_dataset = Dataset(opt.stylePath,opt.loadSize,opt.fineSize,test=True)
    style_loader = torch.utils.data.DataLoader(dataset=style_dataset,
                                            batch_size = opt.batchSize,
                                            shuffle = False,
                                            num_workers = 0)

    ################# MODEL #################
    if(opt.layer == 'r31'):
        vgg = encoder3()
        dec = decoder3()
    elif(opt.layer == 'r41'):
        vgg = encoder4()
        dec = decoder4()
    matrix = MulLayer(opt.layer)
    vgg.load_state_dict(torch.load(opt.vgg_dir))
    dec.load_state_dict(torch.load(opt.decoder_dir))
    matrix.load_state_dict(torch.load(opt.matrixPath))

    ################# GLOBAL VARIABLE #################
    contentV = torch.Tensor(opt.batchSize,3,opt.fineSize,opt.fineSize)
    styleV = torch.Tensor(opt.batchSize,3,opt.fineSize,opt.fineSize)

    ################# GPU  #################
    if(opt.cuda):
        vgg.cuda()
        dec.cuda()
        matrix.cuda()
        contentV = contentV.cuda()
        styleV = styleV.cuda()
    
    name_dir = {}
    t0 = time.time()
    img_num=0
    for ci,(content,contentName) in enumerate(content_loader):
        contentName = contentName[0]
        contentV.resize_(content.size()).copy_(content)
        for sj,(style,styleName) in enumerate(style_loader):
            img_num+=1
            styleName = styleName[0]
            styleV.resize_(style.size()).copy_(style)

            # forward
            with torch.no_grad():
                sF = vgg(styleV)
                cF = vgg(contentV)

                if(opt.layer == 'r41'):
                    feature,transmatrix = matrix(cF[opt.layer],sF[opt.layer])
                else:
                    feature,transmatrix = matrix(cF,sF)
                transfer = dec(feature)

            transfer = transfer.clamp(0,1)
            name_dir[opt.outf+contentName+"_"+styleName] = contentName
            vutils.save_image(transfer,'%s/%s_%s.png'%(opt.outf,contentName,styleName),normalize=True,scale_each=True,nrow=opt.batchSize)
            # vutils.save_image(transfer,'%s/%s.png'%(opt.outf,contentName),normalize=True,scale_each=True,nrow=opt.batchSize)
            print('Transferred image saved at %s%s_%s.png'%(opt.outf,contentName,styleName))
    
    t1 = time.time()
    avg_t = (t1-t0)/img_num
    print(img_num)
    print(len(style_loader.dataset.indices))
    print("#####")
    print('LST average process time: {:1f}'.format(avg_t))
    return name_dir