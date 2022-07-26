# 3DStylizationDemo

## Introduction
This model takes in a content image and a style image, then a stylized image will be generated. Subsequently, the model will get the depth map and point cloud from the content image and stylzied image separately. Then a stylzied 3D image will be rendered into a short video.

## Quick Start

### Preliminaries
Download pretrained model from [google drive] (https://drive.google.com/drive/folders/1XeaMr0xzN5NqTZfS6m5QpoXnk25rx3Kh?usp=sharing)

- Uncompress to root folder :
```shell
unzip models.zip
rm models.zip
```

- Create conda environment and install required packages
```shell
conda create -n 3dp python=3.7
conda activate 3d_photo_stylization
conda install -c pytorch pytorch==1.7.1 torchvision==0.8.2 cudatoolkit=10.1.243
conda install -c conda-forge tensorboard tensorboardx
conda install -c anaconda scipy pyyaml
conda install -c conda-forge ffmpeg imageio imageio-ffmpeg
conda install -c iopath fvcore iopath
conda install -c pytorch3d pytorch3d
pip install timm
pip install -r requirements.txt
pip install Cython==3.0a5
pip install cynetworkx 
pip install kornia==0.2.0
```

- Compile C++ and CUDA extension
```shell
python setup_render.py build_ext --inplace
python setup_pointnet2.py build_ext --inplace
```

- User input folder :
    - Put the content image into
    ```shell
    ./data/content
    ```
    - Put the style image into
    ```shell
    ./data/style
    ```

- Output folder:
    - Stylized output is in
    ```shell
    ./LST_out
    ```
    - Video is in
    ```shell
    ./test/out/ldi_render/
    ```

- run main function
```shell
run main.py
```
