#!/bin/bash
# Runs on the C4 VM (DLVM pytorch-2-9-cu129). venv shares the image's torch 2.9.1+cu129 (README pins 2.6/cu124; deviation recorded).
set -x
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$PATH CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST="8.9"
# VM-local root (disposable Spot VM): toolchain the DLVM image lacks
sudo apt-get update -qq && sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq build-essential python3-venv python3-dev libjpeg-dev git libgl1 libglib2.0-0
rm -rf ~/v_trellis2 /tmp/ext
cd ~
[ -d TRELLIS.2 ] || git clone --depth 1 https://github.com/kvnloo/TRELLIS.2.git
python3 -m venv --system-site-packages ~/v_trellis2
. ~/v_trellis2/bin/activate
pip install -q imageio imageio-ffmpeg tqdm easydict opencv-python-headless ninja trimesh "transformers<5" pandas lpips zstandard kornia timm scipy networkx rtree
pip install -q git+https://github.com/EasternJournalist/utils3d.git@9a4eb15e4021b67b12c460c7057d642626897ec8
mkdir -p /tmp/ext && cd /tmp/ext
[ -d nvdiffrast ] || git clone -q -b v0.4.0 https://github.com/NVlabs/nvdiffrast.git
pip install -q ./nvdiffrast --no-build-isolation
[ -d CuMesh ] || git clone -q https://github.com/JeffreyXiang/CuMesh.git --recursive
pip install -q ./CuMesh --no-build-isolation
[ -d FlexGEMM ] || git clone -q https://github.com/JeffreyXiang/FlexGEMM.git --recursive
pip install -q ./FlexGEMM --no-build-isolation
cd ~/TRELLIS.2 && pip install -q ./o-voxel --no-build-isolation
python -c "import trellis2, o_voxel, cumesh, flex_gemm, nvdiffrast.torch; print('TRELLIS2_IMPORT_OK')"
