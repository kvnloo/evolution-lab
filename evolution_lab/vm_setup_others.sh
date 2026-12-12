#!/bin/bash
# C4 VM: PartCrafter + Step1X-3D venvs (each pins torch 2.5.1/cu124, so each gets its own venv; no system-site-packages).
set -x
export PATH=/usr/local/cuda/bin:$HOME/.local/bin:$PATH CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST="8.9"
cd ~
sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq libegl1 libgl1 libglu1-mesa libosmesa6 libopengl0 ninja-build >/dev/null
TIDX=https://download.pytorch.org/whl/cu124
[ -d PartCrafter ] || git clone --depth 1 https://github.com/wgsxm/PartCrafter.git
python3 -m venv ~/v_partcrafter && . ~/v_partcrafter/bin/activate
pip install -q torch==2.5.1 torchvision==0.20.1 --index-url $TIDX
pip install -q torch-cluster -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
pip install -q scikit-learn diffusers transformers einops huggingface_hub opencv-python-headless trimesh omegaconf scikit-image numpy==1.26.4 peft jaxtyping typeguard imageio-ffmpeg pillow
python -c "import torch, diffusers; print('PARTCRAFTER_ENV_OK', torch.__version__)"
deactivate
[ -d Step1X-3D ] || git clone --depth 1 https://github.com/stepfun-ai/Step1X-3D.git
python3 -m venv ~/v_step1x && . ~/v_step1x/bin/activate
pip install -q torch==2.5.1 torchvision==0.20.1 --index-url $TIDX
cd ~/Step1X-3D
grep -vE "^(gradio|wandb|deepspeed|spaces|mosaicml|bs4|tensorboard|torch)" requirements.txt | sed 's/ *$//' > /tmp/s1x_req.txt
pip install -q -r /tmp/s1x_req.txt
pip install -q torch-cluster -f https://data.pyg.org/whl/torch-2.5.1+cu124.html
pip install -q kaolin==0.17.0 -f https://nvidia-kaolin.s3.us-east-2.amazonaws.com/torch-2.5.1_cu124.html
python -c "import torch; from step1x3d_geometry.models.pipelines.pipeline import Step1X3DGeometryPipeline; print('STEP1X_GEOM_ENV_OK')"
# texture stack (heavy): failure here only disables texture for this arm
( pip install -q "git+https://github.com/facebookresearch/pytorch3d.git@stable" --no-build-isolation \
  && cd step1x3d_texture/custom_rasterizer && python setup.py install -q && cd ../differentiable_renderer && python setup.py install -q \
  && echo STEP1X_TEX_ENV_OK ) || echo STEP1X_TEX_ENV_FAILED
