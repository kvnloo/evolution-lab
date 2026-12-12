#!/bin/bash
# PartCrafter venv (+ streaming for Step1X geometry import). Idempotent.
export PATH=/usr/local/cuda/bin:$PATH CUDA_HOME=/usr/local/cuda
ls -d ~/v_* ~/PartCrafter ~/Step1X-3D
. ~/v_step1x/bin/activate; pip install -q mosaicml-streaming 2>&1 | tail -1
cd ~/Step1X-3D; python -c 'from step1x3d_geometry.models.pipelines.pipeline import Step1X3DGeometryPipeline; print("STEP1X_GEOM_IMPORT_OK")' 2>&1 | tail -3
deactivate
cd ~
[ -d PartCrafter ] || git clone -q --depth 1 https://github.com/wgsxm/PartCrafter.git
TIDX=https://download.pytorch.org/whl/cu124
python3 -m venv ~/v_partcrafter && . ~/v_partcrafter/bin/activate
pip install -q torch==2.5.1 torchvision==0.20.1 --index-url $TIDX 2>&1 | tail -1
pip install -q torch-cluster -f https://data.pyg.org/whl/torch-2.5.1+cu124.html 2>&1 | tail -1
pip install -q scikit-learn diffusers==0.32.2 transformers==4.49.0 "huggingface_hub<0.30" einops opencv-python-headless trimesh omegaconf scikit-image numpy==1.26.4 peft jaxtyping typeguard imageio-ffmpeg pillow accelerate 2>&1 | tail -2
cd ~/PartCrafter
python -c 'from src.pipelines.pipeline_partcrafter import PartCrafterPipeline; print("PARTCRAFTER_IMPORT_OK")' 2>&1 | tail -3
