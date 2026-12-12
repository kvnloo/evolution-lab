#!/bin/bash
# Kill the (optional, slow) pytorch3d texture build so the pipeline can start, then import-check Step1X geometry + PartCrafter.
pkill -f "vm_setup_others.sh"; pkill -f "pytorch3d"; pkill -f "pip install"
sleep 2
. ~/v_step1x/bin/activate; cd ~/Step1X-3D
python -c 'from step1x3d_geometry.models.pipelines.pipeline import Step1X3DGeometryPipeline; print("STEP1X_GEOM_IMPORT_OK")' 2>&1 | tail -3
deactivate
. ~/v_partcrafter/bin/activate; cd ~/PartCrafter
python -c 'import torch, diffusers; from src.pipelines.pipeline_partcrafter import PartCrafterPipeline; print("PARTCRAFTER_IMPORT_OK")' 2>&1 | tail -3
