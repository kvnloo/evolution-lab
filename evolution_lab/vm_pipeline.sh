#!/bin/bash
# Unattended C4 VM pipeline: wait for env builds -> BiRefNet cutouts -> 3 arms (ABC|CBA visits) -> sync results to GCS.
# Log: ~/pipeline.log. Results mirror: gs://kraj-gpu-credits-phase0/creative-waves/c4/raw/
exec > ~/pipeline.log 2>&1
set -x
while pgrep -f "vm_setup_trellis2.sh|vm_setup_others.sh" >/dev/null; do sleep 20; done
echo ENVS_DONE $(date -u +%T)
ITEMS="Avocado BoomBox DamagedHelmet"
. ~/v_trellis2/bin/activate
pip install -q torchvision kornia >/dev/null 2>&1
python ~/nel_lab/c4_birefnet.py ~/inputs && ls ~/inputs
deactivate
export ARMS_ORDER="trellis2 step1x3d partcrafter partcrafter step1x3d trellis2"
[ "$(grep -c STEP1X_TEX_ENV_OK ~/setup_others.log)" = 0 ] && export EXTRA_ARGS="--no-texture"
bash ~/nel_lab/vm_run_c4.sh $ITEMS
gcloud storage rsync -r ~/out gs://kraj-gpu-credits-phase0/creative-waves/c4/raw/
echo PIPELINE_DONE $(date -u +%T)
