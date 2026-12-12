#!/bin/bash
# After the main pipeline: redo the trellis2 seed-1 visit (visit 1 crashed on the triton pin; fixed to 3.2.0). Recorded as an order deviation.
exec > ~/followup.log 2>&1
while ! grep -q PIPELINE_DONE ~/pipeline.log; do sleep 15; done
export PYTHONPATH=$HOME/nel_lab_pkg
. ~/v_trellis2/bin/activate
python -m evolution_lab.c4_arms trellis2 --inputs ~/inputs --out ~/out --items Avocado BoomBox DamagedHelmet --schedule /tmp/sched_1.json > ~/out_trellis2.1b.log 2>&1
echo "followup trellis2 visit1 rc=$?"
gcloud storage rsync -r ~/out gs://kraj-gpu-credits-phase0/creative-waves/c4/raw/ && echo FOLLOWUP_SYNCED
echo FOLLOWUP_DONE
