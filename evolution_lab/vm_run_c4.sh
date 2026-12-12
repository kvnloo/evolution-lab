#!/bin/bash
# Order-balanced visit schedule (palindromic ABC|CBA, seed 1 on the first visit, seed 2 on the second; each arm
# needs its own venv so alternation is per process visit, model load + warmup excluded from latency).
# usage: vm_run_c4.sh ITEMS...   (inputs in ~/inputs, results in ~/out)
cd ~/nel_lab/.. || exit 1
ITEMS="$@"
declare -A VENV=( [trellis2]=v_trellis2 [step1x3d]=v_step1x [partcrafter]=v_partcrafter )
export PYTHONPATH=$HOME/nel_lab_pkg:$PYTHONPATH
mkdir -p ~/nel_lab_pkg && rm -rf ~/nel_lab_pkg/evolution_lab && cp -r ~/nel_lab ~/nel_lab_pkg/evolution_lab
visit=0
for arm in ${ARMS_ORDER:-trellis2 step1x3d partcrafter partcrafter step1x3d trellis2}; do
  visit=$((visit+1)); seed=$([ $visit -le 3 ] && echo 1 || echo 2); block=$([ $visit -le 3 ] && echo 0 || echo 1)
  slot=$([ $visit -le 3 ] && echo $((visit-1)) || echo $((6-visit)))
  python3 - "$block" "$slot" "$seed" $ITEMS > /tmp/sched_$visit.json <<'EOF'
import json, sys
b, s, seed, *items = sys.argv[1:]
print(json.dumps([[i, int(seed), int(b), int(s)] for i in items]))
EOF
  . ~/${VENV[$arm]}/bin/activate
  python -m evolution_lab.c4_arms $arm --inputs ~/inputs --out ~/out --items $ITEMS --schedule /tmp/sched_$visit.json ${EXTRA_ARGS} > ~/out_$arm.$visit.log 2>&1
  echo "visit $visit $arm rc=$?"
  gcloud storage rsync -r ~/out gs://kraj-gpu-credits-phase0/creative-waves/c4/raw/ >/dev/null 2>&1 && echo "synced visit $visit" || echo "SYNC FAILED visit $visit"
  deactivate
done
