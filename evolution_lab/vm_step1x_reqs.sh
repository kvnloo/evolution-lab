#!/bin/bash
# Per-line install of Step1X-3D requirements (one bad pin must not sink the rest). Run after vm_setup_others.sh created ~/v_step1x.
. ~/v_step1x/bin/activate
cd ~/Step1X-3D
while read -r l; do
  [ -z "$l" ] && continue
  if pip install -q "$l" >/dev/null 2>&1; then echo "OK $l"; else echo "FAIL $l"; fi
done < /tmp/s1x_req.txt
python -c 'from step1x3d_geometry.models.pipelines.pipeline import Step1X3DGeometryPipeline; print("STEP1X_GEOM_ENV_OK")' 2>&1 | tail -3
