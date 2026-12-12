#!/bin/bash
# Step1X geometry import: install missing deps one by one until the import passes (max 8 rounds).
. ~/v_step1x/bin/activate; cd ~/Step1X-3D
for i in 1 2 3 4 5 6 7 8; do
  out=$(python -c 'from step1x3d_geometry.models.pipelines.pipeline import Step1X3DGeometryPipeline; print("STEP1X_GEOM_IMPORT_OK")' 2>&1 | tail -1)
  echo "$out"
  case "$out" in
    STEP1X_GEOM_IMPORT_OK) break;;
    *"No module named"*) m=$(echo "$out" | sed -E "s/.*No module named '([^'.]+).*/\1/"); case $m in bs4) m=beautifulsoup4;; esac; pip install -q "$m" 2>&1 | tail -1;;
    *) break;;
  esac
done
