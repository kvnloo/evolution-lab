#!/bin/bash
# flex_gemm needs triton>=3.2 (Autotuner do_bench); torch 2.5.1 pins 3.1.0 and the pin wins on any later pip run, so force it.
. ~/v_trellis2/bin/activate
pip install -q --no-deps --force-reinstall triton==3.2.0 2>&1 | tail -2
cd ~/TRELLIS.2
python -c 'import triton;print(triton.__version__);import trellis2, o_voxel, cumesh, flex_gemm, nvdiffrast.torch; from flex_gemm.kernels.triton.grid_sample import indice_weighed_sum_fwd; print("TRELLIS2_IMPORT_OK")' 2>&1 | tail -4
