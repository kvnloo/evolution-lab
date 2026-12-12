#!/bin/bash
# nvdiffrast v0.4.0 builds as an "UNKNOWN" wheel with this pip/setuptools; it is pure python + JIT CUDA plugin, so path it in
# and add fake dist-info so importlib.metadata.version("nvdiffrast") works.
. ~/v_trellis2/bin/activate
export PATH=/usr/local/cuda/bin:$HOME/v_trellis2/bin:$PATH CUDA_HOME=/usr/local/cuda TORCH_CUDA_ARCH_LIST=8.9
(cd ~/nvd && pip install -q . --no-build-isolation >/dev/null 2>&1)  # installs the _nvdiffrast_c .so (as an UNKNOWN wheel)
SP=$(python -c 'import site;print(site.getsitepackages()[0])')
echo "$HOME/nvd" > $SP/nvd.pth
mkdir -p $SP/nvdiffrast-0.4.0.dist-info
printf 'Metadata-Version: 2.1\nName: nvdiffrast\nVersion: 0.4.0\n' > $SP/nvdiffrast-0.4.0.dist-info/METADATA
cd ~/TRELLIS.2
python -c 'import trellis2, o_voxel, cumesh, flex_gemm, nvdiffrast.torch; print("TRELLIS2_IMPORT_OK")' 2>&1 | tail -3
