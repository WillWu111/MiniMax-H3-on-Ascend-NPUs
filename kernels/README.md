# Ascend attention kernels

The VSA v3 and SOL R5 archives include their Python dispatchers, CMake builds,
Ascend C source, licenses, and notices. VSA v3 is used by the half-resolution
H3 stage. SOL R5 is used by the LTX refiner in both profiles.

These source packages target Huawei AI processors and software under the
CANN Open Software License Agreement Version 2.0. The original license
and notices travel with each archive.
[Huawei CANN contribution and licensing guidance](https://www.hiascend.com/cann/contrib-guide?tag=word)

Activate the Linux Torch and torch-npu environment and source the matching
CANN toolkit `set_env.sh`. From the repository root, verify and rebuild the
source packages.

```bash
sha256sum -c kernels/SOURCES.sha256
mkdir -p external/kernels/vsa_v3 external/kernels/sol_r5
tar -xzf kernels/vsa_v3.source.tar.gz -C external/kernels/vsa_v3
tar -xzf kernels/sol_r5.source.tar.gz -C external/kernels/sol_r5
bash kernels/build_ascend.sh vsa_v3 external/kernels/vsa_v3
bash kernels/build_ascend.sh sol_r5 external/kernels/sol_r5
```

The build targets Ascend 910B3 by default and discovers Torch paths and the
C++ ABI from the active interpreter. The recorded runtime used CANN 9.0.1,
PyTorch 2.10.0, and torch-npu 2.10.0.post2. Use the matching Ascend-enabled
Triton environment to load the resulting packages.

The example asset manifest uses these package roots. Point `paths.vsa_v3`
and `paths.sol_r5` at the corresponding directories if you install elsewhere.
Each built package contains its original `python/`, dispatch tables, and
compatible libraries in `lib/`.

- [VSA v3 package contents](vsa_v3/README.md)
- [SOL R5 package contents](sol_r5/README.md)
