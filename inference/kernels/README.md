# Ascend attention dependencies

The asset manifest selects locally available kernel packages by their roots.
Use `paths.vsa_v3` for half-resolution H3 on Ascend and `paths.sol_r5` for
LTX video attention on Ascend. Each root has its original runtime `python/`,
dispatch tables, and compatible native libraries in `lib/`.

The original Ascend C code uses the CANN Open Software License Agreement
Version 2.0. Its redistribution grant covers Huawei AI processors and software
and requires retaining the agreement and original notices. Keep the original
kernel notices with any authorized copy. Obtain the experiment-specific
Python dispatch and source packages from their copyright holders.
[Huawei CANN contribution and licensing guidance](https://www.hiascend.com/cann/contrib-guide?tag=word)

To rebuild from an authorized source-only copy, activate the target Linux
Torch and torch-npu environment, source the matching CANN toolkit
`set_env.sh`, then run from the release checkout:

```sh
bash kernels/build_ascend.sh vsa_v3 /path/to/vsa-kpage-ascend-v3
bash kernels/build_ascend.sh sol_r5 /path/to/sol-attn-kpage-r5
```

The build targets Ascend 910B3 by default and discovers Torch paths and the
C++ ABI from the interpreter. Once built, point the corresponding asset key to
the package root. The recorded operator baseline used CANN 9.0.1 with
PyTorch 2.10.0 and torch-npu 2.10.0.post2. Use the matching Ascend-enabled
Triton environment to load the Python runtimes.

- [VSA v3 package contents](vsa_v3/README.md)
- [SOL R5 package contents](sol_r5/README.md)
