# LTX SOL R5

Use the external package root for `paths.sol_r5`. The runtime loads
`python/runtime.py`, `python/runtime_r4.py`, `python/backend_r5.py`,
and `python/preprocess_head.py`. Keep `selected-r5.json` and
`selected.json` at the package root.

For the accepted 124-input-frame configuration, the R5 dispatcher uses
R5 at tau 1.0 and 1.25 and R4 at tau 1.5. The 345-frame configuration
uses R5 at all three tau values.

The build requires the original `source/ascendc_{bias,nz2,nzcent,p4,prepipe,routefused,static}`
CMake and C++ trees and their CANN licenses. The runtime loads shared
preprocessing and routing libraries across both versions. Set the asset
root after building with [the Ascend build helper](../build_ascend.sh).
