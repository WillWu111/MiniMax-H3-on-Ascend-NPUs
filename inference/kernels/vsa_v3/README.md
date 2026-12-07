# H3 VSA v3

Use the external package root for `paths.vsa_v3`. The Python entry point is
`python/vsa_kpage_v3.py`, with its operator and backend modules and the
bundled v2 geometry, tile, operator, and fallback modules. Keep
`selected-v3.json` and `selected.json` at the package root.

The single-device dispatcher can use the v2 fallback for unmatched geometry
or prefix lengths. The eight-rank half-resolution route uses the H7 head
kernel with the direct layout at 124 frames and paired KV64 at 345 frames.

The build requires the original `source/ascendc_{base,direct,pagemeta4,pagemeta5,head,nz}`
CMake and C++ trees and their CANN licenses. These are the six library
targets used by the inference dispatcher. Set the asset root after building
with [the Ascend build helper](../build_ascend.sh).
