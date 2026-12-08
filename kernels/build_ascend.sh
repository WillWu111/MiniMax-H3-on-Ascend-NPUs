#!/usr/bin/env bash
# Build the inference libraries in an authorized local Ascend kernel package.
set -euo pipefail

usage() {
    printf 'Usage: %s {vsa_v3|sol_r5} /path/to/kernel-package\n' "${0##*/}"
}

if [[ "${1:-}" == --help ]]; then
    usage
    exit 0
fi
if [[ $# != 2 ]]; then
    usage >&2
    exit 2
fi

case "$1" in
    vsa_v3)
        sources=(base direct pagemeta4 pagemeta5 head nz)
        libraries=(vsa_base_attention vsa_direct_attention vsa_pagemeta4 vsa_pagemeta5 vsar3head_attention vsar3nz_attention)
        dispatch=selected-v3.json
        ;;
    sol_r5)
        sources=(bias nz2 nzcent p4 prepipe routefused static)
        libraries=(solr3bias_attention solattn64nz2_attention solr5nzcent_attention solattn64p4_attention solr3prepipe solattn64routefused solr4static_attention)
        dispatch=selected-r5.json
        ;;
    *)
        usage >&2
        exit 2
        ;;
esac

root="$(cd -- "$2" && pwd -P)"
for path in "NOTICE.txt" "selected.json" "$dispatch"; do
    if [[ ! -f "$root/$path" ]]; then
        printf 'Missing original package file %s\n' "$root/$path" >&2
        exit 2
    fi
done
for i in "${!sources[@]}"; do
    source_path="$root/source/ascendc_${sources[i]}"
    if [[ ! -f "$source_path/CMakeLists.txt" || ! -d "$source_path/csrc" ]]; then
        printf 'Missing Ascend C source tree %s\n' "$source_path" >&2
        exit 2
    fi
    if [[ ! -f "$source_path/LICENSE" && ! -f "$root/source/LICENSE" ]]; then
        printf 'Missing the original source license at %s\n' "$source_path" >&2
        exit 2
    fi
    if [[ -e "$root/lib/lib${libraries[i]}.so" ]]; then
        printf 'Library already exists. Build from a source-only copy of the kernel package.\n' >&2
        exit 2
    fi
done

cann="${ASCEND_CANN_PACKAGE_PATH:-${ASCEND_HOME_PATH:-}}"
if [[ -z "$cann" ]] || {
    [[ ! -f "$cann/tools/tikcpp/ascendc_kernel_cmake/ascendc.cmake" ]] &&
    [[ ! -f "$cann/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake" ]];
}; then
    printf 'Source set_env.sh from the target Ascend CANN toolkit, or set ASCEND_CANN_PACKAGE_PATH.\n' >&2
    exit 2
fi
python_bin="${PYTHON:-python3}"
runtime_info="$("$python_bin" - <<'PY'
import pathlib
import torch
import torch_npu

for module in (torch, torch_npu):
    print(pathlib.Path(module.__file__).resolve().parent)
print(int(torch._C._GLIBCXX_USE_CXX11_ABI))
PY
)"
{
    IFS= read -r torch_path
    IFS= read -r torch_npu_path
    IFS= read -r abi
} <<< "$runtime_info"

scratch="$(mktemp -d "${TMPDIR:-/tmp}/h3-ascend-build.XXXXXXXX")"
trap 'rm -rf -- "$scratch"' EXIT
for i in "${!sources[@]}"; do
    name="${sources[i]}"
    cmake -S "$root/source/ascendc_$name" -B "$scratch/$name" \
        -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION="${SOC_VERSION:-Ascend910B3}" \
        -DASCEND_CANN_PACKAGE_PATH="$cann" \
        -DTORCH_PATH="$torch_path" -DTORCH_NPU_PATH="$torch_npu_path" \
        -DGLIBCXX_USE_CXX11_ABI="$abi"
    cmake --build "$scratch/$name" --parallel "${BUILD_JOBS:-2}"
    test -s "$scratch/$name/lib${libraries[i]}.so"
done
mkdir -p -- "$root/lib"
for i in "${!sources[@]}"; do
    name="lib${libraries[i]}.so"
    install -m 0644 "$scratch/${sources[i]}/$name" "$root/lib/$name"
done
printf 'Built %s shared libraries in %s\n' "${#libraries[@]}" "$root/lib"
