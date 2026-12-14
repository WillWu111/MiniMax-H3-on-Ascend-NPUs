// One vector core owns consecutive rows. Never expand an AdaLN table to
// [tokens, hidden]; cache one row in UB until the modality changes.
#include "kernel_operator.h"
#include <acl/acl_rt.h>

namespace {
using namespace AscendC;
using BF = bfloat16_t;

template<bool Gate, bool Scalar>
class Modulate {
public:
    __aicore__ inline void process(GM_ADDR x, GM_ADDR factor, GM_ADDR addend, GM_ADDR out,
                                   uint32_t rows, uint32_t width, uint32_t stride, uint32_t mode) {
        input.SetGlobalBuffer((__gm__ BF*)x);
        scales.SetGlobalBuffer((__gm__ BF*)factor);
        offsets.SetGlobalBuffer((__gm__ BF*)addend);
        result.SetGlobalBuffer((__gm__ BF*)out);
        // 2x3 BF16 in, 2x1 BF16 out, 3 FP32 intermediates <= 168 KiB.
        pipe.InitBuffer(qin, 2, 3 * width * sizeof(BF));
        pipe.InitBuffer(qout, 2, width * sizeof(BF));
        pipe.InitBuffer(tmp, 3 * width * sizeof(float));
        auto value = tmp.Get<float>();
        auto mult = value[width];
        auto bias = value[2 * width];
        const uint32_t first = GetBlockIdx() * rows / GetBlockNum();
        const uint32_t stop = (GetBlockIdx() + 1) * rows / GetBlockNum();
        uint32_t previous = ~0u;
        for (uint32_t row = first; row < stop; ++row) {
            const uint32_t base = row * width;
            const uint32_t index = mode < 2
                ? (row < rows - 9738 ? 1 : row < rows - 9324 ? 5 : 0)
                : row;
            const uint32_t start = index * stride;
            const bool reload = !Scalar && start != previous;
            auto src = qin.AllocTensor<BF>();
            DataCopy(src, input[base], width);
            if (reload) {
                DataCopy(src[width], scales[start], width);
                if (!Gate) DataCopy(src[2 * width], offsets[start], width);
            }
            if (Gate) DataCopy(src[2 * width], offsets[base], width);
            qin.EnQue(src);

            auto data = qin.DeQue<BF>();
            auto dst = qout.AllocTensor<BF>();
            Cast(value, data, RoundMode::CAST_NONE, width);
            if (reload) {
                Cast(mult, data[width], RoundMode::CAST_NONE, width);
                if (!Gate) {
                    PipeBarrier<PIPE_V>();
                    Adds(mult, mult, 1.0f, width);
                    round_bf16(mult, dst, width);
                }
                previous = start;
            }
            if (Gate || reload) Cast(bias, data[2 * width], RoundMode::CAST_NONE, width);
            qin.FreeTensor(data);
            PipeBarrier<PIPE_V>();
            if (Scalar) Muls(value, value, 0.8f, width);
            else Mul(value, value, mult, width);
            round_bf16(value, dst, width);
            PipeBarrier<PIPE_V>();
            Add(value, value, bias, width);
            PipeBarrier<PIPE_V>();
            Cast(dst, value, RoundMode::CAST_RINT, width);
            qout.EnQue(dst);
            auto ready = qout.DeQue<BF>();
            DataCopy(result[base], ready, width);
            qout.FreeTensor(ready);
        }
    }

private:
    // Match torch_npu eager BF16 rounding before the next operation.
    __aicore__ inline void round_bf16(LocalTensor<float> val, LocalTensor<BF> buf, uint32_t n) {
        PipeBarrier<PIPE_V>();
        Cast(buf, val, RoundMode::CAST_RINT, n);
        PipeBarrier<PIPE_V>();
        Cast(val, buf, RoundMode::CAST_NONE, n);
    }
    TPipe pipe;
    TQue<QuePosition::VECIN, 1> qin;
    TQue<QuePosition::VECOUT, 1> qout;
    TBuf<TPosition::VECCALC> tmp;
    GlobalTensor<BF> input, scales, offsets, result;
};
} // namespace

extern "C" __global__ __aicore__ void h3_mod_vec(
    GM_ADDR x, GM_ADDR factor, GM_ADDR addend, GM_ADDR out, uint32_t rows,
    uint32_t width, uint32_t stride, uint32_t mode) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if (mode == 4) {
        Modulate<true, true> kernel;
        kernel.process(x, factor, addend, out, rows, width, stride, mode);
    } else if (mode & 1) {
        Modulate<true, false> kernel;
        kernel.process(x, factor, addend, out, rows, width, stride, mode);
    } else {
        Modulate<false, false> kernel;
        kernel.process(x, factor, addend, out, rows, width, stride, mode);
    }
}

// Modes 0/1: H3 scale-shift / residual, packed [text,414,9324], table rows
// [1,5,0]. Modes 2/3: LTX counterparts (stride=0 broadcasts). Mode 4:
// base + 0.8 * delta; 0.8 is FP32, not BF16. Strides count elements.
extern "C" int h3_mod(void* stream, void* x, void* factor, void* addend, void* out,
                      uint32_t rows, uint32_t width, uint32_t stride, uint32_t mode) {
    if (!stream || !x || !addend || !out || (!factor && mode != 4) || mode > 4 ||
        !rows || rows > 65536 || (mode < 2 && (width != 5376 || rows <= 9738 || !stride)) ||
        (mode != 4 && stride && ((stride % 16) || stride < width || stride > 65535))) return -1;
    if (mode == 4) {
        if (width != 2048 && width != 4096 && width != 16384) return -1;
        if (width == 16384) {
            width = 4096;
            rows *= 4;
        }
        factor = x;
        stride = 0;
    } else if (mode >= 2 && width != 4096 && width != 2048) {
        return -1;
    }
    h3_mod_vec<<<40, nullptr, stream>>>((uint8_t*)x, (uint8_t*)factor, (uint8_t*)addend,
                                       (uint8_t*)out, rows, width, stride, mode);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
