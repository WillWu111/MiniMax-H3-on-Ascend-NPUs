#include "kernel_operator.h"
#include <acl/acl_rt.h>
#include "adv_api/activation/silu.h"

using namespace AscendC;

namespace {
constexpr uint32_t kWidth = 14336;
constexpr uint32_t kTile = kWidth / 2;
constexpr uint32_t kVectorCores = 40;  // Ascend 910B3

class H3SwiGLU {
public:
    __aicore__ inline void Init(TPipe& pipe, GM_ADDR input, GM_ADDR output, uint32_t rows) {
        x.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(input), rows * 2 * kWidth);
        y.SetGlobalBuffer(reinterpret_cast<__gm__ bfloat16_t*>(output), rows * kWidth);
        pipe.InitBuffer(inQ, 2, 2 * kTile * sizeof(bfloat16_t));
        pipe.InitBuffer(outQ, 2, kTile * sizeof(bfloat16_t));
        pipe.InitBuffer(fp, 2 * kTile * sizeof(float));
        pipe.InitBuffer(bf, kTile * sizeof(bfloat16_t));
    }

    __aicore__ inline void Run(uint32_t rows) {
        const uint32_t tiles = rows * (kWidth / kTile);
        for (uint32_t tile = GetBlockIdx(); tile < tiles; tile += GetBlockNum()) {
            const uint32_t inOffset = (tile / 2) * (2 * kWidth) + (tile % 2) * kTile;
            auto chunk = inQ.AllocTensor<bfloat16_t>();
            DataCopy(chunk, x[inOffset], kTile);
            DataCopy(chunk[kTile], x[inOffset + kWidth], kTile);
            inQ.EnQue(chunk);
            auto data = inQ.DeQue<bfloat16_t>();
            auto result = outQ.AllocTensor<bfloat16_t>();
            auto gate = fp.Get<float>();
            auto act = gate[kTile];
            auto round = bf.Get<bfloat16_t>();
            Cast(gate, data[kTile], RoundMode::CAST_NONE, kTile);
            PipeBarrier<PIPE_V>();
            Silu(act, gate, kTile);
            PipeBarrier<PIPE_V>();
            // Match Diffusers: SiLU rounds to BF16 before the product.
            // Multiplying unrounded FP32 SiLU would change hidden states.
            Cast(round, act, RoundMode::CAST_RINT, kTile);
            PipeBarrier<PIPE_V>();
            Cast(act, round, RoundMode::CAST_NONE, kTile);
            Cast(gate, data, RoundMode::CAST_NONE, kTile);
            PipeBarrier<PIPE_V>();
            Mul(act, gate, act, kTile);
            PipeBarrier<PIPE_V>();
            Cast(result, act, RoundMode::CAST_RINT, kTile);
            inQ.FreeTensor(data);
            outQ.EnQue(result);
            auto ready = outQ.DeQue<bfloat16_t>();
            DataCopy(y[tile * kTile], ready, kTile);
            outQ.FreeTensor(ready);
        }
    }
private:
    TQue<QuePosition::VECIN, 2> inQ;
    TQue<QuePosition::VECOUT, 2> outQ;
    TBuf<QuePosition::VECCALC> fp, bf;
    GlobalTensor<bfloat16_t> x, y;
};
}

extern "C" __global__ __aicore__ void h3_swiglu_kernel(GM_ADDR input, GM_ADDR output, uint32_t rows) {
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    TPipe pipe;
    H3SwiGLU op;
    op.Init(pipe, input, output, rows);
    op.Run(rows);
}

extern "C" int h3_swiglu(void* input, void* output, uint32_t rows, void* stream) {
    if (!input || !output || !stream || !rows || rows > UINT32_MAX / (2 * kWidth)) return 1;
    h3_swiglu_kernel<<<kVectorCores, nullptr, stream>>>(static_cast<uint8_t*>(input), static_cast<uint8_t*>(output), rows);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
