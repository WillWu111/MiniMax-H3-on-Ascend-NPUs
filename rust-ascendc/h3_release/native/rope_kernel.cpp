// Ascend 910B3, BF16. One vector tile per token. Keep the reference's
// BF16 rounding points, which are different in H3 and LTX.
#include "kernel_operator.h"
#include <acl/acl_rt.h>
#include <cstdint>

using namespace AscendC;
using Bf = bfloat16_t;

namespace {
template<int Heads, int Dim, int Half, bool H3>
class SplitRope {
    static constexpr int Width = Heads * Dim;
    static constexpr int Freq = H3 ? 2 * Half : Heads * Half;
    static constexpr int Used = Heads * 2 * Half;
    static constexpr int Narrow = H3 ? 2 * Used : Used;
    TPipe pipe;
    TQue<TPosition::VECIN, 2> in;
    TQue<TPosition::VECOUT, 2> out;
    TBuf<TPosition::VECCALC> wide, small;
    GlobalTensor<Bf> q, k, co, si, oq, ok;

    __aicore__ inline void load(int i, int n) {
        int row = i < n ? i : i - n;
        auto x = in.AllocTensor<Bf>();
        if (i < n) {
            DataCopy(x, q[row * Width], Width);
        } else {
            DataCopy(x, k[row * Width], Width);
        }
        DataCopy(x[Width], co[row * Freq], Freq);
        DataCopy(x[Width + Freq], si[row * Freq], Freq);
        in.EnQue(x);
    }

    __aicore__ inline void compute() {
        auto x = in.DeQue<Bf>();
        auto y = out.AllocTensor<Bf>();
        auto v = wide.Get<float>();
        auto c = v[Width];
        auto s = v[Width + Freq];
        auto a = v[Width + 2 * Freq];
        auto b = v[Width + 2 * Freq + Used];
        auto t = small.Get<Bf>();
        Cast(v, x, RoundMode::CAST_NONE, Width + 2 * Freq);
        in.FreeTensor(x);
        PipeBarrier<PIPE_V>();
        // The H3 table is shared by all heads. LTX uses one table per head.
        constexpr int Next = H3 ? Half : 0;
        BinaryRepeatParams mul{1, 1, 1, 2 * Half / 8, Dim / 8, H3 ? 0 : Half / 8};
        Mul(a, v, c, uint64_t(Half), Heads, mul);
        Mul(a[Half], v[Half], c[Next], uint64_t(Half), Heads, mul);
        Mul(b, v[Half], s, uint64_t(Half), Heads, mul);
        Mul(b[Half], v, s[Next], uint64_t(Half), Heads, mul);
        PipeBarrier<PIPE_V>();
        // H3 rounds both products. LTX stores x*cos and then uses addcmul.
        Cast(t, a, RoundMode::CAST_RINT, Narrow);
        PipeBarrier<PIPE_V>();
        Cast(a, t, RoundMode::CAST_NONE, Narrow);
        PipeBarrier<PIPE_V>();
        BinaryRepeatParams sum{1, 1, 1, Dim / 8, 2 * Half / 8, 2 * Half / 8};
        Sub(v, a, b, uint64_t(Half), Heads, sum);
        Add(v[Half], a[Half], b[Half], uint64_t(Half), Heads, sum);
        PipeBarrier<PIPE_V>();
        Cast(y, v, RoundMode::CAST_RINT, Width);
        out.EnQue(y);
    }

    __aicore__ inline void store(int i, int n) {
        auto y = out.DeQue<Bf>();
        if (i < n) {
            DataCopy(oq[i * Width], y, Width);
        } else {
            DataCopy(ok[(i - n) * Width], y, Width);
        }
        out.FreeTensor(y);
    }

public:
    __aicore__ inline void run(GM_ADDR q0, GM_ADDR k0, GM_ADDR co0, GM_ADDR si0, GM_ADDR oq0,
                               GM_ADDR ok0, int n, int total) {
        q.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(q0));
        k.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(k0));
        co.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(co0));
        si.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(si0));
        oq.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(oq0));
        ok.SetGlobalBuffer(reinterpret_cast<__gm__ Bf*>(ok0));
        pipe.InitBuffer(in, 2, (Width + 2 * Freq) * sizeof(Bf));
        pipe.InitBuffer(out, 2, Width * sizeof(Bf));
        pipe.InitBuffer(wide, (Width + 2 * Freq + 2 * Used) * sizeof(float));
        pipe.InitBuffer(small, Narrow * sizeof(Bf));
        int block = GetBlockIdx();
        int step = GetBlockNum();
        if (block >= total) return;
        load(block, n);
        for (int i = block; i < total; i += step) {
            if (i + step < total) load(i + step, n);
            compute();
            store(i, n);
        }
    }
};
} // namespace

#define ROPE_KERNEL(name, heads, dim, half_size, is_h3) \
    extern "C" __global__ __aicore__ void name( \
        GM_ADDR q, GM_ADDR k, GM_ADDR c, GM_ADDR s, GM_ADDR oq, GM_ADDR ok, int n, int count) { \
        KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY); \
        SplitRope<heads, dim, half_size, is_h3> op; \
        op.run(q, k, c, s, oq, ok, n, count); \
    }

ROPE_KERNEL(h3_bf16_partial, 56, 128, 48, true)
ROPE_KERNEL(ltx_bf16_128, 32, 128, 64, false)
ROPE_KERNEL(ltx_bf16_64, 32, 64, 32, false)

#define ROPE_LAUNCH(kernel) \
    kernel<<<40, nullptr, stream>>>(static_cast<uint8_t*>(q), static_cast<uint8_t*>(k), \
        static_cast<uint8_t*>(c), static_cast<uint8_t*>(s), static_cast<uint8_t*>(oq), \
        static_cast<uint8_t*>(ok), static_cast<int>(n), static_cast<int>(k ? 2 * n : n))

extern "C" int h3_rope(void *q, void *k, void *c, void *s, void *oq, void *ok, int64_t n, void *stream) {
    if (!q || !k || !c || !s || !oq || !ok || n <= 0 || n > INT32_MAX / 7168) return -1;
    ROPE_LAUNCH(h3_bf16_partial);
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}

extern "C" int ltx_rope(void *q, void *k, void *c, void *s, void *oq, void *ok, int64_t n,
                         int64_t dim, void *stream) {
    if (!q || !c || !s || !oq || !!k != !!ok || n <= 0 || n > INT32_MAX / 4096) return -1;
    if (dim == 128) {
        ROPE_LAUNCH(ltx_bf16_128);
    } else if (dim == 64) {
        ROPE_LAUNCH(ltx_bf16_64);
    } else {
        return -1;
    }
    return aclrtPeekAtLastError(ACL_RT_THREAD_LEVEL);
}
