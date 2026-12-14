// The allocator and launch queue must belong to the current torch_npu stream.
// The kernels take no host tensors, do not change their inputs, and have no workspace.
#include <ATen/ATen.h>
#include <torch/library.h>
#include <torch_npu/csrc/core/npu/NPUGuard.h>
#include <torch_npu/csrc/framework/OpCommand.h>

extern "C" {
int h3_mod(void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, uint32_t);
int h3_rope(void*, void*, void*, void*, void*, void*, int64_t, void*);
int ltx_rope(void*, void*, void*, void*, void*, void*, int64_t, int64_t, void*);
int h3_swiglu(void*, void*, uint32_t, void*);
}

namespace {
using at::Tensor;
using at_npu::native::OpCommand;
using Optional = std::optional<Tensor>;

void bf16(const Tensor& t, const Tensor& like, bool dense = true) {
    TORCH_CHECK(t.device().type() == c10::DeviceType::PrivateUse1 &&
                t.device() == like.device() && t.scalar_type() == at::kBFloat16 &&
                t.layout() == at::kStrided && (!dense || t.is_contiguous()) &&
                c10::InferenceMode::is_enabled(), "expected dense BF16 NPU inference tensors");
}

// Queue only addresses and scalars. Retaining entire Tensors in a host task
// pins every intermediate until dequeue, defeating same-stream block reuse.
// All ephemeral buffers are produced, consumed and recycled on this same
// Torch stream. The caller owns cross-stream handoffs (resident model
// parameters and timestep tables live past the entire request).
Tensor mod(const Tensor& x, const Optional& factor, const Tensor& addend, int64_t mode) {
    bf16(x, x);
    TORCH_CHECK(x.dim() == 3 && x.size(0) == 1 && x.size(1) > 0 && x.size(1) <= 65536);
    const auto rows = x.size(1), width = x.size(2);
    const bool h3 = mode < 2, gate = mode % 2 == 1;
    TORCH_CHECK(mode >= 0 && mode <= 4);
    TORCH_CHECK(h3 ? (width == 5376 && rows > 9738) :
        (width == 4096 || width == 2048 || (mode == 4 && width == 16384)));
    uint32_t stride = 0;
    if (mode != 4) {
        TORCH_CHECK(factor.has_value());
        auto& f = *factor;
        bf16(f, x, false);
        TORCH_CHECK(f.dim() == (h3 ? 2 : 3) && f.size(-1) == width && f.stride(-1) == 1);
        TORCH_CHECK(h3 ? f.size(0) == 6 :
            (f.size(0) == 1 && (f.size(1) == 1 || f.size(1) == rows)));
        if (f.size(-2) != 1) {
            TORCH_CHECK(f.stride(-2) >= width && f.stride(-2) <= 65535 && f.stride(-2) % 16 == 0);
            stride = f.stride(-2);
        }
        if (!gate) {
            bf16(addend, x, false);
            TORCH_CHECK(addend.sizes() == f.sizes() && addend.stride(-1) == 1 &&
                        (!stride || addend.stride(-2) == stride));
        }
    }
    if (gate || mode == 4) {
        bf16(addend, x);
        TORCH_CHECK(addend.sizes() == x.sizes());
    }
    c10_npu::NPUGuard guard(x.device());
    Tensor out = at::empty_like(x);
    auto lane = c10_npu::getCurrentNPUStream();
    auto stream = lane.stream(false);
    auto xp = x.data_ptr();
    auto fp = factor ? factor->data_ptr() : nullptr;
    auto ap = addend.data_ptr();
    auto dst = out.data_ptr();
    OpCommand::RunOpApi("H3Bf16Mod", [=]() {
        return h3_mod(stream, xp, fp, ap, dst, rows, width, stride, mode);
    });
    return out;
}

std::tuple<Tensor, Optional> rotary(const Tensor& q, const Optional& k,
                                   const Tensor& cos, const Tensor& sin, bool h3) {
    bf16(q, q);
    bf16(cos, q);
    bf16(sin, q);
    TORCH_CHECK(cos.sizes() == sin.sizes() && q.size(0) == 1);
    TORCH_CHECK(q.dim() == (h3 ? 4 : 3));
    const auto n = q.size(1);
    TORCH_CHECK(n > 0 && n <= 65536);
    if (k) {
        bf16(*k, q);
        TORCH_CHECK(k->sizes() == q.sizes());
    }
    if (h3) {
        TORCH_CHECK(k && q.size(2) == 56 && q.size(3) == 128 &&
                    cos.sizes() == at::IntArrayRef({n,96}));
    } else {
        TORCH_CHECK((q.size(2) == 4096 || q.size(2) == 2048) &&
                    cos.sizes() == at::IntArrayRef({1,n,32,q.size(2)/64}));
    }
    c10_npu::NPUGuard guard(q.device());
    Tensor qo = at::empty_like(q);
    Optional ko;
    if (k) ko = at::empty_like(*k);
    auto lane = c10_npu::getCurrentNPUStream();
    auto stream = lane.stream(false);
    auto qp = q.data_ptr();
    auto kp = k ? k->data_ptr() : nullptr;
    auto cp = cos.data_ptr();
    auto sp = sin.data_ptr();
    auto dst_q = qo.data_ptr();
    auto dst_k = ko ? ko->data_ptr() : nullptr;
    const auto dim = q.size(2) / 32;
    OpCommand::RunOpApi(h3 ? "H3Bf16RoPE" : "LtxBf16RoPE", [=]() {
        if (h3) return h3_rope(qp, kp, cp, sp, dst_q, dst_k, n, stream);
        return ltx_rope(qp, kp, cp, sp, dst_q, dst_k, n, dim, stream);
    });
    return {qo, ko};
}

Tensor swiglu(const Tensor& input) {
    bf16(input, input);
    TORCH_CHECK(input.dim() == 3 && input.size(0) == 1 && input.size(2) == 28672 &&
                input.size(1) > 0 && input.size(1) <= 65536);
    c10_npu::NPUGuard guard(input.device());
    Tensor out = at::empty({1,input.size(1),14336},input.options());
    auto lane = c10_npu::getCurrentNPUStream();
    auto stream = lane.stream(false);
    auto src = input.data_ptr();
    auto dst = out.data_ptr();
    const auto rows = input.size(1);
    OpCommand::RunOpApi("H3Bf16SwiGLU", [=]() {
        return h3_swiglu(src, dst, rows, stream);
    });
    return out;
}
}  // namespace

TORCH_LIBRARY(h3_bf16, m) {
    m.def("mod(Tensor x, Tensor? factor, Tensor addend, int mode) -> Tensor");
    m.def("rotary(Tensor q, Tensor? k, Tensor cos, Tensor sin, bool h3) -> (Tensor, Tensor?)");
    m.def("swiglu(Tensor input) -> Tensor");
}
TORCH_LIBRARY_IMPL(h3_bf16, PrivateUse1, m) {
    m.impl("mod", TORCH_FN(mod));
    m.impl("rotary", TORCH_FN(rotary));
    m.impl("swiglu", TORCH_FN(swiglu));
}
