// Only the torch_npu C++ ABI lives here. Do not use raw ACL events behind
// torch_npu's asynchronous host submission queue.
#include <torch_npu/csrc/core/npu/NPUEvent.h>
#include <cstdio>
#include <memory>
#include <optional>

namespace {
using namespace c10_npu;
struct Lane {
    explicit Lane(c10::DeviceIndex device) : work(getNPUStreamFromPool(device)) {}
    NPUStream work;
    std::optional<NPUStream> parent;
    NPUEvent ready, done;
};
template<class F> int checked(F f) noexcept {
    try {
        f();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr,"H3 torch_npu stream: %s\n", e.what());
        return -2;
    } catch (...) {
        return -2;
    }
}
}

extern "C" int h3_lane_create(int device, Lane** out) noexcept {
    return checked([&] {
        c10_npu::NPUGuard guard(static_cast<c10::DeviceIndex>(device));
        *out = new Lane(guard.current_device().index());
    });
}

extern "C" int h3_lane_enter(Lane* lane) noexcept {
    return checked([&] {
        auto device = lane->work.device_index();
        c10_npu::NPUGuard guard(device);
        auto current = c10_npu::getCurrentNPUStream(device);
        TORCH_CHECK(!lane->parent && current != lane->work, "invalid nested H3 stream");
        lane->ready.record(current);
        lane->ready.block(lane->work);
        c10_npu::setCurrentNPUStream(lane->work);
        lane->parent = current;
    });
}

extern "C" int h3_lane_leave(Lane* lane) noexcept {
    return checked([&] {
        auto device = lane->work.device_index();
        c10_npu::NPUGuard guard(device);
        auto parent = lane->parent.value();
        auto current = c10_npu::getCurrentNPUStream(device);
        c10_npu::setCurrentNPUStream(parent);
        lane->parent.reset();
        TORCH_CHECK(current == lane->work, "forward changed the H3 stream");
        lane->done.record(lane->work);
        lane->done.block(parent);
    });
}

extern "C" int h3_lane_drop(Lane* lane) noexcept {
    return checked([&] {
        c10_npu::NPUGuard guard(lane->work.device_index());
        std::unique_ptr<Lane> owned(lane);
        lane->work.synchronize();
    });
}
