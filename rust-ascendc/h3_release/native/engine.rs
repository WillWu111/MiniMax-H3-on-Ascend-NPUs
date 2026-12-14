//! Synchronous scheduling ABI: the caller's thread owns Torch's device and collective context.
//! Only pooled NPU lanes outlive a request. No tensor, model or callback does.
#[cfg(h3_npu)]
mod npu;
use std::ffi::c_int;

type Dispatch = extern "C" fn(u32, u32) -> c_int;
const INVALID: c_int = -1;

#[no_mangle]
pub extern "C" fn h3_pipeline_v1(devices: u32, launch: Option<Dispatch>) -> c_int {
    let Some(launch) = launch else { return INVALID };
    if !matches!(devices, 1 | 2 | 4 | 8) {
        return INVALID;
    }
    // Both the audio decoder and the text encoders are singletons. No consumer may
    // observe an unfinished latent, including when a torchrun worker fails.
    for (stage, ranks) in [(0, 1), (1, devices), (2, 1), (3, devices)] {
        let status = launch(stage, ranks);
        if status != 0 {
            return status;
        }
    }
    0
}

#[repr(u32)]
enum Op {
    Predict = 0,
    Euler = 1,
    FuseAndRenoise = 2,
}

#[no_mangle]
pub extern "C" fn h3_sample_v1(ltx: u32, steps: u32, dispatch: Option<Dispatch>) -> c_int {
    let Some(dispatch) = dispatch else {
        return INVALID;
    };
    if !matches!((ltx, steps), (0, 2 | 4) | (1, 3)) {
        return INVALID;
    }
    for step in 0..steps {
        // The next forward depends on the committed update. In particular the
        // original Gaussian is consumed only by LTX's first update.
        let update = if ltx == 1 && step == 0 {
            Op::FuseAndRenoise
        } else {
            Op::Euler
        };
        for op in [Op::Predict, update] {
            let status = dispatch(op as u32, step);
            if status != 0 {
                return status;
            }
        }
    }
    0
}

/// Choose a stable prefix of complete blocks. The budget excludes activations,
/// shared modules and the live streamed block. Never split a block across devices.
///
/// # Safety
/// `sizes` must point to `count` readable u64 values for the duration of this call.
#[no_mangle]
pub unsafe extern "C" fn h3_resident_v1(sizes: *const u64, count: u32, mut budget: u64) -> c_int {
    if sizes.is_null() || count > 1024 {
        return INVALID;
    }
    // SAFETY: the binding supplies exactly count contiguous u64 sizes for this call.
    for (index, &size) in std::slice::from_raw_parts(sizes, count as usize)
        .iter()
        .enumerate()
    {
        if size > budget {
            return index as c_int;
        }
        budget -= size;
    }
    count as c_int
}
