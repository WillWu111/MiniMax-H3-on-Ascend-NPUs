//! Thread-affine in-process NPU queue. Opaque lanes belong to the Rust
//! engine, while all tensor storage and kernel dispatch stay in torch_npu.
use super::{Dispatch, INVALID};
use std::cell::Cell;
use std::ffi::{c_int, c_void};
use std::ptr;
use std::thread::{self, ThreadId};

type Handle = *mut c_void;
const IDLE: u32 = 3;
const BLOCKS: [u32; 2] = [50, 48];
const FORWARDS: [u32; 2] = [4, 3];

extern "C" {
    fn h3_lane_create(device: c_int, out: *mut Handle) -> c_int;
    fn h3_lane_enter(lane: Handle) -> c_int;
    fn h3_lane_leave(lane: Handle) -> c_int;
    fn h3_lane_drop(lane: Handle) -> c_int;
}

struct Queue {
    thread: ThreadId,
    lanes: [Handle; 3],
    phase: Cell<u32>,
    running_blocks: Cell<bool>,
    forwards: [Cell<u32>; 2],
}

impl Queue {
    fn on_owner(&self) -> bool {
        self.thread == thread::current().id()
    }
    fn release(&mut self) -> c_int {
        let mut result = 0;
        for lane in &mut self.lanes {
            if !lane.is_null() {
                let rc = unsafe { h3_lane_drop(*lane) };
                *lane = ptr::null_mut();
                if rc != 0 {
                    result = rc;
                }
            }
        }
        result
    }
}

type Status = Result<(), c_int>;

fn check(code: c_int) -> Status {
    if code == 0 {
        Ok(())
    } else {
        Err(code)
    }
}

impl Queue {
    fn open(devices: &[c_int]) -> Result<Box<Self>, c_int> {
        let mut q = Box::new(Self {
            thread: thread::current().id(),
            lanes: [ptr::null_mut(); 3],
            phase: Cell::new(IDLE),
            running_blocks: Cell::new(false),
            forwards: Default::default(),
        });
        for (lane, &dev) in q.lanes.iter_mut().zip(devices) {
            // A split process owns only its local streams. The other side
            // uses the host callback for IPC, never an NPU context here.
            if dev == -1 {
                continue;
            }
            let rc = unsafe { h3_lane_create(dev, lane) };
            if rc != 0 {
                q.release();
                return Err(rc);
            }
        }
        Ok(q)
    }

    fn stage(&self, phase: usize, run: impl FnOnce() -> Status) -> Status {
        let lane = self.lanes[phase];
        if !self.on_owner() || self.phase.get() != IDLE {
            return Err(INVALID);
        }
        if lane.is_null() {
            self.phase.set(phase as u32);
            let result = run();
            self.phase.set(IDLE);
            return result;
        }
        unsafe {
            check(h3_lane_enter(lane))?;
        }
        self.phase.set(phase as u32);
        if phase != 1 {
            self.forwards[phase / 2].set(0);
        }
        let status = run();
        let leave = unsafe { h3_lane_leave(lane) };
        self.phase.set(IDLE);
        status?;
        check(leave)?;
        if phase != 1 && self.forwards[phase / 2].get() != FORWARDS[phase / 2] {
            return Err(-3);
        }
        Ok(())
    }
}

#[no_mangle]
unsafe extern "C" fn h3_queue_open(h3: c_int, ltx: c_int, out: *mut *mut Queue) -> c_int {
    if out.is_null() || !(-1..8).contains(&h3) || !(-1..8).contains(&ltx) || (h3 < 0 && ltx < 0) {
        return INVALID;
    }
    match Queue::open(&[h3, h3, ltx]) {
        Ok(q) => {
            *out = Box::into_raw(q);
            0
        }
        Err(rc) => rc,
    }
}

#[no_mangle]
unsafe extern "C" fn h3_queue_close(ptr: *mut Queue) -> c_int {
    let Some(q) = ptr.as_ref() else {
        return INVALID;
    };
    if !q.on_owner() || q.phase.get() != IDLE {
        return INVALID;
    }
    Box::from_raw(ptr).release()
}

// A callback may re-enter only for the sampler and the expected block stack.
// Never hold a mutable reference across it. Always restore the parent stream.
#[no_mangle]
unsafe extern "C" fn h3_queue_request(ptr: *const Queue, run: Option<Dispatch>) -> c_int {
    let (Some(q), Some(run)) = (ptr.as_ref(), run) else {
        return INVALID;
    };
    if !q.on_owner() || q.phase.get() != IDLE {
        return INVALID;
    }
    for phase in 0..3 {
        if let Err(rc) = q.stage(phase, || check(run(phase as u32, 0))) {
            return rc;
        }
    }
    0
}

#[no_mangle]
unsafe extern "C" fn h3_queue_blocks(
    ptr: *const Queue,
    stage: u32,
    count: u32,
    run: Option<Dispatch>,
) -> c_int {
    let (Some(q), Some(run)) = (ptr.as_ref(), run) else {
        return INVALID;
    };
    let i = stage as usize;
    if !q.on_owner()
        || i >= BLOCKS.len()
        || q.lanes[i * 2].is_null()
        || q.phase.get() != stage * 2
        || count != BLOCKS[i]
        || q.forwards[i].get() >= FORWARDS[i]
        || q.running_blocks.replace(true)
    {
        return INVALID;
    }
    for index in 0..count {
        let rc = run(stage, index);
        if rc != 0 {
            q.running_blocks.set(false);
            return rc;
        }
    }
    q.running_blocks.set(false);
    q.forwards[i].set(q.forwards[i].get() + 1);
    0
}

// One worker owns H3 and its audio decoder. The caller retains the original
// LTX queue. Channels carry only job IDs; tensor ownership stays in Torch.
type Batch = extern "C" fn(u32, u32, *const Queue) -> c_int;

#[repr(u32)]
#[derive(Clone, Copy)]
enum Task {
    H3,
    Audio,
    Map,
    Refine,
    Encode,
    Probe,
    Verify,
    Publish,
}

fn pipeline(q: &Queue, first: c_int, count: u32, run: Batch) -> Status {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::sync_channel;
    let cancelled = AtomicBool::new(false);
    let dispatch = |task: Task, id: u32, owner: *const Queue| -> Status {
        if cancelled.load(Ordering::Acquire) {
            return Err(-4);
        }
        let result = check(run(task as u32, id, owner));
        if result.is_err() {
            cancelled.store(true, Ordering::Release);
        }
        result
    };
    let dispatch = &dispatch;
    thread::scope(|scope| {
        // At most one coarse result can lead the consumer. Audio rendezvous
        // gates the next H3 launch; a slow encoder also backpressures LTX.
        let (video_tx, video_rx) = sync_channel(1);
        let (audio_tx, audio_rx) = sync_channel(0);
        let (rgb_tx, rgb_rx) = sync_channel(0);
        let coarse = scope.spawn(move || -> Status {
            let mut worker = Queue::open(&[first, first])?;
            let status = (|| {
                for id in 0..count {
                    worker.stage(0, || dispatch(Task::H3, id, &*worker))?;
                    video_tx.send(id).map_err(|_| -4)?;
                    worker.stage(1, || dispatch(Task::Audio, id, &*worker))?;
                    audio_tx.send(id).map_err(|_| -4)?;
                }
                Ok(())
            })();
            status.and(check(worker.release()))
        });
        let media = scope.spawn(move || -> Status {
            for id in rgb_rx {
                dispatch(Task::Encode, id, ptr::null())?;
                thread::scope(|checks| {
                    let probe = checks.spawn(move || dispatch(Task::Probe, id, ptr::null()));
                    let decode = dispatch(Task::Verify, id, ptr::null());
                    probe.join().map_err(|_| -5)?.and(decode)
                })?;
                dispatch(Task::Publish, id, ptr::null())?;
            }
            Ok(())
        });
        // Moving endpoints into this closure is essential: on error they
        // disconnect before join, waking any producer blocked in send().
        let fine = (move || -> Status {
            for id in 0..count {
                if video_rx.recv() != Ok(id) {
                    return Err(-4);
                }
                q.stage(2, || {
                    dispatch(Task::Map, id, q)?;
                    if audio_rx.recv() != Ok(id) {
                        return Err(-4);
                    }
                    dispatch(Task::Refine, id, q)
                })?;
                rgb_tx.send(id).map_err(|_| -4)?;
            }
            Ok(())
        })();
        let h3 = coarse.join().unwrap_or(Err(-5));
        let export = media.join().unwrap_or(Err(-5));
        for status in [h3, fine, export] {
            if status != Err(-4) {
                status?;
            }
        }
        fine.and(h3).and(export)
    })
}

#[no_mangle]
unsafe extern "C" fn h3_queue_pipeline(
    ptr: *const Queue,
    first: c_int,
    count: u32,
    run: Option<Batch>,
) -> c_int {
    let (Some(q), Some(run)) = (ptr.as_ref(), run) else {
        return INVALID;
    };
    if !q.on_owner()
        || q.phase.get() != IDLE
        || !(-1..8).contains(&first)
        || count == 0
        || q.lanes[2].is_null()
        || (first < 0) != q.lanes[0].is_null()
    {
        return INVALID;
    }
    match pipeline(q, first, count, run) {
        Ok(()) => 0,
        Err(rc) => rc,
    }
}
