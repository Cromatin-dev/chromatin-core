// Core atomics don't require 'std'.
// The core::sync::atomic module works seamlessly on bare-metal architectures.

use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicU8, Ordering};

const STATE_UNINIT: u8 = 0;
const STATE_WRITING: u8 = 1;
const STATE_READY: u8 = 2;

static STATE_GUARD: AtomicU8 = AtomicU8::new(STATE_UNINIT);

// Enforce compliance by wrapping shared state into UnsafeCell to notify LLVM about interior mutability.
// Aligned strictly to 64 bytes to prevent CPU cache-line false sharing anomalies.
#[repr(align(64))]
struct ChromatinLutContainer(UnsafeCell<[f32; 1025]>);
unsafe impl Sync for ChromatinLutContainer {}

static GLOBAL_RECIPROCAL_LUT: ChromatinLutContainer = ChromatinLutContainer(UnsafeCell::new([1.0; 1025]));

#[inline(always)]
pub fn get_chromatin_lut() -> &'static [f32; 1025] {
    // FAST PATH: Direct read with Acquire semantics ensures memory is synchronized across cores
    if STATE_GUARD.load(Ordering::Acquire) == STATE_READY {
        unsafe { return &*GLOBAL_RECIPROCAL_LUT.0.get(); }
    }

    // SLOW PATH: Double-checked atomic serialization gate to execute safe memory hydration
    match STATE_GUARD.compare_exchange(STATE_UNINIT, STATE_WRITING, Ordering::Acquire, Ordering::Acquire) {
        Ok(_) => {
            unsafe {
                let lut_ptr = GLOBAL_RECIPROCAL_LUT.0.get();
                for i in 1..=1024 {
                    (*lut_ptr)[i] = 1.0 / (i as f32);
                }
                // Enforce instruction synchronization: data must be flushed before exposing state
                STATE_GUARD.store(STATE_READY, Ordering::Release);
                &*lut_ptr
            }
        }
        Err(current_state) => {
            if current_state == STATE_READY {
                unsafe { return &*GLOBAL_RECIPROCAL_LUT.0.get(); }
            }
            // Active synchronization block: await state transition to eliminate dirty lookups
            while STATE_GUARD.load(Ordering::Acquire) == STATE_WRITING {
                core::hint::spin_loop(); // Prevent ALU core overheating via hardware execution hint
            }
            unsafe { &*GLOBAL_RECIPROCAL_LUT.0.get() }
        }
    }
}
