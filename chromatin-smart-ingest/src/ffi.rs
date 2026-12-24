use crate::ChunkerConfig;
use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(not(target_pointer_width = "64"))]
compile_error!("Chromatin C-ABI requires a 64-bit target architecture (x86_64 or aarch64).");


/*
 * =====================================================================================
 * PRODUCTION REVISION of chromatin-smart-ingest/src/ffi.rs 
 * -------------------------------------------------------------------------------------
 * [NOTE]  Explicit branch hints are omitted for universal Rust toolchain compatibility;
 *         use Profile-Guided Optimization (PGO) in production builds for branch tuning.
 * [FIX-1] Hard max_chunk_size guard inside SigmaFactor cell loop (force-closes before
 *         the next 64B cell would push the in-flight chunk past max_chunk_size) and
 *         strict '>' bound check in Polymerase (prevents premature 15360B truncation).
 * [FIX-3] Exact 40-byte C ABI for ChromatinFFIStateMachine (dead total_sad_odometer and
 *         ghost FLAG_STRIDE_RUPTURED removed; compile-time 64-bit target guards added):
 *         4 x 8B counters + f32 anchor + 1B packed flags + 3B explicit padding.
 * [FIX-4] Pre-write capacity fences before every split emission with stateful cursor
 *         rewind on BufferOverflow (prevents Index Out of Bounds panics and frame loss).
 * [FIX-5] Unified Phase 0 gatekeeping (bounds, ChunkerConfig invariants, and pointer
 *         alignment verified strictly before any dereferenced memory write).
 *
 * 40-BYTE OFFSET MAP  (#[repr(C, align(8))], 64-bit host: x86_64 / aarch64):
 *      0   session_id             u64
 *      8   hardware_carriage      usize (8B)
 *     16   logical_boundary       usize (8B)
 *     24   current_stride_start   usize (8B)
 *     32   anchor_lhc             f32
 *     36   flags                  u8  (bit map below)
 *     37   _pad                   [u8; 3]      (3B alignment padding)
 *   => size_of::<ChromatinFFIStateMachine>() == 40, alignment == 8
 *
 * FLAGS BIT MAP (byte offset 36):
 *   0b0000_0001  FLAG_STATE_VALID       state vector has been initialized
 *   0b0000_0010  FLAG_ANCHOR_DEFINED    local LHC anchor is latched
 *   0b0000_0100  FLAG_EOF_FINALIZED     stream tail has been committed
 *   0b0000_1000  FLAG_FSM_SIGMA         1 = SigmaFactor (slow) phase is armed
 * =====================================================================================
 */

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChromatinStatus {
    Success = 0,
    InvalidParameters = 1,
    BufferOverflow = 2,
    ExecutionPanic = 99,
    InvalidStateMismatch = 100,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ChromatinChunkBoundary {
    pub offset: usize,
    pub length: usize,
    pub lhc_value: f32,
    pub is_context_switch: u8,
}

#[repr(C, align(8))]
#[derive(Debug, Clone, Copy)]
pub struct ChromatinFFIStateMachine {
    pub session_id: u64,
    pub hardware_carriage: usize,
    pub logical_boundary: usize,
    pub current_stride_start: usize,
    pub anchor_lhc: f32,
    pub flags: u8,
    _pad: [u8; 3]
}

// Compile-time C-ABI layout guards (64-bit host target)
const _: () = assert!(core::mem::size_of::<ChromatinFFIStateMachine>() == 40);
const _: () = assert!(core::mem::align_of::<ChromatinFFIStateMachine>() == 8);
const _: () = assert!(core::mem::size_of::<ChromatinChunkBoundary>() == 24);
const _: () = assert!(core::mem::align_of::<ChromatinChunkBoundary>() == 8);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FsmState {
    Polymerase,
    SigmaFactor,
}

struct LocalFsmContext {
    stride_start: usize,
    chunk_start: usize,
    offset_carriage: usize,
    local_anchor_lhc: f32,
    is_anchor_defined: bool,
    eof_finalized: bool,
    active_state: FsmState,
}

impl ChromatinFFIStateMachine {
    pub const FLAG_STATE_VALID: u8 = 0b0000_0001;
    pub const FLAG_ANCHOR_DEFINED: u8 = 0b0000_0010;
    pub const FLAG_EOF_FINALIZED: u8 = 0b0000_0100;
    pub const FLAG_FSM_SIGMA: u8 = 0b0000_1000;

    // Phase 1 (Hydration): unpacks C-ABI state into stack-isolated locals.
    #[inline(always)]
    fn hydrate(&self) -> LocalFsmContext {
        LocalFsmContext {
            stride_start: self.current_stride_start,
            chunk_start: self.logical_boundary,
            offset_carriage: self.hardware_carriage,
            local_anchor_lhc: self.anchor_lhc,
            is_anchor_defined: (self.flags & Self::FLAG_ANCHOR_DEFINED) != 0,
            eof_finalized: false,
            active_state: if (self.flags & Self::FLAG_FSM_SIGMA) != 0 {
                FsmState::SigmaFactor
            } else {
                FsmState::Polymerase
            },
        }
    }

    // Phase 3 (Flush): commits stack-isolated locals back into 40B C-ABI state.
    #[inline(always)]
    fn flush(&mut self, ctx: &LocalFsmContext) {
        self.current_stride_start = ctx.stride_start;
        self.logical_boundary = ctx.chunk_start;
        self.hardware_carriage = ctx.offset_carriage;
        self.anchor_lhc = ctx.local_anchor_lhc;

        let mut flags = Self::FLAG_STATE_VALID;
        if ctx.is_anchor_defined {
            flags |= Self::FLAG_ANCHOR_DEFINED;
        }
        if ctx.eof_finalized {
            flags |= Self::FLAG_EOF_FINALIZED;
        }
        if ctx.active_state == FsmState::SigmaFactor {
            flags |= Self::FLAG_FSM_SIGMA;
        }
        self.flags = flags;
    }

}

/// Processes an input byte buffer through the two-phase Vector FSM to detect structural chunk boundaries.
///
/// # C-ABI BufferOverflow & Re-entrancy Contract (CRITICAL)
/// - If this function returns `ChromatinStatus::BufferOverflow`:
///   1. Read the valid boundaries from `out_splits_ptr[0..*out_splits_count]`.
///   2. Re-invoke this function with the **EXACT SAME** `base_data_ptr`, `total_data_len`,
///      `incoming_session_id`, and `state_ptr` (do **NOT** advance `base_data_ptr` by
///      `*out_consumed_bytes` and do **NOT** mutate the underlying buffer until `Success` is returned).
///   3. Provide a fresh/cleared `out_splits_ptr` buffer for the remaining boundaries.
/// - Only after `ChromatinStatus::Success` is returned may the caller advance or free `base_data_ptr`.
#[no_mangle]
pub unsafe extern "C" fn chromatin_process_buffer_monolith(
    config_delta_threshold: f32,
    config_min_chunk_size: usize,
    config_max_chunk_size: usize,
    incoming_session_id: u64,
    base_data_ptr: *const u8,
    total_data_len: usize,
    start_analysis_offset: usize,
    state_ptr: *mut ChromatinFFIStateMachine,
    out_splits_ptr: *mut ChromatinChunkBoundary,
    out_splits_capacity: usize,
    out_splits_count: *mut usize,
    out_consumed_bytes: *mut usize,
) -> ChromatinStatus {
    // --- PHASE 0: GATEKEEPING, CONFIG SANITIZATION & POINTER ALIGNMENT ---
    if out_splits_capacity == 0
        || out_splits_capacity > isize::MAX as usize / core::mem::size_of::<ChromatinChunkBoundary>()
        || out_splits_count.is_null()
        || out_consumed_bytes.is_null()
        || base_data_ptr.is_null()
        || out_splits_ptr.is_null()
        || state_ptr.is_null()
        || total_data_len < 1024
        || total_data_len > isize::MAX as usize
        || start_analysis_offset >= total_data_len
        || config_max_chunk_size < 1024
        || config_min_chunk_size < 128
        || config_min_chunk_size > config_max_chunk_size
        || config_delta_threshold <= 0.0
        || !config_delta_threshold.is_finite()
    {
        return ChromatinStatus::InvalidParameters;
    }

    if !out_splits_ptr.is_aligned()
        || !state_ptr.is_aligned()
        || !out_splits_count.is_aligned()
        || !out_consumed_bytes.is_aligned()   
    {
        return ChromatinStatus::InvalidParameters;
    }

    std::ptr::write(out_splits_count, 0);
    std::ptr::write(out_consumed_bytes, start_analysis_offset);

    let mut state_snapshot = std::ptr::read(state_ptr);

    if (state_snapshot.flags & ChromatinFFIStateMachine::FLAG_STATE_VALID) == 0 {
        state_snapshot.session_id = incoming_session_id;
        state_snapshot.flags = ChromatinFFIStateMachine::FLAG_STATE_VALID;
        state_snapshot.current_stride_start = start_analysis_offset;
        state_snapshot.logical_boundary = start_analysis_offset;
        state_snapshot.hardware_carriage = 0;
        state_snapshot.anchor_lhc = -1.0;
    } else if state_snapshot.session_id != incoming_session_id {
        return ChromatinStatus::InvalidStateMismatch;
    }

    if (state_snapshot.flags & ChromatinFFIStateMachine::FLAG_EOF_FINALIZED) != 0 {
        std::ptr::write(out_consumed_bytes, state_snapshot.logical_boundary);
        return ChromatinStatus::Success;
    }

    // Validate hydrated state invariants before entering Phase 1
    if state_snapshot.current_stride_start.saturating_add(state_snapshot.hardware_carriage) > total_data_len
        || state_snapshot.logical_boundary
            > state_snapshot.current_stride_start.saturating_add(state_snapshot.hardware_carriage)
        || state_snapshot.hardware_carriage >= 1024
        || state_snapshot.hardware_carriage % 64 != 0
    {
        return ChromatinStatus::InvalidParameters;
    }

    // --- PHASE 1: HYDRATION (Pure stack isolation pattern) ---
    let LocalFsmContext {
        mut stride_start,
        mut chunk_start,
        mut offset_carriage,
        mut local_anchor_lhc,
        mut is_anchor_defined,
        mut eof_finalized,
        mut active_state,
    } = state_snapshot.hydrate();

    let rust_config = ChunkerConfig {
        delta_threshold: config_delta_threshold,
        min_chunk_size: config_min_chunk_size,
        max_chunk_size: config_max_chunk_size,
    };

    let mut local_splits_buffer = [ChromatinChunkBoundary {
        offset: 0,
        length: 0,
        lhc_value: 0.0,
        is_context_switch: 0,
    }; 256];
    let mut local_splits_idx: usize = 0;
    let mut slow_byte_counter: usize = 0;

    // --- PHASE 2: TWO-PHASE VECTOR STATE MACHINE ---
    let result = catch_unwind(AssertUnwindSafe(|| -> (usize, ChromatinStatus) {
        let full_data_slice = unsafe { std::slice::from_raw_parts(base_data_ptr, total_data_len) };
        let lut = chromatin_lhc::lut::get_chromatin_lut();
        let max_splits_limit = out_splits_capacity.min(local_splits_buffer.len());

        while stride_start < total_data_len || chunk_start < total_data_len {
            // Single entry capacity guard fence (1 outer iteration emits at most 1 chunk)
            if local_splits_idx >= max_splits_limit 
            {
                return (local_splits_idx, ChromatinStatus::BufferOverflow);
            }
            // Drain unfinalized EOF tail left after a BufferOverflow on an exact 1024B boundary
            if stride_start >= total_data_len {
                local_splits_buffer[local_splits_idx] = ChromatinChunkBoundary {
                    offset: chunk_start,
                    length: total_data_len - chunk_start,
                    lhc_value: if is_anchor_defined { local_anchor_lhc } else { 0.0 },
                    is_context_switch: 0,    
                };
                local_splits_idx += 1;
                chunk_start = total_data_len;
                eof_finalized = true;
                break;
            }
            // Force high-precision 64B scanning on the incomplete terminal stride (< 1024B)
            if total_data_len - stride_start < 1024 {
                if active_state != FsmState::SigmaFactor {
                    slow_byte_counter = 0;
                }
                active_state = FsmState::SigmaFactor;
            }
            let current_chunk_len = (stride_start + offset_carriage).saturating_sub(chunk_start);

            match active_state {
                FsmState::Polymerase => {
                    // Case 1: Chunk has already reached or exceeded max_chunk_size -> emit immediately.
                    if current_chunk_len >= rust_config.max_chunk_size {
                        local_splits_buffer[local_splits_idx] = ChromatinChunkBoundary {
                            offset: chunk_start,
                            length: stride_start - chunk_start,
                            lhc_value: if is_anchor_defined { local_anchor_lhc } else { 0.0 },
                            is_context_switch: 0,
                        };
                        local_splits_idx += 1;
                        chunk_start = stride_start;
                        is_anchor_defined = false;
                        continue;
                    }

                    // Case 2: Less than 1024B remaining before max_chunk_size (e.g., after an
                    // intra-stride SigmaFactor cut at offset 960). Transition to 64B SigmaFactor
                    // scanning to fill the remaining budget up to max_chunk_size without emitting
                    // a premature sub-min_chunk_size fragment.
                    if current_chunk_len.saturating_add(1024) > rust_config.max_chunk_size {
                        slow_byte_counter = 0;
                        active_state = FsmState::SigmaFactor;
                        continue;
                    }

                    offset_carriage = 0;
                    let mut stride_sad_accumulator: u64 = 0;
                    let mut is_terminal_reached = false;

                    // 0% OVERHEAD MARCH: Incremental 64B streaming across the 1024B macro-stride
                    while offset_carriage < 1024 {
                        let absolute_pos = stride_start + offset_carriage;
                        let micro_block = &full_data_slice[absolute_pos..(absolute_pos + 64)];
                        let (step_sad, _, _) = chromatin_lhc::calculate_lhc_raw(micro_block);
                        stride_sad_accumulator = stride_sad_accumulator.wrapping_add(step_sad);
                        offset_carriage += 64;

                        // ZERO-COST CALIBRATION: Latches anchor at 128-byte milestone
                        if offset_carriage == 128 && !is_anchor_defined {
                            local_anchor_lhc = (stride_sad_accumulator as f32) * lut[128];
                            is_anchor_defined = true;
                        }

                        if absolute_pos + 64 >= total_data_len { is_terminal_reached = true;}
                    }
                    // Stride-level normalization via L1-LUT multiplication
                    let local_stride_lhc = (stride_sad_accumulator as f32) * lut[1024];

                    let delta = (local_stride_lhc - local_anchor_lhc).abs();

                    if delta >= rust_config.delta_threshold {
                        offset_carriage = 0;
                        slow_byte_counter = 0;
                        active_state = FsmState::SigmaFactor;
                    } else {
                        // If the end of the stride coincides with the end of the data frame
                        if is_terminal_reached {
                            local_splits_buffer[local_splits_idx] = ChromatinChunkBoundary {
                                offset: chunk_start,
                                length: total_data_len - chunk_start,
                                lhc_value: local_anchor_lhc,
                                is_context_switch: 0,
                            };
                            local_splits_idx += 1;
                            chunk_start = total_data_len;
                            eof_finalized = true;
                            break;
                        }
                        stride_start += 1024;
                        offset_carriage = 0;

                        if (stride_start - chunk_start) >= rust_config.max_chunk_size {

                            local_splits_buffer[local_splits_idx] = ChromatinChunkBoundary {
                                offset: chunk_start,
                                length: stride_start - chunk_start,
                                lhc_value: local_stride_lhc,
                                is_context_switch: 0,
                            };
                            local_splits_idx += 1;
                            chunk_start = stride_start;
                            is_anchor_defined = false;
                        }
                    }
                }

                FsmState::SigmaFactor => {
                    let mut hit_terminal = false;
                    let mut slow_sad_accumulator: u64 = 0;

                    while offset_carriage < 1024 {
                        let absolute_pos = stride_start + offset_carriage;
                        if absolute_pos + 64 > total_data_len {
                            hit_terminal = true;
                            break;
                        }

                        offset_carriage += 64;
                        slow_byte_counter += 64;

                        // [FIX-2] True O(N) linear accumulation over the traversed 64B cell
                        let cell_end = stride_start + offset_carriage;
                        let micro_block = &full_data_slice[(cell_end - 64)..cell_end];
                        let (step_sad, _, _) = chromatin_lhc::calculate_lhc_raw(micro_block);
                        slow_sad_accumulator = slow_sad_accumulator.wrapping_add(step_sad);

                        let local_sub_lhc =
                            (slow_sad_accumulator as f32) * lut[slow_byte_counter.min(1024)];

                        // [FIX-5] Mutually exclusive anchor calibration vs. rupture evaluation
                        if slow_byte_counter == 128 && !is_anchor_defined {
                            local_anchor_lhc = local_sub_lhc;
                            is_anchor_defined = true;
                        } else if slow_byte_counter >= 128 && is_anchor_defined {
                            let delta = (local_sub_lhc - local_anchor_lhc).abs();
                            let chunk_cut_point =
                                (stride_start + offset_carriage).saturating_sub(64);
                            let candidate_len = chunk_cut_point.saturating_sub(chunk_start);
 
                            // Priority 1: Structural context switch takes precedence over max_chunk_size

                            if delta >= rust_config.delta_threshold
                                && candidate_len >= rust_config.min_chunk_size    
                            {
                                local_splits_buffer[local_splits_idx] = ChromatinChunkBoundary {
                                    offset: chunk_start,
                                    length: candidate_len,
                                    lhc_value: local_anchor_lhc,
                                    is_context_switch: 1,
                                };
                                local_splits_idx += 1;
                                chunk_start = chunk_cut_point;
                                is_anchor_defined = false;
                                slow_byte_counter = 0;
                                if offset_carriage < 1024 {
                                    offset_carriage = offset_carriage.saturating_sub(64);
                                }
                                break;
                            }                            
                        }
                        // Priority 2: Hard max_chunk_size cap if no structural rupture fired on this step
                        let cell_end = stride_start + offset_carriage;
                        let in_flight_len = cell_end.saturating_sub(chunk_start);
                        if in_flight_len > 0 && in_flight_len + 64 > rust_config.max_chunk_size {
                            local_splits_buffer[local_splits_idx] = ChromatinChunkBoundary {
                                offset: chunk_start,
                                length: in_flight_len,
                                lhc_value: if is_anchor_defined { local_anchor_lhc } else { 0.0 },
                                is_context_switch: 0,
                            };
                            local_splits_idx += 1;
                            chunk_start = cell_end;
                            is_anchor_defined = false;
                            slow_byte_counter = 0;
                            break;  
                        }                      
                    }

                    if hit_terminal {
                        // EOF inside the current stride window: commit the final tail.
                        local_splits_buffer[local_splits_idx] = ChromatinChunkBoundary {
                            offset: chunk_start,
                            length: total_data_len - chunk_start,
                            lhc_value: if is_anchor_defined { local_anchor_lhc } else { 0.0 },
                            is_context_switch: 0,
                        };
                        local_splits_idx += 1;
                        chunk_start = total_data_len;
                        eof_finalized = true;
                        break;
                    }
                    if offset_carriage >= 1024 {
                        // Full 1024B stride examined: advance to the next stride immediately
                        // so offset_carriage == 1024 never leaks into Flush on BufferOverflow.
                        stride_start += 1024;
                        offset_carriage = 0;
                        active_state = FsmState::Polymerase;

                        // Handle exact-multiple EOF (total_data_len % 1024 == 0)
                        if stride_start >= total_data_len {
                            if chunk_start < total_data_len {
                                if local_splits_idx >= max_splits_limit {
                                    return (local_splits_idx, ChromatinStatus::BufferOverflow);
                                }
                                local_splits_buffer[local_splits_idx] = ChromatinChunkBoundary {
                                    offset: chunk_start,
                                    length: total_data_len - chunk_start,
                                    lhc_value: if is_anchor_defined { local_anchor_lhc } else { 0.0 },
                                    is_context_switch: 0,
                                };
                                local_splits_idx += 1;
                                chunk_start = total_data_len;
                            }
                            eof_finalized = true;
                            break;
                        }

                        if (stride_start - chunk_start) >= rust_config.max_chunk_size {
                            if local_splits_idx >= max_splits_limit {
                                return (local_splits_idx, ChromatinStatus::BufferOverflow);
                            }
                            local_splits_buffer[local_splits_idx] = ChromatinChunkBoundary {
                                offset: chunk_start,
                                length: stride_start - chunk_start,
                                lhc_value: if is_anchor_defined { local_anchor_lhc } else { 0.0 },
                                is_context_switch: 0,
                            };
                            local_splits_idx += 1;
                            chunk_start = stride_start;
                            is_anchor_defined = false;
                        }
                    }
                }
            }
        }

        (local_splits_idx, ChromatinStatus::Success)
    }));

    // --- PHASE 3: FLUSH (Transactional state commitment frame) ---
    match result {
        Ok((idx, status)) => {
            if status == ChromatinStatus::Success || status == ChromatinStatus::BufferOverflow {
                let safe_flush_limit = idx.min(out_splits_capacity).min(local_splits_buffer.len());

                for i in 0..safe_flush_limit {
                    std::ptr::write(out_splits_ptr.add(i), local_splits_buffer[i]);
                }

                std::ptr::write(out_splits_count, safe_flush_limit);
                std::ptr::write(out_consumed_bytes, chunk_start);

                state_snapshot.flush(&LocalFsmContext {
                    stride_start,
                    chunk_start,
                    offset_carriage,
                    local_anchor_lhc,
                    is_anchor_defined,
                    eof_finalized,
                    active_state,
                });
                std::ptr::write(state_ptr, state_snapshot);
            }
            status
        }
        Err(_) => ChromatinStatus::ExecutionPanic,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fsm_reentrant_overflow_and_exact_eof() {
        // 1. Segment 1: 4096 bytes of uniform text ('A', LHC = 0.0)
        let mut data = vec![b'A'; 4096];

        // 2. Segment 2: 4096 bytes of high-entropy pseudo-random stream (LHC ~ 85.3)
        let mut seed: u32 = 0x1234_5678;
        for _ in 0..4096 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((seed >> 24) as u8);
        }

        // 3. Segment 3: 4096 bytes of uniform text ('B', LHC = 0.0)
        data.extend(std::iter::repeat(b'B').take(4096));

        let mut state = ChromatinFFIStateMachine {
            session_id: 0,
            hardware_carriage: 0,
            logical_boundary: 0,
            current_stride_start: 0,
            anchor_lhc: 0.0,
            flags: 0,
            _pad: [0; 3],
        };

        let mut out_splits = [ChromatinChunkBoundary {
            offset: 0,
            length: 0,
            lhc_value: 0.0,
            is_context_switch: 0,
        }; 1];
        let mut out_count: usize = 0;
        let mut out_consumed: usize = 0;

        let mut total_covered = 0usize;
        let mut prev_end = 0usize;
        let mut loops = 0usize;
        let mut context_switches = 0usize;

        loop {
            loops += 1;
            assert!(loops < 100, "Infinite loop guard triggered");
            let status = unsafe {
                chromatin_process_buffer_monolith(
                    25.0,
                    128,
                    8192,
                    0xDEAD_BEEF,
                    data.as_ptr(),
                    data.len(),
                    0,
                    &mut state,
                    out_splits.as_mut_ptr(),
                    1,
                    &mut out_count,
                    &mut out_consumed,
                )
            };

            for item in &out_splits[..out_count] {
                assert_eq!(item.offset, prev_end, "Gap or overlap detected");
                assert!(item.length > 0 && item.length <= 8192);
                if item.is_context_switch == 1 {
                    context_switches += 1;
                }
                prev_end += item.length;
                total_covered += item.length;
            }

            if status == ChromatinStatus::Success {
                break;
            }
            assert_eq!(status, ChromatinStatus::BufferOverflow);
        }

        assert_eq!(total_covered, data.len());
        assert_eq!(out_consumed, data.len());
        assert!(
            context_switches >= 2,
            "Expected at least 2 context switches (Text -> Binary -> Text), got {}",
            context_switches
        );
        assert_ne!(state.flags & ChromatinFFIStateMachine::FLAG_EOF_FINALIZED, 0);
    }


    #[test]
    fn test_session_mismatch_and_phase0_guards() {
        let data = vec![b'X'; 4096];
        let mut state = ChromatinFFIStateMachine {
            session_id: 0,
            hardware_carriage: 0,
            logical_boundary: 0,
            current_stride_start: 0,
            anchor_lhc: 0.0,
            flags: 0,
            _pad: [0; 3],
        };
        let mut out = [ChromatinChunkBoundary {
            offset: 0,
            length: 0,
            lhc_value: 0.0,
            is_context_switch: 0,
        }; 4];
        let mut cnt = 0usize;
        let mut cons = 0usize;

        let s1 = unsafe {
            chromatin_process_buffer_monolith(
                25.0, 128, 4096, 111, data.as_ptr(), data.len(), 0,
                &mut state, out.as_mut_ptr(), 4, &mut cnt, &mut cons,
            )
        };
        assert_eq!(s1, ChromatinStatus::Success);

        // Attempted call with foreign session_id = 222
        let s2 = unsafe {
            chromatin_process_buffer_monolith(
                25.0, 128, 4096, 222, data.as_ptr(), data.len(), 0,
                &mut state, out.as_mut_ptr(), 4, &mut cnt, &mut cons,
            )
        };
        assert_eq!(s2, ChromatinStatus::InvalidStateMismatch);
    }

    #[test]
    fn test_cross_isa_stride_boundary_behavior() {
        // Reproduces the 1024B macro-stride boundary case where W=32 (x86_64) vs W=16 (aarch64)
        // overlapping tail duplication differs by up to 255/64 (~3.98) across 16 x 64B cells:
        //   - x86_64 (W=32): cell LHC = 25.3125 >= 25.0 -> triggers SigmaFactor cut
        //   - aarch64 (W=16): cell LHC = 21.328125 < 25.0 -> stays in Polymerase
        let mut cell = [0u8; 64];
        for i in 0..32 {
            cell[i * 2 + 1] = 15;
        }
        cell[31] = 0;
        cell[32] = 255;
        cell[33] = 0;
        cell[47] = 0;
        cell[48] = 0;

        let mut stream = vec![0u8; 1024];
        for _ in 0..16 {
            stream.extend_from_slice(&cell);
        }

        let mut state = ChromatinFFIStateMachine {
            session_id: 0,
            hardware_carriage: 0,
            logical_boundary: 0,
            current_stride_start: 0,
            anchor_lhc: 0.0,
            flags: 0,
            _pad: [0; 3],
        };
        let mut out = [ChromatinChunkBoundary {
            offset: 0,
            length: 0,
            lhc_value: 0.0,
            is_context_switch: 0,
        }; 8];
        let mut cnt = 0usize;
        let mut cons = 0usize;

        let status = unsafe {
            chromatin_process_buffer_monolith(
                25.0,
                128,
                8192,
                0xABCD_1234,
                stream.as_ptr(),
                stream.len(),
                0,
                &mut state,
                out.as_mut_ptr(),
                8,
                &mut cnt,
                &mut cons,
            )
        };

        assert_eq!(status, ChromatinStatus::Success);
        assert_eq!(cons, stream.len());

        let total_len: usize = out[..cnt].iter().map(|b| b.length).sum();
        assert_eq!(total_len, stream.len());

        let switches = out[..cnt].iter().filter(|b| b.is_context_switch == 1).count();
        #[cfg(target_arch = "x86_64")]
        assert!(
            switches >= 1,
            "Expected x86_64 AVX2 (LHC=25.3125 >= 25.0) to trigger at least 1 context switch"
        );
        #[cfg(target_arch = "aarch64")]
        assert_eq!(
            switches, 0,
            "Expected aarch64 NEON (LHC=21.328125 < 25.0) to remain below threshold"
        );        
    }
    #[test]
    fn test_miri_uninit_c_abi_out_buffers() {
        use std::mem::MaybeUninit;

        let mut data = vec![b'A'; 2048];
        let mut seed: u32 = 0x9E37_79B9;
        for _ in 0..2048 {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            data.push((seed >> 24) as u8);
        }

        let mut state = ChromatinFFIStateMachine {
            session_id: 0,
            hardware_carriage: 0,
            logical_boundary: 0,
            current_stride_start: 0,
            anchor_lhc: 0.0,
            flags: 0,
            _pad: [0; 3],
        };

        // Pass genuinely uninitialized C-style stack buffers to verify ptr::write safety under Miri
        let mut out_splits = [MaybeUninit::<ChromatinChunkBoundary>::uninit(); 4];
        let mut out_count = MaybeUninit::<usize>::uninit();
        let mut out_consumed = MaybeUninit::<usize>::uninit();

        let status = unsafe {
            chromatin_process_buffer_monolith(
                25.0,
                128,
                8192,
                0xCAFE_BABE,
                data.as_ptr(),
                data.len(),
                0,
                &mut state,
                out_splits.as_mut_ptr() as *mut ChromatinChunkBoundary,
                4,
                out_count.as_mut_ptr(),
                out_consumed.as_mut_ptr(),
            )
        };

        assert_eq!(status, ChromatinStatus::Success);
        let count = unsafe { out_count.assume_init() };
        let consumed = unsafe { out_consumed.assume_init() };
        assert!(count >= 2);
        assert_eq!(consumed, data.len());

        let mut total_len = 0usize;
        for i in 0..count {
            let item = unsafe { out_splits[i].assume_init() };
            total_len += item.length;
        }
        assert_eq!(total_len, data.len());
    }

}