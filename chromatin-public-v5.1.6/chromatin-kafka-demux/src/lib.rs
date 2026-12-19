use std::panic::{catch_unwind, AssertUnwindSafe};

#[cfg(not(target_pointer_width = "64"))]
compile_error!("Chromatin C-ABI requires a 64-bit target architecture (x86_64 or aarch64).");


#[repr(C)]
pub struct ChromatinDemuxConfig {
    pub lhc_bypass_threshold: f32, 
    pub max_batch_messages: usize,  
}

#[repr(C)]
pub struct ChromatinKafkaMessage {
    pub msg_id: u64,         
    pub data_ptr: *const u8, 
    pub data_len: usize,     
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ChromatinDemuxResult {
    pub msg_id: u64,         
    pub lhc_value: f32,      
    pub is_binary_bypass: u8, 
}

#[repr(C)]
pub enum ChromatinDemuxStatus {
    Success = 0,
    InvalidParameters = 1,
    BufferOverflow = 2, 
    ExecutionPanic = 99,
}

// Compile-time C-ABI layout guards (64-bit host target)
const _: () = assert!(core::mem::size_of::<ChromatinDemuxConfig>() == 16);
const _: () = assert!(core::mem::size_of::<ChromatinKafkaMessage>() == 24);
const _: () = assert!(core::mem::size_of::<ChromatinDemuxResult>() == 16);

/// 100% Branchless auto-correlation, zero pipeline stalls, cross-lane compliant.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn evaluate_stride_periodicity_avx2(window_ptr: *const u8) -> u32 {
    use core::arch::x86_64::*;

    let v_low = _mm256_loadu_si256(window_ptr as *const __m256i);
    let v_high = _mm256_loadu_si256(window_ptr.add(32) as *const __m256i);

    // CROSS-LANE BRIDGE: Constructs [v_low[16..31], v_high[0..15]] so _mm256_alignr_epi8
    // performs a true contiguous 32-byte sliding shift across the 128-bit lane boundary.
    let v_cross = _mm256_permute2x128_si256(v_low, v_high, 0x21);

    let v_shift_2 = _mm256_alignr_epi8(v_cross, v_low, 2);
    let mask_eq_2 = _mm256_cmpeq_epi8(v_low, v_shift_2);
    let bitmask_2 = _mm256_movemask_epi8(mask_eq_2) as u32 & 0x00FFFFFF;

    let v_shift_3 = _mm256_alignr_epi8(v_cross, v_low, 3);
    let mask_eq_3 = _mm256_cmpeq_epi8(v_low, v_shift_3);
    let bitmask_3 = _mm256_movemask_epi8(mask_eq_3) as u32 & 0x00FFFFFF;

    let v_shift_4 = _mm256_alignr_epi8(v_cross, v_low, 4);
    let mask_eq_4 = _mm256_cmpeq_epi8(v_low, v_shift_4);
    let bitmask_4 = _mm256_movemask_epi8(mask_eq_4) as u32 & 0x00FFFFFF;

    let v_shift_8 = _mm256_alignr_epi8(v_cross, v_low, 8);
    let mask_eq_8 = _mm256_cmpeq_epi8(v_low, v_shift_8);
    let bitmask_8 = _mm256_movemask_epi8(mask_eq_8) as u32 & 0x00FFFFFF;

    let v_shift_16 = _mm256_alignr_epi8(v_cross, v_low, 16);
    let mask_eq_16 = _mm256_cmpeq_epi8(v_low, v_shift_16);
    let bitmask_16 = _mm256_movemask_epi8(mask_eq_16) as u32;

    let m2 = bitmask_2.count_ones();
    let m3 = bitmask_3.count_ones();
    let m4 = bitmask_4.count_ones();
    let m8 = bitmask_8.count_ones();
    let m16 = bitmask_16.count_ones();

    if m2 >= 19 || m3 >= 19 || m4 >= 19 || m8 >= 19 || m16 >= 25 { 1 } else { 0 }

}

/// Three-point micro sampling guard avoiding technical message headers.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn chromatin_check_message_periodicity_three_point(
    data_ptr: *const u8,
    data_len: usize
) -> u32 {
    if data_ptr.is_null() || data_len < 1024 { return 0; }

    let payload_ptr = data_ptr.add(32);
    let usable_len = data_len - 32;

    let ptr_start  = payload_ptr;
    let ptr_middle = payload_ptr.add(usable_len / 2);
    let ptr_end    = payload_ptr.add(usable_len - 64); // Hardened end boundary guard

    let res_1 = evaluate_stride_periodicity_avx2(ptr_start);
    if res_1 == 0 { return 0; } 

    let res_2 = evaluate_stride_periodicity_avx2(ptr_middle);
    let res_3 = evaluate_stride_periodicity_avx2(ptr_end);

    if res_2 == 1 && res_3 == 1 { 3 } 
    else if res_2 == 1 && res_3 == 0 { 2 } 
    else { 0 }
}

/// 100% branchless 5-circuit auto-correlation for ARM64 NEON (strides: 2, 3, 4, 8, 16 bytes).
/// Uses identical 24-byte (>= 19/24) and 32-byte (>= 25/32) thresholds as AVX2 for cross-ISA parity.
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn evaluate_stride_periodicity_neon(window_ptr: *const u8) -> u32 {
    use core::arch::aarch64::*;

    // Load 48 contiguous bytes across three 128-bit NEON registers:
    // v0 = [0..15], v1 = [16..31], v2 = [32..47].
    // Safe: caller guarantees usable_len >= 992 and at least 64 bytes remaining at window_ptr.
    let v0 = vld1q_u8(window_ptr);
    let v1 = vld1q_u8(window_ptr.add(16));
    let v2 = vld1q_u8(window_ptr.add(32));

    // Mask out upper 8 bytes of the second 128-bit lane so strides 2, 3, 4, 8 evaluate
    // the exact same 24-byte window [0..23] as AVX2 (`bitmask & 0x00FFFFFF`).
    const MASK_24B_HI: [u8; 16] =[
        0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    ];
    let mask_hi = vld1q_u8(MASK_24B_HI.as_ptr());

    macro_rules! count_matches_24b {
        ($shift:expr) => {{
            let s_lo = vextq_u8::<$shift>(v0, v1);
            let s_hi = vextq_u8::<$shift>(v1, v2);
            let eq_lo = vshrq_n_u8::<7>(vceqq_u8(v0, s_lo));
            let eq_hi = vandq_u8(vshrq_n_u8::<7>(vceqq_u8(v1, s_hi)), mask_hi);
            (vaddvq_u8(eq_lo) + vaddvq_u8(eq_hi)) as u32
        }};
    }

    // Stride circuits 2, 3, 4, and 8 bytes: exact >= 19/24 parity with AVX2
    let m2 = count_matches_24b!(2);
    let m3 = count_matches_24b!(3);
    let m4 = count_matches_24b!(4);
    let m8 = count_matches_24b!(8);

    // 16-byte stride circuit: full 32-byte comparison (v0 == v1 and v1 == v2), exact >= 25/32 parity
    let eq_16_lo = vshrq_n_u8::<7>(vceqq_u8(v0, v1));
    let eq_16_hi = vshrq_n_u8::<7>(vceqq_u8(v1, v2));
    let m16 = (vaddvq_u8(eq_16_lo) + vaddvq_u8(eq_16_hi)) as u32;

    if m2 >= 19 || m3 >= 19 || m4 >= 19 || m8 >= 19 || m16 >= 25 {
        1
    } else {
        0
    }
}

/// Three-point macro sampling guard avoiding technical message headers (ARM64 NEON).
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn chromatin_check_message_periodicity_three_point(
    data_ptr: *const u8,
    data_len: usize,
) -> u32 {
    if data_ptr.is_null() || data_len < 1024 {
        return 0;
    }

    let payload_ptr = data_ptr.add(32);
    let usable_len = data_len - 32;

    let ptr_start = payload_ptr;
    let ptr_middle = payload_ptr.add(usable_len / 2);
    let ptr_end = payload_ptr.add(usable_len - 64); // Hardened end boundary guard

    let res_1 = evaluate_stride_periodicity_neon(ptr_start);
    if res_1 == 0 {
        return 0;
    }

    let res_2 = evaluate_stride_periodicity_neon(ptr_middle);
    let res_3 = evaluate_stride_periodicity_neon(ptr_end);

    if res_2 == 1 && res_3 == 1 {
        3
    } else if res_2 == 1 && res_3 == 0 {
        2
    } else {
        0
    }
}

#[cfg(not(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
)))]
#[inline(always)]
fn chromatin_check_message_periodicity_three_point(_data_ptr: *const u8, _data_len: usize) -> u32 {
    0
}

#[no_mangle]
pub unsafe extern "C" fn chromatin_demux_process_batch(
    config_ptr: *const ChromatinDemuxConfig,
    messages_ptr: *const ChromatinKafkaMessage,
    messages_count: usize,
    out_results_ptr: *mut ChromatinDemuxResult,
    out_results_capacity: usize,
    out_results_count: *mut usize,
) -> ChromatinDemuxStatus {
    // --- PHYSICAL GATEKEEPING CRITICAL GUARD ---
    if out_results_count.is_null() || !out_results_count.is_aligned() {
        return ChromatinDemuxStatus::InvalidParameters;
    }
    *out_results_count = 0;

    if config_ptr.is_null() || !config_ptr.is_aligned() {
        return ChromatinDemuxStatus::InvalidParameters;
    }
    let config = &*config_ptr;

    if messages_ptr.is_null()
        || messages_count == 0
        || messages_count > isize::MAX as usize / core::mem::size_of::<ChromatinKafkaMessage>()
        || out_results_ptr.is_null()
        || out_results_capacity == 0
        || out_results_capacity > isize::MAX as usize / core::mem::size_of::<ChromatinDemuxResult>()
        || !config.lhc_bypass_threshold.is_finite()
        || config.lhc_bypass_threshold <= 0.0
        || (config.max_batch_messages > 0 && messages_count > config.max_batch_messages)
    {
        return ChromatinDemuxStatus::InvalidParameters;
    }

    if !messages_ptr.is_aligned() || !out_results_ptr.is_aligned() {
        return ChromatinDemuxStatus::InvalidParameters;
    }

    if messages_count > out_results_capacity {
        return ChromatinDemuxStatus::BufferOverflow;
    }

    #[cfg(target_arch = "x86_64")]
    let has_avx2 = std::arch::is_x86_feature_detected!("avx2");

    let result = catch_unwind(AssertUnwindSafe(move || {
        let input_batch = unsafe { core::slice::from_raw_parts(messages_ptr, messages_count) };
        let mut processed_idx = 0;
        
        while processed_idx < messages_count {
            let msg = &input_batch[processed_idx];
            if msg.data_ptr.is_null() || msg.data_len == 0 || msg.data_len > isize::MAX as usize {
                unsafe { *out_results_count = processed_idx; }
                return ChromatinDemuxStatus::InvalidParameters;
            }
            
            let lhc_val: f32;
            let is_bypass: u8;
            
            // AUTOMATIC MICRO-PACKET BYPASS (len < 1024): skips payload scanning
            if msg.data_len < 1024 {
                lhc_val = 0.0;
                is_bypass = 0; 
            } else {
                #[cfg(target_arch = "x86_64")]
                let periodicity_type = if has_avx2 {
                    unsafe {
                        chromatin_check_message_periodicity_three_point(msg.data_ptr, msg.data_len)
                    }
                } else {
                    0
                };

                #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
                let periodicity_type = unsafe {
                    chromatin_check_message_periodicity_three_point(msg.data_ptr, msg.data_len)
                };

                #[cfg(not(any(
                    target_arch = "x86_64",
                    all(target_arch = "aarch64", target_feature = "neon")
                )))]
                let periodicity_type = 0;
                
                if periodicity_type == 3 {
                    lhc_val = 255.0;
                    is_bypass = 1; // Direct DMA RawPass bypass triggered
                } else if periodicity_type == 2 {
                    lhc_val = 40.0;
                    is_bypass = 0; // Target Zstd Fast dictionary mode transition
                } else {
                    let msg_slice = unsafe { core::slice::from_raw_parts(msg.data_ptr, msg.data_len) };
                    let (_, calculated_lhc, _) = chromatin_lhc::calculate_lhc_raw(msg_slice);
                    lhc_val = calculated_lhc;
                    
                    if lhc_val >= config.lhc_bypass_threshold { is_bypass = 1; } 
                    else { is_bypass = 0; }
                }
            }
            
            unsafe {
                let target_ptr = out_results_ptr.add(processed_idx);
                core::ptr::write(target_ptr, ChromatinDemuxResult {
                    msg_id: msg.msg_id,
                    lhc_value: lhc_val,
                    is_binary_bypass: is_bypass,
                });
            }
            processed_idx += 1;
        }

        unsafe { *out_results_count = processed_idx; }
        ChromatinDemuxStatus::Success
    }));
    
    match result {
        Ok(status) => status,
        Err(_) => ChromatinDemuxStatus::ExecutionPanic,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_demux_periodicity_micropackets_and_overflow() {
        let micro = vec![0xAAu8; 512];
        let pretty_json = b"{\n                                \"field\": \"value\"\n}\n".repeat(30);
        let mut hdr_plus_mirror = b"KAFKA_HDR_V2_TOPIC_PARTITION_001".to_vec();
        hdr_plus_mirror.extend_from_slice(&b"\xCA\xFE\xBA\xBE\xBE\xBA\xFE\xCA".repeat(256));
        let stride16 = b"0123456789ABCDEF".repeat(128);

        let msgs = [
            ChromatinKafkaMessage { msg_id: 1, data_ptr: micro.as_ptr(), data_len: micro.len() },
            ChromatinKafkaMessage { msg_id: 2, data_ptr: pretty_json.as_ptr(), data_len: pretty_json.len() },
            ChromatinKafkaMessage { msg_id: 3, data_ptr: hdr_plus_mirror.as_ptr(), data_len: hdr_plus_mirror.len() },
            ChromatinKafkaMessage { msg_id: 4, data_ptr: stride16.as_ptr(), data_len: stride16.len() },
        ];
        let mut results = [ChromatinDemuxResult { msg_id: 0, lhc_value: 0.0, is_binary_bypass: 0 }; 4];
        let mut out_count = 0usize;
        let cfg = ChromatinDemuxConfig { lhc_bypass_threshold: 80.0, max_batch_messages: 32 };

        // 1. Checking BufferOverflow when capacity = 2 < 4
        let st_ovf = unsafe {
            chromatin_demux_process_batch(&cfg, msgs.as_ptr(), msgs.len(), results.as_mut_ptr(), 2, &mut out_count)
        };
        assert!(matches!(st_ovf, ChromatinDemuxStatus::BufferOverflow));

        // 2. Standard run of the entire batch
        let status = unsafe {
            chromatin_demux_process_batch(&cfg, msgs.as_ptr(), msgs.len(), results.as_mut_ptr(), 4, &mut out_count)
        };
        assert!(matches!(status, ChromatinDemuxStatus::Success));
        assert_eq!(out_count, 4);

        let mut it = results.iter();
        let r0 = it.next().unwrap();
        let r1 = it.next().unwrap();
        let r2 = it.next().unwrap();
        let r3 = it.next().unwrap();

        assert_eq!(r0.is_binary_bypass, 0);
        assert_eq!(r0.lhc_value, 0.0);
        assert_eq!(r1.is_binary_bypass, 0);

        // Under Miri, `is_x86_feature_detected!("avx2")` returns false and the
        // 3-point SIMD periodicity pre-filter falls back to scalar LHC evaluation.
        #[cfg(not(miri))]
        {
            assert_eq!(r2.is_binary_bypass, 1);
            assert_eq!(r2.lhc_value, 255.0);
            assert_eq!(r3.is_binary_bypass, 1);
            assert_eq!(r3.lhc_value, 255.0);
        }
        #[cfg(miri)]
        {
            assert_eq!(r2.is_binary_bypass, 0);
            assert!(r2.lhc_value.is_finite() && r2.lhc_value > 0.0);
            assert_eq!(r3.is_binary_bypass, 0);
            assert!(r3.lhc_value.is_finite() && r3.lhc_value > 0.0);
        }
    }
}

