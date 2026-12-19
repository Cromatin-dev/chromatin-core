#![cfg_attr(not(feature = "std"), no_std)]

// ARCHITECTURAL INVARIANT (Hub & Spoke Topology):
// The core math library is always compiled strictly for a single target spoke
// ("rag" OR "kafka"). Simultaneous activation is forbidden by design.
#[cfg(all(feature = "rag", feature = "kafka"))]
compile_error!("Features `rag` and `kafka` are mutually exclusive. Enable strictly one target spoke profile.");

// BRANCH PREDICTION & PRODUCTION TUNING POLICY:
// Explicit branch hints (`cold_path`/`likely`/`unlikely`) are intentionally omitted
// to guarantee 100% compatibility across all Rust toolchains (including legacy LTS
// and `#![no_std]` targets). For optimal branch layout and instruction cache alignment
// in production, compile with Profile-Guided Optimization (`-C profile-use`).

// CROSS-ISA HEURISTIC INVARIANT (x86_64 AVX2 vs. ARM64 NEON vs. Future AVX-512):
// LHC is a fast heuristic structural-roughness metric, not a cryptographic digest.
// To execute 100% branchless SIMD on vector-aligned lengths (`len % W == 0`), the
// overlapping tail vector duplicates 1 boundary pair at `len - (W + 1)` (offset 33
// for AVX2, 17 for NEON, 65 for future AVX-512). This bounded <= 255/N single-pair
// variance is intentional: it guarantees bit-exact scalar parity per ISA while
// keeping structural chunk segmentation invariant across heterogeneous CPU architectures.


#[cfg(not(any(feature = "rag", feature = "kafka")))]
compile_error!("Target spoke profile missing: either `rag` or `kafka` feature must be enabled.");


// Module is compiled strictly under RAG feature to enforce Kafka branchless isolation
#[cfg(feature = "rag")]
pub mod lut;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LhcEnginePath {
    Avx2VectorLoad,
    NeonVectorLoad,
    ScalarFallback,
}

/// Computes heterogeneity metric and returns raw SAD weight, normalized value, and path.
/// True zero heap allocations, zero runtime division operations inside hot paths.
#[inline(always)]
pub fn calculate_lhc_raw(data: &[u8]) -> (u64, f32, LhcEnginePath) {
    let len = data.len();
    // ZERO-LENGTH GUARD: Defends against divide-by-zero and NaN injections
    if len < 2 { return (0, 0.0, LhcEnginePath::ScalarFallback); }

    let mut total_sad: u64 = 0;
    #[allow(unused_mut)]
    let mut engine_path = LhcEnginePath::ScalarFallback;

    #[cfg(target_arch = "x86_64")]
    {
        // Requires 32 bytes block + 1 byte lookahead for vector processing
        if len >= 33 {
            #[cfg(target_feature = "avx2")]
            {
                total_sad = unsafe { calculate_lhc_avx2(data) };
                engine_path = LhcEnginePath::Avx2VectorLoad;
            }
            #[cfg(all(not(target_feature = "avx2"), feature = "std"))]
            {
                if std::arch::is_x86_feature_detected!("avx2") {
                    total_sad = unsafe { calculate_lhc_avx2(data) };
                    engine_path = LhcEnginePath::Avx2VectorLoad;
                }
            }
        }
    }

    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    {
        // Requires 16 bytes block + 1 byte lookahead for vector processing
        if engine_path == LhcEnginePath::ScalarFallback && len >= 17 {
            total_sad = unsafe { calculate_lhc_neon(data) };
            engine_path = LhcEnginePath::NeonVectorLoad;
        }
    }

    // SCALAR FALLBACK: Used for short blocks (< 33B on x86_64, < 17B on aarch64)
    // or hardware without AVX2/NEON. Bit-exact with Overlapping Tail Vector SIMD math.
    if engine_path == LhcEnginePath::ScalarFallback {
        total_sad = calculate_lhc_scalar(data);
    }

    // Unified normalization circuit with target directives for LLVM:
    
    // RAG CONFIGURATION: Activated for structural pre-chunker. Includes L1-LUT addressing
    #[cfg(feature = "rag")]
    let lhc_value = if len <= 1024 {
        let lut = lut::get_chromatin_lut();
        (total_sad as f32) * lut[len]
    } else {
        (total_sad as f32) / (len as f32)
    };

    // KAFKA CONFIGURATION: Completely strips LUT arrays and atomics,
    // producing flat branchless code with single hardware division instruction at execution tail
    #[cfg(feature = "kafka")]
    let lhc_value = (total_sad as f32) / (len as f32);

    (total_sad, lhc_value, engine_path)
}

#[cfg(all(target_arch = "x86_64", any(target_feature = "avx2", feature = "std")))]
#[target_feature(enable = "avx2")]
unsafe fn calculate_lhc_avx2(data: &[u8]) -> u64 {
    use core::arch::x86_64::*;

    let len = data.len();
    let chunks_count = (len - 1) / 32;
    let mut accum_sad = _mm256_setzero_si256();

    for i in 0..chunks_count {
        let offset = i * 32;
        let curr_ptr = data.as_ptr().add(offset);
        let next_ptr = curr_ptr.add(1);

        let v_curr = _mm256_loadu_si256(curr_ptr as *const __m256i);
        let v_next = _mm256_loadu_si256(next_ptr as *const __m256i);

        accum_sad = _mm256_add_epi64(accum_sad, _mm256_sad_epu8(v_curr, v_next));
    }

    // FAST PATH (Vector-aligned lengths: 64B, 96B, ..., 1024B):
    // Overlapping tail vector yields exact `len` pairs with 100% SIMD execution.
    if len % 32 == 0 {
        let tail_offset = len - 33;
        let curr_ptr = data.as_ptr().add(tail_offset);
        let next_ptr = curr_ptr.add(1);

        let v_curr = _mm256_loadu_si256(curr_ptr as *const __m256i);
        let v_next = _mm256_loadu_si256(next_ptr as *const __m256i);

        accum_sad = _mm256_add_epi64(accum_sad, _mm256_sad_epu8(v_curr, v_next));

        let mut arr: [u64; 4] = [0; 4];
        _mm256_storeu_si256(arr.as_mut_ptr() as *mut __m256i, accum_sad);
        return arr[0] + arr[1] + arr[2] + arr[3];
    } else {

        // UNALIGNED LENGTH PATH: L1 tail reconciliation + 1 midpoint pair = exact `len` pairs
        let mut arr: [u64; 4] = [0; 4];
        _mm256_storeu_si256(arr.as_mut_ptr() as *mut __m256i, accum_sad);
        let mut total_sad = arr[0] + arr[1] + arr[2] + arr[3];

        let processed = chunks_count * 32;
        for win in data[processed..].windows(2) {
            total_sad += (win[0] as i32 - win[1] as i32).abs() as u64;
        }

        let mid = len / 2;
        total_sad += (data[mid - 1] as i32 - data[mid] as i32).abs() as u64;

        total_sad
    }
}


#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
unsafe fn calculate_lhc_neon(data: &[u8]) -> u64 {
    use core::arch::aarch64::*;

    let len = data.len();
    let chunks_count = (len - 1) / 16;
    let mut total_sad: u64 = 0;

    for i in 0..chunks_count {
        let offset = i * 16;
        let v_data = vld1q_u8(data.as_ptr().add(offset));
        let v_next = vld1q_u8(data.as_ptr().add(offset + 1));

        let v_abs_diff = vabdq_u8(v_data, v_next);
        total_sad += vaddlvq_u8(v_abs_diff) as u64;
    } 

    // FAST PATH (Vector-aligned lengths: 32B, 48B, 64B, ..., 1024B):
    // Overlapping tail vector yields exact `len` pairs with 100% SIMD execution.
    if len % 16 == 0 {
        let tail_offset = len - 17;
        let v_data = vld1q_u8(data.as_ptr().add(tail_offset));
        let v_next = vld1q_u8(data.as_ptr().add(tail_offset + 1));

        let v_abs_diff = vabdq_u8(v_data, v_next);
        total_sad += vaddlvq_u8(v_abs_diff) as u64;
        return total_sad;
    } else {

        // UNALIGNED LENGTH PATH: L1 tail reconciliation + 1 midpoint pair = exact `len` pairs
        let processed = chunks_count * 16;
        for win in data[processed..].windows(2) {
            total_sad += (win[0] as i32 - win[1] as i32).abs() as u64;
        }

        let mid = len / 2;
        total_sad += (data[mid - 1] as i32 - data[mid] as i32).abs() as u64;

        total_sad
    }
}


#[inline]
fn calculate_lhc_scalar(data: &[u8]) -> u64 {
    let len = data.len();
    if len < 2 {
        return 0;
    }

    let mut total_sad: u64 = 0;
    for win in data.windows(2) {
        total_sad += (win[0] as i32 - win[1] as i32).abs() as u64;
    }

    #[cfg(target_arch = "aarch64")]
    const SIMD_WIDTH: usize = 16;
    #[cfg(not(target_arch = "aarch64"))]
    const SIMD_WIDTH: usize = 32;

    // Parity with SIMD path: always accumulate exact `len` pairs
    // Parity with active ISA SIMD path (see Cross-ISA Heuristic Invariant at top of file)

    if len >= SIMD_WIDTH + 1 && len % SIMD_WIDTH == 0 {
        let idx = len - (SIMD_WIDTH + 1);
        total_sad += (data[idx] as i32 - data[idx + 1] as i32).abs() as u64;
    } else {
        let mid = len / 2;
        total_sad += (data[mid - 1] as i32 - data[mid] as i32).abs() as u64;
    }

    total_sad
}


#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_scalar_bit_exact_parity_all_lengths() {
        // Miri interprets every byte, so the full 0..=4096 sweep costs ~25 min in CI.
        // Under Miri keep a branch-covering subset only: all lengths 0..=130 (len < 2
        // guard, NEON 17B / AVX2 33B thresholds, vector-aligned multiples of
        // 32/64/96/128) plus the reciprocal-LUT boundary crossing at 1023..=1025
        // (`len <= 1024` fast path vs fallback). Native builds keep the full sweep.
        #[cfg(miri)]
        const BUF_LEN: usize = 1025;
        #[cfg(not(miri))]
        const BUF_LEN: usize = 4096;

        let mut buf = [0u8; BUF_LEN];
        let mut seed: u32 = 0x1234_5678;
        for b in buf.iter_mut() {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *b = (seed >> 24) as u8;
        }

        #[cfg(miri)]
        let lengths = (0..=130).chain(1023..=1025);
        #[cfg(not(miri))]
        let lengths = 0..=BUF_LEN;

        for len in lengths {
            let slice = &buf[..len];
            let (raw_sad, raw_val, _) = calculate_lhc_raw(slice);
            let expected_sad = calculate_lhc_scalar(slice);
            assert_eq!(
                raw_sad, expected_sad,
                "SAD mismatch between SIMD and scalar at len={}",
                len
            );
            if len < 2 {
                assert_eq!(raw_val, 0.0);
            } else {
                assert!(raw_val.is_finite() && raw_val >= 0.0);
            }
        }
    }

    #[cfg(feature = "rag")]
    #[test]
    fn test_reciprocal_lut_integrity() {
        let lut = lut::get_chromatin_lut();
        assert_eq!(lut.first().copied(), Some(1.0));
        assert_eq!(lut.get(1).copied(), Some(1.0));
        assert_eq!(lut.last().copied(), Some(1.0 / 1024.0));
        for &v in lut.iter() {
            assert!(v.is_finite() && v > 0.0);
        }
    }
}
