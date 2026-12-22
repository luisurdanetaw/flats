//! AVX-512 VNNI kernel for 4-bit codes (x86_64).
//!
//! One 128-dimension block is one 64-byte line: a single `zmm` load. The low
//! nibbles cover the block's first 64 dimensions and the high nibbles its last
//! 64, so each half multiplies against one contiguous 64-byte run of the query
//! — and `vpdpbusd` (unsigned × signed bytes, four products summed straight
//! into each `i32` lane, no saturation) does the multiply and the accumulate
//! in one instruction.

use core::arch::x86_64::*;

/// Whether this host can run [`dot_q4`].
pub fn q4_supported() -> bool {
    is_x86_feature_detected!("avx512f")
        && is_x86_feature_detected!("avx512bw")
        && is_x86_feature_detected!("avx512vnni")
}

/// AVX-512 VNNI dot product of packed 4-bit codes with an `i8` query; see
/// [`super::scalar::dot_q4`] for the layout and the exactness contract.
///
/// # Safety
///
/// The caller must guarantee that the CPU supports `avx512f`, `avx512bw` and
/// `avx512vnni` ([`q4_supported`]).
#[target_feature(enable = "avx512f,avx512bw,avx512vnni")]
pub unsafe fn dot_q4(codes: &[u8], query: &[i8]) -> i32 {
    super::scalar::check_q4_shape(codes, query);
    let blocks = codes.len() / super::scalar::Q4_BLOCK_BYTES;

    // SAFETY: the features are enabled for this function and the caller
    // confirmed the CPU has them. Every load is unaligned (`loadu`) and in
    // bounds: block `b` reads codes `[64b, 64b + 64)` and query
    // `[128b, 128b + 128)`, and the shape check pins `codes.len() == 64 *
    // blocks` and `query.len() == 128 * blocks`.
    unsafe {
        let mask = _mm512_set1_epi8(0x0F);
        // Two accumulators so consecutive `vpdpbusd`s do not wait on each other.
        let mut acc_lo = _mm512_setzero_si512();
        let mut acc_hi = _mm512_setzero_si512();
        let c = codes.as_ptr();
        let q = query.as_ptr();
        for b in 0..blocks {
            let x = _mm512_loadu_si512(c.add(64 * b) as *const __m512i);
            let lo = _mm512_and_si512(x, mask);
            let hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), mask);
            let q_lo = _mm512_loadu_si512(q.add(128 * b) as *const __m512i);
            let q_hi = _mm512_loadu_si512(q.add(128 * b + 64) as *const __m512i);
            acc_lo = _mm512_dpbusd_epi32(acc_lo, lo, q_lo);
            acc_hi = _mm512_dpbusd_epi32(acc_hi, hi, q_hi);
        }
        _mm512_reduce_add_epi32(_mm512_add_epi32(acc_lo, acc_hi))
    }
}
