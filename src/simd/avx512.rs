//! AVX-512 kernels for quantized codes (x86_64).
//!
//! # 4-bit codes ([`dot_q4`], VNNI)
//!
//! One 128-dimension block is one 64-byte line: a single `zmm` load. The low
//! nibbles cover the block's first 64 dimensions and the high nibbles its last
//! 64, so each half multiplies against one contiguous 64-byte run of the query
//! — and `vpdpbusd` (unsigned × signed bytes, four products summed straight
//! into each `i32` lane, no saturation) does the multiply and the accumulate
//! in one instruction.
//!
//! # 1-bit codes ([`sign_sums`], BW)
//!
//! One line of a block is one `zmm`, a byte per row, and `vpshufb` looks up 64
//! nibbles at once. Four lookups fit in a byte before widening.

use core::arch::x86_64::*;

use super::scalar::{BoundQuery, BoundRows, SIGN_ROWS};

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

/// Whether this host can run [`sign_sums`], [`bound_rows`] and [`mat_vec`].
pub fn sign_supported() -> bool {
    is_x86_feature_detected!("avx512f") && is_x86_feature_detected!("avx512bw")
}

/// AVX-512 [`super::scalar::sign_sums`]: same layout, same result.
///
/// # Safety
///
/// The caller must guarantee that the CPU supports `avx512f` and `avx512bw`
/// ([`sign_supported`]).
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn sign_sums<const M: usize>(
    codes: &[u8],
    tables: [&[u8]; M],
    out: &mut [[u16; SIGN_ROWS]; M],
) {
    super::scalar::check_sign_shape(codes, &tables);
    let steps = codes.len() / 128;

    // SAFETY: the features are enabled for this function and the caller
    // confirmed the CPU has them. Every access is unaligned and in bounds:
    // step `s` reads codes `[128s, 128s + 128)` and, from each table,
    // `[64s, 64s + 64)`; the shape check pins `codes.len() == 128 * steps` and
    // each table to half of that. The two stores cover one `[u16; 64]`.
    unsafe {
        let low = _mm512_set1_epi8(0x0F);
        // Per query: 16-bit sums of (even row + 256 * odd row), which wrap,
        // and of the odd rows alone, which do not.
        let mut both = [_mm512_setzero_si512(); M];
        let mut odd = [_mm512_setzero_si512(); M];
        for s in 0..steps {
            let c0 = _mm512_loadu_si512(codes.as_ptr().add(128 * s) as *const __m512i);
            let c1 = _mm512_loadu_si512(codes.as_ptr().add(128 * s + 64) as *const __m512i);
            let nibbles = [
                _mm512_and_si512(c0, low),
                _mm512_and_si512(_mm512_srli_epi16(c0, 4), low),
                _mm512_and_si512(c1, low),
                _mm512_and_si512(_mm512_srli_epi16(c1, 4), low),
            ];
            for m in 0..M {
                let t = tables[m].as_ptr().add(64 * s);
                let look = |i: usize| {
                    let entries = _mm_loadu_si128(t.add(16 * i) as *const __m128i);
                    _mm512_shuffle_epi8(_mm512_broadcast_i32x4(entries), nibbles[i])
                };
                let x = _mm512_add_epi8(
                    _mm512_add_epi8(look(0), look(1)),
                    _mm512_add_epi8(look(2), look(3)),
                );
                both[m] = _mm512_add_epi16(both[m], x);
                odd[m] = _mm512_add_epi16(odd[m], _mm512_srli_epi16(x, 8));
            }
        }
        // Back to row order: interleave even and odd rows within each 128-bit
        // lane, then put the lanes in order.
        let first = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
        let last = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
        for m in 0..M {
            let even = _mm512_sub_epi16(both[m], _mm512_slli_epi16(odd[m], 8));
            let lo = _mm512_unpacklo_epi16(even, odd[m]);
            let hi = _mm512_unpackhi_epi16(even, odd[m]);
            let to = out[m].as_mut_ptr();
            _mm512_storeu_si512(
                to as *mut __m512i,
                _mm512_permutex2var_epi64(lo, first, hi),
            );
            _mm512_storeu_si512(
                to.add(32) as *mut __m512i,
                _mm512_permutex2var_epi64(lo, last, hi),
            );
        }
    }
}

/// [`super::scalar::bound_rows`], compiled for AVX-512.
///
/// # Safety
///
/// As [`sign_sums`].
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn bound_rows(
    sums: &[u16; SIGN_ROWS],
    rows: &BoundRows,
    q: &BoundQuery,
    floor: f32,
    estimate: &mut [f32; SIGN_ROWS],
    upper: &mut [f32; SIGN_ROWS],
) -> u64 {
    super::scalar::bound_rows(sums, rows, q, floor, estimate, upper)
}

/// [`super::scalar::mat_vec`], compiled for AVX-512.
///
/// # Safety
///
/// As [`sign_sums`].
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn mat_vec(matrix: &[f32], v: &[f32], out: &mut [f32]) {
    super::scalar::mat_vec(matrix, v, out);
}

/// [`super::scalar::sub_rows`], compiled for AVX-512.
///
/// # Safety
///
/// As [`sign_sums`].
#[target_feature(enable = "avx512f,avx512bw")]
pub unsafe fn sub_rows(matrix: &[f32], weights: &[f32], v: &mut [f32]) {
    super::scalar::sub_rows(matrix, weights, v);
}
