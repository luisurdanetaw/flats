//! AVX2 + FMA dot product (x86_64).
//!
//! Eight `f32` lanes per `__m256`. We use one accumulator register so the
//! per-iteration arithmetic chain is a single `vfmadd231ps`. Unaligned
//! loads (`_mm256_loadu_ps`) per CLAUDE.md §8.4 — mmap'd vectors are only
//! guaranteed 4-byte aligned.

use core::arch::x86_64::*;

const LANES: usize = 8;

/// AVX2 + FMA dot product.
///
/// # Safety
///
/// The caller must guarantee that the CPU supports both `avx2` and `fma`.
/// The crate dispatcher in [`super`] enforces this via
/// `is_x86_feature_detected!`. Calling this function on a CPU without those
/// features is undefined behavior.
#[target_feature(enable = "avx2,fma")]
pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "avx2::dot: length mismatch");
    let n = a.len();
    let main = n - n % LANES;

    // SAFETY: `#[target_feature(enable = "avx2,fma")]` plus the dispatcher's
    // runtime detection guarantee the required CPU features are present.
    // `_mm256_loadu_ps` / `_mm256_storeu_ps` accept any pointer with at least
    // 1-byte alignment; `&[f32]` always satisfies that. The pointer
    // arithmetic `a.as_ptr().add(i)` stays within bounds (`i + LANES <= main
    // <= n`) so it never escapes the underlying allocation.
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let mut i = 0;
        while i < main {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_fmadd_ps(av, bv, acc);
            i += LANES;
        }

        // Spill the 8 lanes to scratch and sequentially left-fold them,
        // matching scalar.rs and neon.rs reduction order bit-for-bit.
        let mut tmp = [0.0f32; LANES];
        _mm256_storeu_ps(tmp.as_mut_ptr(), acc);
        let mut sum = tmp[0];
        for &v in &tmp[1..] {
            sum += v;
        }

        // Scalar tail with single-rounding FMA.
        let mut j = i;
        while j < n {
            sum = a[j].mul_add(b[j], sum);
            j += 1;
        }
        sum
    }
}

/// AVX2 dot product of packed 4-bit codes with an `i8` query; see
/// [`super::scalar::dot_q4`] for the layout and the exactness contract.
///
/// Per 32-byte half-block: mask and shift split the nibbles, `vpmaddubsw`
/// multiplies them (unsigned) by the query (signed) and adds adjacent pairs
/// into `i16`, `vpmaddwd` widens to `i32`. `vpmaddubsw` saturates, but it
/// cannot here: a pair is at most `2 * 15 * 128 = 3840`, and the low and high
/// halves together at most 7680, both far inside `i16`.
///
/// # Safety
///
/// The caller must guarantee that the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
pub unsafe fn dot_q4(codes: &[u8], query: &[i8]) -> i32 {
    super::scalar::check_q4_shape(codes, query);
    let blocks = codes.len() / super::scalar::Q4_BLOCK_BYTES;

    // SAFETY: `avx2` is enabled for this function and the caller confirmed the
    // CPU has it. Every load is unaligned (`loadu`) and in bounds: block `b`
    // reads codes `[64b, 64b + 64)` and query `[128b, 128b + 128)`, and the
    // shape check above pins `codes.len() == 64 * blocks` and
    // `query.len() == 128 * blocks`.
    unsafe {
        let mask = _mm256_set1_epi8(0x0F);
        let ones = _mm256_set1_epi16(1);
        let mut acc = _mm256_setzero_si256();
        let c = codes.as_ptr();
        let q = query.as_ptr();
        for b in 0..blocks {
            for half in 0..2 {
                let x = _mm256_loadu_si256(c.add(64 * b + 32 * half) as *const __m256i);
                let lo = _mm256_and_si256(x, mask);
                let hi = _mm256_and_si256(_mm256_srli_epi16(x, 4), mask);
                let q_lo = _mm256_loadu_si256(q.add(128 * b + 32 * half) as *const __m256i);
                let q_hi = _mm256_loadu_si256(q.add(128 * b + 64 + 32 * half) as *const __m256i);
                let pairs = _mm256_add_epi16(
                    _mm256_maddubs_epi16(lo, q_lo),
                    _mm256_maddubs_epi16(hi, q_hi),
                );
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(pairs, ones));
            }
        }
        hsum_epi32(acc)
    }
}

/// Sum of the eight `i32` lanes.
///
/// # Safety
///
/// The caller must guarantee that the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
unsafe fn hsum_epi32(v: __m256i) -> i32 {
    let mut lanes = [0i32; 8];
    // SAFETY: `avx2` is enabled; the store targets an 8-lane local array.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr() as *mut __m256i, v) };
    lanes.iter().fold(0i32, |a, &b| a.wrapping_add(b))
}
