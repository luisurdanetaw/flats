//! AVX2 + FMA dot product (x86_64).
//!
//! Eight `f32` lanes per `__m256`. We use one accumulator register so the
//! per-iteration arithmetic chain is a single `vfmadd231ps`. Unaligned
//! loads (`_mm256_loadu_ps`) per CLAUDE.md §8.4 — mmap'd vectors are only
//! guaranteed 4-byte aligned.

use core::arch::x86_64::*;

use super::scalar::{BoundQuery, BoundRows, SIGN_ROWS};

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

/// AVX2 [`super::scalar::sign_sums`]: same layout, same result. Each half of a
/// line (32 rows) is one `ymm`; `vpshufb` looks up 32 nibbles at once, and
/// four lookups fit in a byte before widening. One query at a time, because
/// more would not fit in sixteen registers.
///
/// # Safety
///
/// The caller must guarantee that the CPU supports `avx2`.
#[target_feature(enable = "avx2")]
pub unsafe fn sign_sums<const M: usize>(
    codes: &[u8],
    tables: [&[u8]; M],
    out: &mut [[u16; SIGN_ROWS]; M],
) {
    super::scalar::check_sign_shape(codes, &tables);
    let steps = codes.len() / 128;

    // SAFETY: `avx2` is enabled for this function and the caller confirmed the
    // CPU has it. Every access is unaligned and in bounds: step `s` reads
    // codes `[128s, 128s + 128)` and, from each table, `[64s, 64s + 64)`; the
    // shape check pins `codes.len() == 128 * steps` and each table to half of
    // that. Each half stores 32 of the 64 `u16`s of one output.
    unsafe {
        let low = _mm256_set1_epi8(0x0F);
        for m in 0..M {
            let mut both = [_mm256_setzero_si256(); 2];
            let mut odd = [_mm256_setzero_si256(); 2];
            for s in 0..steps {
                let t = tables[m].as_ptr().add(64 * s);
                let table = |i: usize| {
                    _mm256_broadcastsi128_si256(_mm_loadu_si128(t.add(16 * i) as *const __m128i))
                };
                let t = [table(0), table(1), table(2), table(3)];
                for half in 0..2 {
                    let at = codes.as_ptr().add(128 * s + 32 * half);
                    let c0 = _mm256_loadu_si256(at as *const __m256i);
                    let c1 = _mm256_loadu_si256(at.add(64) as *const __m256i);
                    let high = |c| _mm256_and_si256(_mm256_srli_epi16(c, 4), low);
                    let x = _mm256_add_epi8(
                        _mm256_add_epi8(
                            _mm256_shuffle_epi8(t[0], _mm256_and_si256(c0, low)),
                            _mm256_shuffle_epi8(t[1], high(c0)),
                        ),
                        _mm256_add_epi8(
                            _mm256_shuffle_epi8(t[2], _mm256_and_si256(c1, low)),
                            _mm256_shuffle_epi8(t[3], high(c1)),
                        ),
                    );
                    // Sums of (even row + 256 * odd row) wrap; the odd rows
                    // alone do not.
                    both[half] = _mm256_add_epi16(both[half], x);
                    odd[half] = _mm256_add_epi16(odd[half], _mm256_srli_epi16(x, 8));
                }
            }
            for half in 0..2 {
                let even = _mm256_sub_epi16(both[half], _mm256_slli_epi16(odd[half], 8));
                let lo = _mm256_unpacklo_epi16(even, odd[half]);
                let hi = _mm256_unpackhi_epi16(even, odd[half]);
                let to = out[m].as_mut_ptr().add(32 * half);
                _mm256_storeu_si256(to as *mut __m256i, _mm256_permute2x128_si256(lo, hi, 0x20));
                _mm256_storeu_si256(
                    to.add(16) as *mut __m256i,
                    _mm256_permute2x128_si256(lo, hi, 0x31),
                );
            }
        }
    }
}

/// [`super::scalar::bound_rows`], compiled for AVX2.
///
/// # Safety
///
/// As [`sign_sums`].
#[target_feature(enable = "avx2")]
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

/// AVX2 [`super::scalar::mat_vec`]: the same operations in the same order, so
/// the same bits. Written out because compilers make a poor job of the sum.
///
/// # Safety
///
/// As [`sign_sums`].
#[target_feature(enable = "avx2")]
pub unsafe fn mat_vec(matrix: &[f32], v: &[f32], out: &mut [f32]) {
    assert_eq!(matrix.len(), v.len() * out.len(), "mat_vec: shape mismatch");
    let dim = v.len();
    let whole = dim / 64 * 64;
    // The last, partial step, padded with zeros. Its products with the padding
    // add a zero to lanes the scalar kernel leaves alone: the same value.
    let mut v_tail = [0f32; 64];
    v_tail[..dim - whole].copy_from_slice(&v[whole..]);
    for (r, out) in out.iter_mut().enumerate() {
        let row = &matrix[r * dim..(r + 1) * dim];
        let mut r_tail = [0f32; 64];
        r_tail[..dim - whole].copy_from_slice(&row[whole..]);
        // SAFETY: the features are enabled for this function and the caller
        // confirmed the CPU has them. Loads are unaligned and read 64 floats
        // from `at < whole <= dim` of `row` and `v`, both `dim` long, or from
        // the 64-float tails.
        unsafe {
            let mut sum = [_mm256_setzero_ps(); 8];
            let mut step = |r: *const f32, v: *const f32| {
                for (i, sum) in sum.iter_mut().enumerate() {
                    let (r, v) = (_mm256_loadu_ps(r.add(8 * i)), _mm256_loadu_ps(v.add(8 * i)));
                    *sum = _mm256_add_ps(*sum, _mm256_mul_ps(r, v));
                }
            };
            let mut at = 0;
            while at < whole {
                step(row.as_ptr().add(at), v.as_ptr().add(at));
                at += 64;
            }
            if whole < dim {
                step(r_tail.as_ptr(), v_tail.as_ptr());
            }
            // Halve the lanes until one is left, as the scalar kernel does.
            let half = |a: &[__m256], i: usize, n: usize| _mm256_add_ps(a[i], a[i + n]);
            let four = [half(&sum, 0, 4), half(&sum, 1, 4), half(&sum, 2, 4), half(&sum, 3, 4)];
            let two = [half(&four, 0, 2), half(&four, 1, 2)];
            let c = half(&two, 0, 1);
            let c = _mm_add_ps(_mm256_castps256_ps128(c), _mm256_extractf128_ps(c, 1));
            let c = _mm_add_ps(c, _mm_movehl_ps(c, c));
            *out = _mm_cvtss_f32(_mm_add_ss(c, _mm_shuffle_ps(c, c, 1)));
        }
    }
}

/// [`super::scalar::sub_rows`], compiled for AVX2.
///
/// # Safety
///
/// As [`sign_sums`].
#[target_feature(enable = "avx2")]
pub unsafe fn sub_rows(matrix: &[f32], weights: &[f32], v: &mut [f32]) {
    super::scalar::sub_rows(matrix, weights, v);
}
