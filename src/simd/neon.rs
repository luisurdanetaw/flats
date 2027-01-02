//! NEON dot product (aarch64).
//!
//! NEON has 128-bit registers (4 `f32` lanes). We carry two accumulators so
//! every main-loop iteration absorbs 8 elements, matching the scalar
//! reference's 8-lane reduction shape. `vfmaq_f32` is a single-rounding FMA,
//! matching `f32::mul_add` and `_mm256_fmadd_ps` bit-for-bit.

use core::arch::aarch64::*;

use super::scalar::SIGN_ROWS;

const LANES: usize = 8;

/// NEON dot product.
///
/// # Safety
///
/// The caller must guarantee NEON is available. NEON is in the baseline
/// aarch64 ABI, but we still gate on the dispatcher's runtime detection
/// for symmetry with the x86_64 path.
#[target_feature(enable = "neon")]
pub unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "neon::dot: length mismatch");
    let n = a.len();
    let main = n - n % LANES;

    // SAFETY: `#[target_feature(enable = "neon")]` plus the dispatcher's
    // runtime detection (NEON is baseline on aarch64). `vld1q_f32` /
    // `vst1q_f32` accept any 4-byte-aligned pointer; `&[f32]` satisfies
    // that. Pointer arithmetic stays within bounds (`i + LANES <= main <= n`).
    unsafe {
        let mut acc0 = vdupq_n_f32(0.0); // lanes 0..4
        let mut acc1 = vdupq_n_f32(0.0); // lanes 4..8
        let mut i = 0;
        while i < main {
            let a0 = vld1q_f32(a.as_ptr().add(i));
            let b0 = vld1q_f32(b.as_ptr().add(i));
            let a1 = vld1q_f32(a.as_ptr().add(i + 4));
            let b1 = vld1q_f32(b.as_ptr().add(i + 4));
            acc0 = vfmaq_f32(acc0, a0, b0);
            acc1 = vfmaq_f32(acc1, a1, b1);
            i += LANES;
        }

        // Spill into a contiguous 8-element scratch so the left-fold order
        // matches the AVX2 and scalar reductions exactly.
        let mut tmp = [0.0f32; LANES];
        vst1q_f32(tmp.as_mut_ptr(), acc0);
        vst1q_f32(tmp.as_mut_ptr().add(4), acc1);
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

/// NEON dot product of packed 4-bit codes with an `i8` query; see
/// [`super::scalar::dot_q4`] for the layout and the exactness contract.
///
/// Nibbles are at most 15, so they multiply as signed bytes unchanged:
/// `vmull_s8` gives exact `i16` products (`|15 * -128| = 1920`) and
/// `vpadalq_s16` folds adjacent pairs into the `i32` accumulator.
///
/// # Safety
///
/// The caller must guarantee NEON is available.
#[target_feature(enable = "neon")]
pub unsafe fn dot_q4(codes: &[u8], query: &[i8]) -> i32 {
    super::scalar::check_q4_shape(codes, query);
    let blocks = codes.len() / super::scalar::Q4_BLOCK_BYTES;

    // SAFETY: NEON is enabled for this function and confirmed by the caller.
    // Every load is in bounds: block `b` reads codes `[64b, 64b + 64)` and
    // query `[128b, 128b + 128)`, and the shape check pins `codes.len() == 64
    // * blocks` and `query.len() == 128 * blocks`. `vld1q_*` need only byte
    // alignment.
    unsafe {
        let mask = vdupq_n_u8(0x0F);
        let mut acc = vdupq_n_s32(0);
        let c = codes.as_ptr();
        let q = query.as_ptr();
        for b in 0..blocks {
            for part in 0..4 {
                let x = vld1q_u8(c.add(64 * b + 16 * part));
                let lo = vreinterpretq_s8_u8(vandq_u8(x, mask));
                let hi = vreinterpretq_s8_u8(vshrq_n_u8(x, 4));
                let q_lo = vld1q_s8(q.add(128 * b + 16 * part));
                let q_hi = vld1q_s8(q.add(128 * b + 64 + 16 * part));
                acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(lo), vget_low_s8(q_lo)));
                acc = vpadalq_s16(acc, vmull_high_s8(lo, q_lo));
                acc = vpadalq_s16(acc, vmull_s8(vget_low_s8(hi), vget_low_s8(q_hi)));
                acc = vpadalq_s16(acc, vmull_high_s8(hi, q_hi));
            }
        }
        vaddvq_s32(acc)
    }
}

/// NEON [`super::scalar::sign_sums`]: same layout, same result. A quarter of a
/// line (16 rows) is one register, `tbl` looks up 16 nibbles at once, and four
/// lookups fit in a byte before widening.
///
/// # Safety
///
/// The caller must guarantee NEON is available.
#[target_feature(enable = "neon")]
pub unsafe fn sign_sums<const M: usize>(
    codes: &[u8],
    tables: [&[u8]; M],
    out: &mut [[u16; SIGN_ROWS]; M],
) {
    super::scalar::check_sign_shape(codes, &tables);
    let steps = codes.len() / 128;

    // SAFETY: NEON is enabled for this function and confirmed by the caller.
    // Every access is in bounds: step `s` reads codes `[128s, 128s + 128)`
    // and, from each table, `[64s, 64s + 64)`; the shape check pins
    // `codes.len() == 128 * steps` and each table to half of that. Each
    // quarter stores 16 of the 64 `u16`s of one output.
    unsafe {
        let low = vdupq_n_u8(0x0F);
        for m in 0..M {
            let mut lo = [vdupq_n_u16(0); 4];
            let mut hi = [vdupq_n_u16(0); 4];
            for s in 0..steps {
                let t = tables[m].as_ptr().add(64 * s);
                let t = [vld1q_u8(t), vld1q_u8(t.add(16)), vld1q_u8(t.add(32)), vld1q_u8(t.add(48))];
                for part in 0..4 {
                    let at = codes.as_ptr().add(128 * s + 16 * part);
                    let (c0, c1) = (vld1q_u8(at), vld1q_u8(at.add(64)));
                    let x = vaddq_u8(
                        vaddq_u8(
                            vqtbl1q_u8(t[0], vandq_u8(c0, low)),
                            vqtbl1q_u8(t[1], vshrq_n_u8(c0, 4)),
                        ),
                        vaddq_u8(
                            vqtbl1q_u8(t[2], vandq_u8(c1, low)),
                            vqtbl1q_u8(t[3], vshrq_n_u8(c1, 4)),
                        ),
                    );
                    lo[part] = vaddw_u8(lo[part], vget_low_u8(x));
                    hi[part] = vaddw_high_u8(hi[part], x);
                }
            }
            for part in 0..4 {
                let to = out[m].as_mut_ptr().add(16 * part);
                vst1q_u16(to, lo[part]);
                vst1q_u16(to.add(8), hi[part]);
            }
        }
    }
}
