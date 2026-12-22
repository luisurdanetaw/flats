//! Naive scalar dot product. Always compiled. Acts as the bit-exact
//! reference oracle for the parity tests (CLAUDE.md §8.3).
//!
//! The reduction is intentionally structured as 8 parallel lane
//! accumulators followed by a sequential left-fold. SIMD paths mirror this
//! shape after spilling their vector registers, which is what makes the
//! parity test pass without a tolerance.

/// Number of parallel lane accumulators in the reduction. Every SIMD kernel
/// in this crate must spill into 8 lanes before the final left-fold.
pub(crate) const LANES: usize = 8;

/// Naive `f32` dot product. Bit-exact reference.
///
/// Uses [`f32::mul_add`] so that hardware-FMA SIMD paths
/// (`_mm256_fmadd_ps`, `vfmaq_f32`) produce identical results — both
/// perform `a * b + c` with a single rounding step.
///
/// Panics on length mismatch.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "scalar::dot: length mismatch");
    let n = a.len();
    let main = n - n % LANES;

    let mut lanes = [0.0f32; LANES];
    let mut i = 0;
    while i < main {
        // Lane-grouped FMA. The compiler is free to auto-vectorize this — it
        // does not change the per-lane semantics, only the schedule.
        for k in 0..LANES {
            lanes[k] = a[i + k].mul_add(b[i + k], lanes[k]);
        }
        i += LANES;
    }

    // Sequential left-fold across lane accumulators. Mirrors what each SIMD
    // path does after spilling its register(s) to an 8-element scratch.
    let mut sum = lanes[0];
    for &v in &lanes[1..] {
        sum += v;
    }

    // Scalar tail, also single-rounding FMA so SIMD tails match.
    while i < n {
        sum = a[i].mul_add(b[i], sum);
        i += 1;
    }

    sum
}

/// Auto-vectorizable scalar dot product. Plain `*` and `+` instead of
/// `mul_add`, giving the compiler permission to use packed SIMD FMA
/// (`vfmadd231ps ymm`) and reorder for throughput.
///
/// NOT bit-exact with the SIMD kernels — the rounding chain differs
/// because hardware packed FMA may use a different reduction order than
/// the strict left-fold the parity tests pin. Use [`dot`] for the
/// bit-exact reference; use this for performance comparison against
/// hand-rolled SIMD.
///
/// Panics on length mismatch.
pub fn dot_relaxed(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "scalar::dot_relaxed: length mismatch");
    let n = a.len();
    let main = n - n % LANES;

    let mut lanes = [0.0f32; LANES];
    let mut i = 0;
    while i < main {
        // Plain `+=` with `*` instead of `mul_add`. The compiler is free to:
        //   - Use hardware FMA (one rounding) or split into mul+add (two
        //     roundings) — either is allowed.
        //   - Vectorize the 8 lanes into a single 256-bit SIMD register.
        for k in 0..LANES {
            lanes[k] += a[i + k] * b[i + k];
        }
        i += LANES;
    }

    // Same fold structure as `dot` so the two stay structurally similar.
    let mut sum = lanes[0];
    for &v in &lanes[1..] {
        sum += v;
    }

    // Tail uses plain `*` and `+` too — matching the main loop's relaxed
    // rounding contract.
    while i < n {
        sum += a[i] * b[i];
        i += 1;
    }

    sum
}

/// Dimensions covered by one block of 4-bit codes.
pub const Q4_BLOCK_DIMS: usize = 128;
/// Bytes in one block of 4-bit codes: one 64-byte cache line.
pub const Q4_BLOCK_BYTES: usize = Q4_BLOCK_DIMS / 2;

/// Dot product of packed 4-bit codes with an `i8` query: the reference.
///
/// # Layout
/// `codes` is a whole number of 64-byte blocks, each covering 128 dimensions.
/// In block `b`, byte `j` (`0..64`) holds dimension `128b + j` in its LOW
/// nibble and dimension `128b + 64 + j` in its HIGH nibble. Splitting a block
/// in halves this way lets every SIMD path unpack with one mask and one shift
/// and then multiply against a CONTIGUOUS run of the query.
///
/// Each nibble is read as an UNSIGNED value `0..=15`; the caller owns any
/// offset it stored them with. The result is exact for every input — no
/// intermediate can overflow (`|sum| <= 15 * 128 * query.len()`, far inside
/// `i32` for any dimension the engine admits) — so every SIMD path must agree
/// with this one exactly, not within a tolerance.
///
/// Panics unless `query.len() == 2 * codes.len()` and both are whole blocks.
pub fn dot_q4(codes: &[u8], query: &[i8]) -> i32 {
    check_q4_shape(codes, query);
    let mut sum = 0i32;
    let (blocks, _) = codes.as_chunks::<Q4_BLOCK_BYTES>();
    let (queries, _) = query.as_chunks::<Q4_BLOCK_DIMS>();
    for (block, q) in blocks.iter().zip(queries) {
        let (q_lo, q_hi) = q.split_at(Q4_BLOCK_BYTES);
        for j in 0..Q4_BLOCK_BYTES {
            sum += i32::from(block[j] & 0x0F) * i32::from(q_lo[j]);
            sum += i32::from(block[j] >> 4) * i32::from(q_hi[j]);
        }
    }
    sum
}

/// The shape contract every `dot_q4` kernel enforces (see [`dot_q4`]).
pub(crate) fn check_q4_shape(codes: &[u8], query: &[i8]) {
    assert_eq!(
        codes.len() % Q4_BLOCK_BYTES,
        0,
        "dot_q4: codes are not whole blocks"
    );
    assert_eq!(
        query.len(),
        2 * codes.len(),
        "dot_q4: query does not match the codes"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn q4_layout_low_nibble_first_half_high_nibble_second_half() {
        // Byte 3 of block 0: low nibble 5 (dim 3), high nibble 9 (dim 67).
        let mut codes = vec![0u8; Q4_BLOCK_BYTES];
        codes[3] = 0x95;
        let mut query = vec![0i8; Q4_BLOCK_DIMS];
        query[3] = -2;
        query[67] = 7;
        assert_eq!(dot_q4(&codes, &query), 5 * -2 + 9 * 7);
    }

    #[test]
    fn q4_extremes_do_not_overflow() {
        let codes = vec![0xFFu8; 512 * Q4_BLOCK_BYTES];
        let query = vec![-128i8; 512 * Q4_BLOCK_DIMS];
        assert_eq!(dot_q4(&codes, &query), 15 * -128 * 512 * 128);
    }

    #[test]
    #[should_panic]
    fn q4_partial_block_panics() {
        dot_q4(&[0u8; 10], &[0i8; 20]);
    }

    #[test]
    fn zero_length() {
        assert_eq!(dot(&[], &[]), 0.0);
    }

    #[test]
    fn one_element() {
        assert_eq!(dot(&[3.0], &[4.0]), 12.0);
    }

    #[test]
    fn full_chunk_no_tail() {
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let b = [8.0f32, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        // 8 + 14 + 18 + 20 + 20 + 18 + 14 + 8 = 120
        assert_eq!(dot(&a, &b), 120.0);
    }

    #[test]
    fn chunk_plus_tail() {
        let a: Vec<f32> = (0..11).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..11).map(|i| (i as f32) * 2.0).collect();
        let expected: f32 = (0..11).map(|i| (i as f32) * (i as f32) * 2.0).sum();
        // Reference uses the same lane-grouped path, but for tiny inputs the
        // total is small enough that exact integer arithmetic agrees.
        assert_eq!(dot(&a, &b), expected);
    }

    #[test]
    #[should_panic]
    fn length_mismatch_panics() {
        dot(&[1.0, 2.0], &[1.0]);
    }
}
