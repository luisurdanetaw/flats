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

/// Rows in one block of 1-bit codes: one bit of a `u64` filter word each.
pub const SIGN_ROWS: usize = 64;
/// Dimensions per step of [`sign_sums`]; a block's width is a multiple of it.
pub const SIGN_DIMS: usize = 16;
/// Widest block: past it a 16-bit sum could overflow.
pub const SIGN_MAX_DIMS: usize = 4096;
/// Largest table entry [`sign_sums`] accepts, so that four fit in a byte.
pub const SIGN_MAX_ENTRY: u8 = 63;

/// For each of 64 rows and each of `M` queries, the sum of the table entries
/// its 1-bit codes select: the reference.
///
/// # Layout
/// A row's code is one bit per dimension, taken four dimensions (a nibble) at
/// a time. `codes` holds `dims / 8` lines of 64 bytes; in line `p`, byte `r`
/// belongs to row `r`, with dimensions `8p..8p + 4` in its LOW nibble and
/// `8p + 4..8p + 8` in its HIGH one (the lowest dimension in the lowest bit).
/// A table is 16 entries per nibble, in dimension order: `dims / 4 * 16`
/// bytes. So every SIMD path is a byte shuffle per nibble and an addition.
///
/// Integer arithmetic, exact as long as no entry passes [`SIGN_MAX_ENTRY`];
/// every path must agree with this one exactly.
///
/// Panics unless `dims` is a multiple of [`SIGN_DIMS`], at most
/// [`SIGN_MAX_DIMS`], and the same for the codes and every table.
pub fn sign_sums<const M: usize>(
    codes: &[u8],
    tables: [&[u8]; M],
    out: &mut [[u16; SIGN_ROWS]; M],
) {
    check_sign_shape(codes, &tables);
    for (table, out) in tables.iter().zip(out) {
        *out = [0; SIGN_ROWS];
        let (lines, _) = codes.as_chunks::<SIGN_ROWS>();
        let (tables, _) = table.as_chunks::<32>();
        for (line, t) in lines.iter().zip(tables) {
            let (lo, hi) = t.split_at(16);
            for (sum, &byte) in out.iter_mut().zip(line) {
                let picked = u16::from(lo[usize::from(byte & 0x0F)])
                    + u16::from(hi[usize::from(byte >> 4)]);
                *sum = sum.wrapping_add(picked);
            }
        }
    }
}

/// The shape contract every `sign_sums` kernel enforces.
pub(crate) fn check_sign_shape(codes: &[u8], tables: &[&[u8]]) {
    let dims = codes.len() / 8;
    assert!(
        codes.len().is_multiple_of(8 * SIGN_DIMS) && dims <= SIGN_MAX_DIMS,
        "sign_sums: {} bytes of codes are not a valid block",
        codes.len()
    );
    for t in tables {
        assert_eq!(t.len(), 4 * dims, "sign_sums: table does not match the codes");
    }
}

/// What [`bound_rows`] needs to know about a query; see `index::sketch` for
/// where the numbers come from.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundQuery {
    /// Added to every row's estimate.
    pub base: f32,
    /// Value of one unit of a row's [`sign_sums`] total...
    pub step: f32,
    /// ...and of a total of zero.
    pub origin: f32,
    /// Slack per unit of a row's `spread`.
    pub spread: f32,
    /// Slack per unit of a row's `scale`.
    pub rounding: f32,
    /// Slack added to every row.
    pub fixed: f32,
}

/// What [`bound_rows`] needs to know about the 64 rows of a block.
#[derive(Debug, Clone, PartialEq)]
#[repr(C)]
pub struct BoundRows {
    /// Turns the query's side of the product into the row's.
    pub scale: [f32; SIGN_ROWS],
    /// How much of the row its code misses.
    pub spread: [f32; SIGN_ROWS],
    /// Added to the row's estimate.
    pub offset: [f32; SIGN_ROWS],
}

/// Estimates and upper bounds for 64 rows, and the set of rows whose upper
/// bound is NOT below `floor` (so a NaN keeps its row):
///
/// ```text
/// estimate = base + offset + scale * (sum * step + origin)
/// upper    = estimate + sqrt((spread * q.spread)² + (scale * q.rounding)²) + fixed
/// ```
///
/// Plain multiplications and additions in a fixed order, no fused ones, so
/// every build of this function returns the same bits.
#[inline(always)]
pub fn bound_rows(
    sums: &[u16; SIGN_ROWS],
    rows: &BoundRows,
    q: &BoundQuery,
    floor: f32,
    estimate: &mut [f32; SIGN_ROWS],
    upper: &mut [f32; SIGN_ROWS],
) -> u64 {
    for i in 0..SIGN_ROWS {
        let (scale, spread) = (rows.scale[i], rows.spread[i] * q.spread);
        let e = q.base + rows.offset[i] + scale * (f32::from(sums[i]) * q.step + q.origin);
        let rounding = scale * q.rounding;
        estimate[i] = e;
        upper[i] = e + (spread * spread + rounding * rounding).sqrt() + q.fixed;
    }
    let mut keep = 0u64;
    for (i, u) in upper.iter().enumerate() {
        // `!(u < floor)`, not `u >= floor`: a NaN must keep the row.
        keep |= u64::from(!matches!(u.partial_cmp(&floor), Some(core::cmp::Ordering::Less))) << i;
    }
    keep
}

/// `out[i] = matrix row i · v`, for a matrix of `out.len()` rows.
///
/// 64 running sums, so it is fast but NOT bit-compatible with [`dot`]. Each
/// result is within `(len / 64 + 8) * 2^-23` of exact, relative to the
/// product of the two norms. Plain multiplications and additions in a fixed
/// order, which every path keeps, so all return the same bits.
#[inline(always)]
pub fn mat_vec(matrix: &[f32], v: &[f32], out: &mut [f32]) {
    assert_eq!(matrix.len(), v.len() * out.len(), "mat_vec: shape mismatch");
    if v.is_empty() {
        out.fill(0.0);
        return;
    }
    let (v_chunks, v_tail) = v.as_chunks::<64>();
    for (row, out) in matrix.chunks_exact(v.len()).zip(out) {
        let (r_chunks, r_tail) = row.as_chunks::<64>();
        let mut lanes = [0.0f32; 64];
        for (r, v) in r_chunks.iter().zip(v_chunks) {
            for i in 0..64 {
                lanes[i] += r[i] * v[i];
            }
        }
        for (lane, (r, v)) in lanes.iter_mut().zip(r_tail.iter().zip(v_tail)) {
            *lane += r * v;
        }
        // Halve the lanes until one is left.
        let lanes: [f32; 32] = std::array::from_fn(|i| lanes[i] + lanes[i + 32]);
        let lanes: [f32; 16] = std::array::from_fn(|i| lanes[i] + lanes[i + 16]);
        let lanes: [f32; 8] = std::array::from_fn(|i| lanes[i] + lanes[i + 8]);
        let lanes: [f32; 4] = std::array::from_fn(|i| lanes[i] + lanes[i + 4]);
        *out = (lanes[0] + lanes[2]) + (lanes[1] + lanes[3]);
    }
}

/// `v -= Σ weights[i] * matrix row i`. Plain multiplications and subtractions,
/// so every build of this function returns the same bits.
#[inline(always)]
pub fn sub_rows(matrix: &[f32], weights: &[f32], v: &mut [f32]) {
    assert_eq!(matrix.len(), v.len() * weights.len(), "sub_rows: shape mismatch");
    if v.is_empty() {
        return;
    }
    for (row, &w) in matrix.chunks_exact(v.len()).zip(weights) {
        for (v, &r) in v.iter_mut().zip(row) {
            *v -= w * r;
        }
    }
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
