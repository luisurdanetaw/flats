//! 4-bit scalar quantization with EXACT error bounds — the first pass of a
//! search.
//!
//! # Why
//! A brute-force scan over `f32` rows is bound by memory bandwidth, not
//! arithmetic: every query streams `4 * dim` bytes per row. Scanning 4-bit
//! codes instead streams `dim / 2` — an eighth — and the `f32` rows are then
//! read only for the few candidates the codes cannot rule out.
//!
//! # Why the answer is still exact
//! For a stored row `x` with codes `x̂` and a query `q` with codes `q̂`,
//!
//! ```text
//!   q·x = q̂·x̂ + q·(x − x̂) + (q − q̂)·x̂
//!   |q·x − q̂·x̂| <= ‖q‖·‖x − x̂‖ + ‖q − q̂‖·‖x̂‖        (Cauchy–Schwarz, twice)
//! ```
//!
//! `q̂·x̂` comes from an exact integer dot product, and each row stores its
//! own `‖x − x̂‖` and `‖x̂‖` (rounded UP), so every row gets an interval its
//! true score cannot leave. The interval is then widened by a bound on the
//! rounding error of the `f32` kernel that computes the score the engine
//! actually ranks by ([`crate::simd::dot`]), so the comparison is against THAT
//! number, not an idealized one. A row whose upper bound is below a score
//! some `k` rows are known to reach can be skipped without being read; see
//! `index::search` for how that is used.
//!
//! The bound is a worst case over every query direction, so it never depends
//! on the data being "nice": clustered, adversarial or duplicated data makes
//! the pruning weaker (more rows get re-scored exactly), never the answer
//! wrong.
//!
//! # Codes
//! Per row, symmetric levels `-7..=7` times a per-row scale, stored as the
//! nibble `level + 8` (layout: [`crate::simd::scalar::dot_q4`]). The scale is
//! chosen per row from a few candidates by the smallest residual — clipping
//! the largest coordinates is allowed, because the residual that is stored is
//! the one actually incurred. The query is quantized to `i8` (`-127..=127`)
//! with its own scale.
//!
//! # Two tiers
//! The first tier's residual `x − x̂` is itself quantized the same way, into a
//! second set of codes (`r̂`, the "refinement"). `x̂ + r̂` is roughly 15 times
//! closer to `x` than `x̂` is, so for the few rows the first tier cannot rule
//! out, the refinement's interval (same algebra, with `x̂ + r̂` for `x̂`)
//! usually can — and those rows are then never read as `f32` at all. A search
//! reads the refinement only for those rows, so it costs disk, not scan time.

use crate::simd::{Q4_BLOCK_BYTES, Q4_BLOCK_DIMS, dot_q4};

/// Bytes of per-row parameters: scale, residual norm, code norm, flags.
pub(crate) const PARAM_BYTES: usize = 16;
/// Bytes of per-row refinement parameters: scale, residual norm, code norm,
/// 4 bytes of zero padding.
pub(crate) const REFINE_BYTES: usize = 16;

/// Row flag: no bound could be computed (a non-finite coordinate, or a norm
/// past [`MAX_NORM`]). Such a row is always re-scored exactly.
pub(crate) const FLAG_UNBOUNDED: u32 = 1;

/// Largest code level; codes are `-LEVELS..=LEVELS`.
const LEVELS: f32 = 7.0;
/// Stored nibble = level + `OFFSET`, so nibbles are `1..=15`.
const OFFSET: i64 = 8;
/// Both nibbles of a byte holding level 0.
const ZERO_BYTE: u8 = 0x88;
/// Largest query code magnitude.
const QUERY_LEVELS: f64 = 127.0;

/// Past this norm a row or query is not quantized. It keeps every product of
/// two norms (`<= 1e30`) far from `f32` overflow, so the `f32` scores being
/// bounded are finite, and the bound's own arithmetic stays exact enough.
const MAX_NORM: f64 = 1e15;

/// Candidate scales, as fractions of `max|x| / LEVELS`. 1.0 never clips; the
/// smaller ones clip the extremes to refine everything else, which wins for
/// heavy-tailed rows. The smallest residual is kept.
const SCALE_FACTORS: [f32; 5] = [1.0, 0.85, 0.7, 0.55, 0.4];

/// Bytes of codes per row for `dim` dimensions (whole 128-dimension blocks).
pub(crate) fn code_bytes(dim: usize) -> usize {
    dim.div_ceil(Q4_BLOCK_DIMS) * Q4_BLOCK_BYTES
}

/// A row's parameters, as stored beside its codes (little-endian).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RowParams {
    /// The code scale: coordinate ≈ `scale * level`.
    pub scale: f32,
    /// `‖x − x̂‖`, rounded up.
    pub resid: f32,
    /// `‖x̂‖`, rounded up.
    pub recon: f32,
    /// [`FLAG_UNBOUNDED`] or 0.
    pub flags: u32,
}

impl RowParams {
    const UNBOUNDED: RowParams = RowParams {
        scale: 0.0,
        resid: 0.0,
        recon: 0.0,
        flags: FLAG_UNBOUNDED,
    };

    pub(crate) fn to_le_bytes(self) -> [u8; PARAM_BYTES] {
        let mut b = [0u8; PARAM_BYTES];
        b[0..4].copy_from_slice(&self.scale.to_le_bytes());
        b[4..8].copy_from_slice(&self.resid.to_le_bytes());
        b[8..12].copy_from_slice(&self.recon.to_le_bytes());
        b[12..16].copy_from_slice(&self.flags.to_le_bytes());
        b
    }

    pub(crate) fn from_le_bytes(b: [u8; PARAM_BYTES]) -> RowParams {
        let f = |i: usize| [b[i], b[i + 1], b[i + 2], b[i + 3]];
        RowParams {
            scale: f32::from_le_bytes(f(0)),
            resid: f32::from_le_bytes(f(4)),
            recon: f32::from_le_bytes(f(8)),
            flags: u32::from_le_bytes(f(12)),
        }
    }
}

/// A row's refinement parameters (little-endian). `resid` and `recon` here
/// are for BOTH tiers together: `‖x − x̂ − r̂‖` and `‖x̂ + r̂‖`, rounded up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct RefineParams {
    /// The refinement codes' scale.
    pub scale: f32,
    /// `‖x − x̂ − r̂‖`, rounded up.
    pub resid: f32,
    /// `‖x̂ + r̂‖`, rounded up.
    pub recon: f32,
}

impl RefineParams {
    const ZERO: RefineParams = RefineParams {
        scale: 0.0,
        resid: 0.0,
        recon: 0.0,
    };

    pub(crate) fn to_le_bytes(self) -> [u8; REFINE_BYTES] {
        let mut b = [0u8; REFINE_BYTES];
        b[0..4].copy_from_slice(&self.scale.to_le_bytes());
        b[4..8].copy_from_slice(&self.resid.to_le_bytes());
        b[8..12].copy_from_slice(&self.recon.to_le_bytes());
        b
    }

    pub(crate) fn from_le_bytes(b: [u8; REFINE_BYTES]) -> RefineParams {
        let f = |i: usize| [b[i], b[i + 1], b[i + 2], b[i + 3]];
        RefineParams {
            scale: f32::from_le_bytes(f(0)),
            resid: f32::from_le_bytes(f(4)),
            recon: f32::from_le_bytes(f(8)),
        }
    }
}

/// The smallest `f32` not below `v` (`v` finite and non-negative).
fn round_up(v: f64) -> f32 {
    let f = v as f32;
    if f64::from(f) < v { f.next_up() } else { f }
}

/// Where dimension `i` lives: (byte index, high nibble?).
#[cfg(test)]
fn nibble_at(i: usize) -> (usize, bool) {
    let block = i / Q4_BLOCK_DIMS;
    let within = i % Q4_BLOCK_DIMS;
    let half = Q4_BLOCK_BYTES;
    (block * Q4_BLOCK_BYTES + within % half, within >= half)
}

/// `1.5 * 2^23`: adding and subtracting it rounds an `f32` of magnitude
/// below `2^22` to the nearest integer (ties to even) with two plain adds.
const ROUND_MAGIC: f32 = 12_582_912.0;

/// Level for coordinate `v` at a scale whose reciprocal is `inv`.
///
/// Pure `f32` arithmetic (multiply, clamp, the magic-number round) so the
/// scale search auto-vectorizes; `f32::round` is a libm call on the baseline
/// x86_64 target. Which level a coordinate gets never affects CORRECTNESS —
/// the stored residual is computed, in f64, from the levels actually chosen —
/// so this only has to be deterministic, and IEEE arithmetic is.
#[inline]
fn level(v: f32, inv: f32) -> f32 {
    ((v * inv).clamp(-LEVELS, LEVELS) + ROUND_MAGIC) - ROUND_MAGIC
}

/// The candidate scale with the smallest residual for `v` (whose largest
/// magnitude is `max > 0`), or `None` if every candidate underflows.
fn best_scale(v: &[f32], max: f32, factors: &[f32]) -> Option<f32> {
    let mut best: Option<(f32, f32)> = None;
    for &factor in factors {
        let s = max / LEVELS * factor;
        let inv = 1.0 / s;
        if !(s > 0.0 && inv.is_finite()) {
            continue;
        }
        // An f32 sum is plenty to RANK the candidates. Eight independent
        // lanes, so the loop vectorizes (one running sum is a serial chain).
        let err = |v: f32| {
            let e = v - s * level(v, inv);
            e * e
        };
        let (chunks, tail) = v.as_chunks::<8>();
        let mut lanes = [0.0f32; 8];
        for c in chunks {
            for (lane, &v) in lanes.iter_mut().zip(c) {
                *lane += err(v);
            }
        }
        let err2 = lanes.iter().sum::<f32>() + tail.iter().map(|&v| err(v)).sum::<f32>();
        if best.is_none_or(|(_, b)| err2 < b) {
            best = Some((s, err2));
        }
    }
    best.map(|(s, _)| s)
}

/// Write `v`'s levels at `scale` into `codes`; return the reconstruction
/// `scale * level` per coordinate, in f64 (exact: a 24-bit mantissa times a
/// level of at most 3 bits).
fn encode(v: &[f32], scale: f32, codes: &mut [u8]) -> Vec<f64> {
    let inv = 1.0 / scale;
    // Levels first (vectorizes), zero-padded to whole blocks; then pack each
    // block's two halves into the low and high nibbles (branch-free).
    let mut levels = vec![0.0f32; codes.len() * 2];
    for (l, &x) in levels.iter_mut().zip(v) {
        *l = level(x, inv);
    }
    let nibble = |l: f32| (l as i32 + OFFSET as i32) as u8;
    let (blocks, _) = codes.as_chunks_mut::<Q4_BLOCK_BYTES>();
    let (lv, _) = levels.as_chunks::<Q4_BLOCK_DIMS>();
    for (block, lv) in blocks.iter_mut().zip(lv) {
        let (lo, hi) = lv.split_at(Q4_BLOCK_BYTES);
        for ((byte, &lo), &hi) in block.iter_mut().zip(lo).zip(hi) {
            *byte = nibble(lo) | (nibble(hi) << 4);
        }
    }
    let s64 = f64::from(scale);
    levels[..v.len()].iter().map(|&l| s64 * f64::from(l)).collect()
}

/// `Σ v²`, in four independent lanes (so it vectorizes) and a fixed order
/// (so it is deterministic).
fn sum_sq(v: &[f64]) -> f64 {
    let (chunks, tail) = v.as_chunks::<4>();
    let mut lanes = [0.0f64; 4];
    for c in chunks {
        for (lane, &x) in lanes.iter_mut().zip(c) {
            *lane += x * x;
        }
    }
    lanes.iter().sum::<f64>() + tail.iter().map(|x| x * x).sum::<f64>()
}

/// `‖v‖`, rounded up to an `f32`; the 1e-12 covers the f64 rounding in the
/// sum itself.
fn norm_up(v: &[f64]) -> f32 {
    round_up(sum_sq(v).sqrt() * (1.0 + 1e-12))
}

/// Largest magnitude in `v` (finite input), in eight lanes so it vectorizes.
fn max_abs(v: &[f32]) -> f32 {
    let (chunks, tail) = v.as_chunks::<8>();
    let mut lanes = [0.0f32; 8];
    for c in chunks {
        for (lane, &x) in lanes.iter_mut().zip(c) {
            let a = x.abs();
            *lane = if a > *lane { a } else { *lane };
        }
    }
    lanes.iter().chain(tail).fold(0.0f32, |m, x| m.max(x.abs()))
}

/// Quantize one row into `codes` and `refine` (each exactly [`code_bytes`]
/// long) and return both tiers' parameters. Deterministic: the same vector
/// always yields the same bytes, which keeps WAL replay's rewrite of a row a
/// byte-for-byte no-op.
pub(crate) fn quantize_row(
    x: &[f32],
    codes: &mut [u8],
    refine: &mut [u8],
) -> (RowParams, RefineParams) {
    debug_assert_eq!(codes.len(), code_bytes(x.len()));
    debug_assert_eq!(refine.len(), code_bytes(x.len()));
    codes.fill(ZERO_BYTE);
    refine.fill(ZERO_BYTE);
    let zero = RowParams {
        scale: 0.0,
        resid: 0.0,
        recon: 0.0,
        flags: 0,
    };

    if x.iter().any(|v| !v.is_finite()) {
        return (RowParams::UNBOUNDED, RefineParams::ZERO);
    }
    let xs: Vec<f64> = x.iter().map(|&v| f64::from(v)).collect();
    let norm = sum_sq(&xs).sqrt();
    if norm.is_nan() || norm > MAX_NORM {
        return (RowParams::UNBOUNDED, RefineParams::ZERO);
    }
    let max = max_abs(x);
    if max == 0.0 {
        return (zero, RefineParams::ZERO);
    }
    let Some(scale) = best_scale(x, max, &SCALE_FACTORS) else {
        // Every candidate scale underflowed (subnormal coordinates): no
        // codes in either tier; the residual is the whole vector.
        let resid = norm_up(&xs);
        let row = RowParams { resid, ..zero };
        let refined = RefineParams {
            resid,
            ..RefineParams::ZERO
        };
        return (row, refined);
    };
    let rec = encode(x, scale, codes);
    // What tier 1 left over, exactly (f64), and as the f32 tier 2 encodes.
    let left: Vec<f64> = xs.iter().zip(&rec).map(|(v, r)| v - r).collect();
    let row = RowParams {
        scale,
        resid: norm_up(&left),
        recon: norm_up(&rec),
        flags: 0,
    };

    let left32: Vec<f32> = left.iter().map(|&l| l as f32).collect();
    let left_max = max_abs(&left32);
    let refined = match (left_max > 0.0).then(|| best_scale(&left32, left_max, &SCALE_FACTORS)).flatten() {
        None => RefineParams {
            scale: 0.0,
            resid: row.resid,
            recon: row.recon,
        },
        Some(scale2) => {
            let rec2 = encode(&left32, scale2, refine);
            let resid: Vec<f64> = left.iter().zip(&rec2).map(|(l, r)| l - r).collect();
            let recon: Vec<f64> = rec.iter().zip(&rec2).map(|(a, b)| a + b).collect();
            RefineParams {
                scale: scale2,
                resid: norm_up(&resid),
                recon: norm_up(&recon),
            }
        }
    };
    (row, refined)
}

/// A quantized query and the constants its bounds need.
pub(crate) struct QueryCodes {
    /// `i8` codes, zero-padded to whole blocks.
    pub codes: Vec<i8>,
    scale: f64,
    norm: f64,
    resid: f64,
    sum: i64,
    /// Relative slack: the `f32` kernel's rounding error, as a fraction of
    /// `‖q‖·‖x‖`, plus room for this module's own f64 rounding.
    rel: f64,
}

/// Absolute slack: covers `f32` products that underflow (subnormal inputs).
const ABS_SLACK: f64 = 1e-37;

impl QueryCodes {
    /// Quantize `q`, or `None` when it has a non-finite coordinate or a norm
    /// past [`MAX_NORM`] — the caller then scans exactly.
    pub(crate) fn new(q: &[f32]) -> Option<QueryCodes> {
        let padded = q.len().div_ceil(Q4_BLOCK_DIMS) * Q4_BLOCK_DIMS;
        let mut norm2 = 0.0f64;
        let mut max = 0.0f64;
        for &v in q {
            if !v.is_finite() {
                return None;
            }
            let v = f64::from(v);
            norm2 += v * v;
            max = max.max(v.abs());
        }
        let norm = norm2.sqrt() * (1.0 + 1e-12);
        if norm.is_nan() || norm > MAX_NORM {
            return None;
        }
        let mut codes = vec![0i8; padded];
        let mut resid2 = 0.0f64;
        let mut sum = 0i64;
        let scale = max / QUERY_LEVELS;
        if scale > 0.0 {
            for (c, &v) in codes.iter_mut().zip(q) {
                let v = f64::from(v);
                let l = (v / scale).round().clamp(-QUERY_LEVELS, QUERY_LEVELS);
                let e = v - scale * l;
                resid2 += e * e;
                sum += l as i64;
                *c = l as i8;
            }
        }
        // `dot` accumulates in 8 lanes of `dim / 8` fused steps, then folds 8
        // lanes and an FMA tail: far fewer than `dim + 16` roundings, each at
        // most 2^-24 relative to the running magnitude sum `Σ|q_j x_j| <=
        // ‖q‖‖x‖`. Taking 2^-23 per step doubles that again for margin.
        let rel = (q.len() as f64 + 16.0) * f64::from(f32::EPSILON) + 1e-9;
        Some(QueryCodes {
            codes,
            scale,
            norm,
            resid: resid2.sqrt() * (1.0 + 1e-12),
            sum,
            rel,
        })
    }

    /// `(lower, upper)` on the `f32` score of the row with `params` whose codes
    /// give `dot_q4 == d`. Either end may be infinite: an unbounded row, or
    /// parameters that do not make sense (a damaged file), yield
    /// `(-inf, +inf)` — always re-scored, never wrongly skipped.
    pub(crate) fn bounds(&self, params: RowParams, d: i32) -> (f64, f64) {
        const OPEN: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);
        let resid = f64::from(params.resid);
        let recon = f64::from(params.recon);
        let scale = f64::from(params.scale);
        if params.flags != 0 || !(resid >= 0.0 && recon >= 0.0 && scale.is_finite()) {
            return OPEN;
        }
        let approx = self.scale * scale * (i64::from(d) - OFFSET * self.sum) as f64;
        let bound = self.norm * resid
            + self.resid * recon
            + self.rel * self.norm * (recon + resid)
            + ABS_SLACK;
        let (lo, hi) = (approx - bound, approx + bound);
        if lo.is_finite() && hi.is_finite() {
            (lo, hi)
        } else {
            OPEN
        }
    }

    /// Bounds for one stored row, straight from its codes.
    #[cfg(test)]
    pub(crate) fn bounds_for(&self, params: RowParams, codes: &[u8]) -> (f64, f64) {
        if params.flags != 0 {
            return self.bounds(params, 0);
        }
        self.bounds(params, self.dot(codes))
    }

    /// `dot_q4` of `codes` with this query.
    pub(crate) fn dot(&self, codes: &[u8]) -> i32 {
        dot_q4(codes, &self.codes)
    }

    /// The tighter `(lower, upper)` from both tiers: `d` is the first tier's
    /// `dot_q4` (as given to [`bounds`](Self::bounds)), `d2` the refinement's.
    /// Same contract: damaged or unbounded parameters give `(-inf, +inf)`.
    pub(crate) fn refined_bounds(
        &self,
        params: RowParams,
        d: i32,
        refine: RefineParams,
        d2: i32,
    ) -> (f64, f64) {
        const OPEN: (f64, f64) = (f64::NEG_INFINITY, f64::INFINITY);
        let scale = f64::from(params.scale);
        let scale2 = f64::from(refine.scale);
        let resid = f64::from(refine.resid);
        let recon = f64::from(refine.recon);
        if params.flags != 0
            || !(resid >= 0.0 && recon >= 0.0 && scale.is_finite() && scale2.is_finite())
        {
            return OPEN;
        }
        let offset = OFFSET * self.sum;
        let approx = self.scale
            * (scale * (i64::from(d) - offset) as f64 + scale2 * (i64::from(d2) - offset) as f64);
        let bound = self.norm * resid
            + self.resid * recon
            + self.rel * self.norm * (recon + resid)
            + ABS_SLACK;
        let (lo, hi) = (approx - bound, approx + bound);
        if lo.is_finite() && hi.is_finite() {
            (lo, hi)
        } else {
            OPEN
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::dot;

    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }
        fn unit(&mut self) -> f32 {
            (self.next() >> 40) as f32 / (1u64 << 24) as f32 - 0.5
        }
        fn gauss(&mut self) -> f32 {
            (0..12).map(|_| self.unit()).sum()
        }
    }

    /// Unpack a row's codes back to levels (test-only inverse of the layout).
    fn levels(codes: &[u8], dim: usize) -> Vec<i64> {
        (0..dim)
            .map(|i| {
                let (b, high) = nibble_at(i);
                let n = if high { codes[b] >> 4 } else { codes[b] & 0x0F };
                i64::from(n) - OFFSET
            })
            .collect()
    }

    fn check_bounds(x: &[f32], q: &[f32]) {
        let mut codes = vec![0u8; code_bytes(x.len())];
        let mut refine = vec![0u8; code_bytes(x.len())];
        let (p, p2) = quantize_row(x, &mut codes, &mut refine);
        let qc = QueryCodes::new(q).expect("finite query");
        let f = f64::from(dot(q, x));
        let (lo, hi) = qc.bounds_for(p, &codes);
        assert!(lo <= f && f <= hi, "score {f} outside [{lo}, {hi}]");
        let (lo2, hi2) = qc.refined_bounds(p, qc.dot(&codes), p2, qc.dot(&refine));
        assert!(lo2 <= f && f <= hi2, "score {f} outside refined [{lo2}, {hi2}]");
    }

    #[test]
    fn the_bound_holds_across_shapes_and_scales() {
        let mut r = Rng(0x1234_5678_9ABC_DEF1);
        for &dim in &[1usize, 2, 7, 64, 127, 128, 129, 300, 768, 1536] {
            for scale in [1e-30f32, 1e-6, 1.0, 1e3, 1e12] {
                for _ in 0..20 {
                    let x: Vec<f32> = (0..dim).map(|_| r.gauss() * scale).collect();
                    let q: Vec<f32> = (0..dim).map(|_| r.unit() * scale).collect();
                    check_bounds(&x, &q);
                    // The near-best case for the score: q along x.
                    check_bounds(&x, &x);
                    let neg: Vec<f32> = x.iter().map(|v| -v).collect();
                    check_bounds(&x, &neg);
                }
            }
        }
    }

    #[test]
    fn the_bound_holds_for_spiky_and_sparse_rows() {
        let dim = 768;
        let mut x = vec![0.0f32; dim];
        x[5] = 1000.0;
        x[700] = -1e-3;
        let q: Vec<f32> = (0..dim).map(|i| (i as f32).sin()).collect();
        check_bounds(&x, &q);
        check_bounds(&q, &x);
        let tiny = vec![f32::from_bits(1); dim]; // smallest subnormal
        check_bounds(&tiny, &q);
        check_bounds(&q, &tiny);
    }

    #[test]
    fn codes_reconstruct_within_the_stored_residual() {
        let mut r = Rng(99);
        let x: Vec<f32> = (0..768).map(|_| r.gauss()).collect();
        let mut codes = vec![0u8; code_bytes(768)];
        let mut refine = vec![0u8; code_bytes(768)];
        let (p, p2) = quantize_row(&x, &mut codes, &mut refine);
        // The refinement is much closer than the first tier alone.
        assert!(p2.resid * 8.0 < p.resid, "tier 2 {} vs tier 1 {}", p2.resid, p.resid);
        let lv = levels(&codes, 768);
        let err2: f64 = x
            .iter()
            .zip(&lv)
            .map(|(&v, &l)| (f64::from(v) - f64::from(p.scale) * l as f64).powi(2))
            .sum();
        assert!(err2.sqrt() <= f64::from(p.resid));
        assert!(lv.iter().all(|l| (-7..=7).contains(l)));
        // Typical gaussian rows: the residual is a small fraction of the norm.
        let norm = x.iter().map(|v| f64::from(*v).powi(2)).sum::<f64>().sqrt();
        assert!(f64::from(p.resid) < 0.12 * norm, "resid {} norm {norm}", p.resid);
    }

    #[test]
    fn non_finite_and_huge_rows_are_unbounded() {
        let mut codes = vec![0u8; code_bytes(4)];
        let mut refine = vec![0u8; code_bytes(4)];
        for x in [
            [1.0, f32::NAN, 0.0, 0.0],
            [f32::INFINITY, 0.0, 0.0, 0.0],
            [1e20, 0.0, 0.0, 0.0],
        ] {
            let (p, p2) = quantize_row(&x, &mut codes, &mut refine);
            assert_eq!(p.flags, FLAG_UNBOUNDED);
            let qc0 = QueryCodes::new(&[1.0, 0.0, 0.0, 0.0]).unwrap();
            assert_eq!(qc0.refined_bounds(p, 0, p2, 0), (f64::NEG_INFINITY, f64::INFINITY));
            let qc = QueryCodes::new(&[1.0, 0.0, 0.0, 0.0]).unwrap();
            assert_eq!(qc.bounds_for(p, &codes), (f64::NEG_INFINITY, f64::INFINITY));
        }
        assert!(QueryCodes::new(&[f32::NAN, 0.0]).is_none());
        assert!(QueryCodes::new(&[1e20, 0.0]).is_none());
    }

    #[test]
    fn zero_rows_and_queries_have_a_zero_width_bound_around_zero() {
        let mut codes = vec![0u8; code_bytes(3)];
        let mut refine = vec![0u8; code_bytes(3)];
        let (p, _) = quantize_row(&[0.0, 0.0, 0.0], &mut codes, &mut refine);
        let qc = QueryCodes::new(&[1.0, 2.0, 3.0]).unwrap();
        let (lo, hi) = qc.bounds_for(p, &codes);
        assert!(lo <= 0.0 && 0.0 <= hi && hi - lo < 1e-30);
        // A never-written slot reads as all-zero bytes: also a zero score.
        let blank = RowParams::from_le_bytes([0; PARAM_BYTES]);
        let (lo, hi) = qc.bounds_for(blank, &[0u8; 64]);
        assert!(lo <= 0.0 && 0.0 <= hi);
    }

    #[test]
    fn damaged_parameters_open_the_bound_instead_of_lying() {
        let qc = QueryCodes::new(&[1.0, 0.0]).unwrap();
        let open = (f64::NEG_INFINITY, f64::INFINITY);
        let bad = |scale: f32, resid: f32, recon: f32, flags: u32| RowParams {
            scale,
            resid,
            recon,
            flags,
        };
        assert_eq!(qc.bounds(bad(f32::NAN, 0.0, 0.0, 0), 0), open);
        assert_eq!(qc.bounds(bad(1.0, -1.0, 0.0, 0), 0), open);
        assert_eq!(qc.bounds(bad(1.0, 0.0, f32::NAN, 0), 0), open);
        assert_eq!(qc.bounds(bad(1.0, 0.0, 0.0, 7), 0), open);
        assert_eq!(qc.bounds(bad(f32::INFINITY, 0.0, 0.0, 0), 1), open);
    }

    #[test]
    fn damaged_refinement_parameters_open_the_bound() {
        let qc = QueryCodes::new(&[1.0, 0.0]).unwrap();
        let open = (f64::NEG_INFINITY, f64::INFINITY);
        let p = RowParams {
            scale: 1.0,
            resid: 0.0,
            recon: 0.0,
            flags: 0,
        };
        for (scale, resid, recon) in [(f32::NAN, 0.0, 0.0), (1.0, -1.0, 0.0), (1.0, 0.0, f32::NAN)] {
            let p2 = RefineParams { scale, resid, recon };
            assert_eq!(qc.refined_bounds(p, 0, p2, 0), open);
        }
        let p2 = RefineParams::from_le_bytes(RefineParams::ZERO.to_le_bytes());
        assert_eq!(p2, RefineParams::ZERO);
    }

    #[test]
    fn params_round_trip_little_endian() {
        let p = RowParams {
            scale: 0.25,
            resid: 1.5,
            recon: -0.0,
            flags: 1,
        };
        let b = p.to_le_bytes();
        assert_eq!(&b[0..4], &0.25f32.to_le_bytes());
        assert_eq!(RowParams::from_le_bytes(b), p);
    }

    #[test]
    fn quantization_is_deterministic() {
        let mut r = Rng(7);
        let x: Vec<f32> = (0..300).map(|_| r.gauss()).collect();
        let (mut a, mut b) = (vec![0u8; code_bytes(300)], vec![1u8; code_bytes(300)]);
        let (mut a2, mut b2) = (vec![2u8; code_bytes(300)], vec![3u8; code_bytes(300)]);
        assert_eq!(quantize_row(&x, &mut a, &mut a2), quantize_row(&x, &mut b, &mut b2));
        assert_eq!((a, a2), (b, b2));
    }
}
