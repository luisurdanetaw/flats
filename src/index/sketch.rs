//! 1-bit codes with a score bound that holds except with negligible
//! probability — the pass before the 4-bit one in a large search.
//!
//! # Why
//! The 4-bit scan (`index::quant`) streams half a byte per dimension of every
//! row. One bit per dimension is a quarter of that, and it still rules out
//! almost every row, so the 4-bit codes are then read only for a few.
//!
//! # Why not the same bound
//! The 4-bit bound is a worst case: however unlucky the data, it holds. For
//! one bit the worst case is so wide that it rules out nothing. But the worst
//! case needs a row's rounding error to point along the query, and a random
//! direction in hundreds of dimensions is nearly perpendicular to any given
//! one. So every vector is first turned by one random rotation, drawn when
//! the sketch is made and unrelated to the data. How far off an estimate can
//! be is then a matter of chance that can be calculated, whatever the data.
//!
//! # The bound
//! Let `c` be a center (the average of a sample of rows, as in
//! `index::quant`), `x` a row, `q` a query, `D` the number of dimensions, `R`
//! the rotation, `y = R(x − c)` and `p = R(q − c)`. Rotations keep dot
//! products, so
//!
//! ```text
//!   q·x = q·c + c·(x − c) + p·y
//! ```
//!
//! The first two terms are computed exactly. For the third, a row keeps only
//! the signs of `y`: `h = sign(y)/√D`, a unit vector at some angle `θ` to
//! `y`. Write `h = cosθ·y/‖y‖ + sinθ·e`, with `e` a unit vector perpendicular
//! to `y`. Then
//!
//! ```text
//!   p·y = (‖y‖/cosθ)·(p·h) − ‖y‖·tanθ·(p·e)
//! ```
//!
//! The first part is the ESTIMATE: `p·h` needs only the signs. The second is
//! the error. `e` depends on the row and on `y`, but GIVEN `y`, a uniformly
//! random `R` leaves the part of `p` perpendicular to `y` pointing in a
//! uniformly random direction of the `D − 1` dimensions that remain. So `p·e`
//! is at most `‖p‖` times one coordinate of a random point on a sphere in
//! `D − 1` dimensions, whose moments are at most those of a normal variable
//! with variance `1/(D − 1)`.
//!
//! `p` is itself rounded, to 16 levels a `step` apart, up or down at random so
//! that each rounding is right on average. Each rounding error is independent
//! and lies in a range one `step` wide, so (Hoeffding) their sum over `h`
//! behaves no worse than a normal variable with variance `step²/4`.
//!
//! Two such errors, the second independent given the first, add their
//! variances. The chance that the total exceeds
//!
//! ```text
//!   slack = √( 2·ln(1/δ) · ( (‖y‖ tanθ)²·‖p‖²/(D−1) + (‖y‖/cosθ)²·step²/4 ) )
//! ```
//!
//! is at most `δ`. Rounding in the `f32` arithmetic is covered separately, by
//! a fixed allowance.
//!
//! # What that means for an answer
//! A search drops a row when `estimate + slack` is below a score that `k` rows
//! are known to reach. That can only make the answer wrong if it happens to
//! one of the `k` rows that belong in it, because dropping any other row is
//! right. So a whole search goes wrong with probability at most `k·δ`, no
//! matter how many rows there are, and `δ` is set to [`FAILURE`]` / k`.
//!
//! This takes the rotation to be independent of the rows and the queries,
//! which is why it is seeded from the operating system's randomness and never
//! leaves the process.
//!
//! The 1-bit code with a random rotation, and the estimator, are from RaBitQ
//! (Gao and Long, SIGMOD 2024), which uses them for approximate search.

use std::hash::{BuildHasher, Hasher};
use std::sync::Arc;

use super::quant::Center;
use crate::simd::{
    BoundQuery, BoundRows, SIGN_DIMS, SIGN_MAX_DIMS, SIGN_ROWS, bound_rows, mat_vec, sign_sums,
    sub_rows,
};

/// The chance that one search misses a row it should have returned, at most.
pub(crate) const FAILURE: f64 = 1e-12;

/// Blocks of [`SIGN_ROWS`] rows in a chunk, the unit a sketch grows by.
pub(crate) const CHUNK_BLOCKS: usize = 16;
/// Rows in a chunk.
pub(crate) const CHUNK_ROWS: usize = CHUNK_BLOCKS * SIGN_ROWS;

/// Fewest dimensions worth a sketch: below it the slack is too wide.
pub(crate) const MIN_DIM: usize = 64;
/// Most dimensions a sketch can cover.
pub(crate) const MAX_DIM: usize = SIGN_MAX_DIMS;

/// Largest value of a rounded query coordinate.
const QUERY_LEVELS: f32 = 15.0;
/// Absolute slack: covers products that underflow in `f32`.
const ABS_SLACK: f64 = 1e-17;
const EPS: f64 = f32::EPSILON as f64;

// ---------------------------------------------------------------------------
// Randomness
// ---------------------------------------------------------------------------

/// A small pseudo-random generator (xoshiro256++).
#[derive(Debug, Clone)]
pub(crate) struct Rng([u64; 4]);

impl Rng {
    /// Seeded from the operating system, by way of the standard library's
    /// randomly keyed hasher.
    pub(crate) fn from_os() -> Rng {
        let word = || std::hash::RandomState::new().build_hasher().finish();
        Rng::from_words([word(), word(), word(), word()])
    }

    #[cfg(test)]
    pub(crate) fn from_seed(seed: u64) -> Rng {
        Rng::from_words([seed, seed ^ 0xA5A5, !seed, seed.rotate_left(32)])
    }

    fn from_words(words: [u64; 4]) -> Rng {
        // SplitMix64 over the words: related seeds give unrelated states, and
        // the all-zero state, which xoshiro never leaves, cannot come out.
        let mut acc = 0x9E37_79B9_7F4A_7C15u64;
        Rng(words.map(|w| {
            acc = acc.wrapping_add(w).wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = acc;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            (z ^ (z >> 31)) | 1
        }))
    }

    pub(crate) fn next(&mut self) -> u64 {
        let s = &mut self.0;
        let out = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        out
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Two independent standard normal values (Box–Muller).
    fn normals(&mut self) -> [f64; 2] {
        let r = (-2.0 * (1.0 - self.unit()).ln()).sqrt();
        let (sin, cos) = (std::f64::consts::TAU * self.unit()).sin_cos();
        [r * cos, r * sin]
    }
}

// ---------------------------------------------------------------------------
// Rotation
// ---------------------------------------------------------------------------

/// A uniformly random rotation (or reflection) of `dims` dimensions, applied
/// to vectors of `dim <= dims` padded with zeros.
#[derive(Debug)]
pub(crate) struct Rotation {
    dim: usize,
    dims: usize,
    /// `dims` rows of `dim` values: the columns that would meet the padding
    /// are left out.
    matrix: Vec<f32>,
}

impl Rotation {
    /// Draw one. `O(dims³)`: about 0.1 s for 768 dimensions. Returns `None` as
    /// soon as `stop` says so.
    pub(crate) fn random(dim: usize, rng: &mut Rng, stop: &dyn Fn() -> bool) -> Option<Rotation> {
        let dims = dim.next_multiple_of(SIGN_DIMS);
        let mut m = vec![0f32; dims * dims];
        for pair in m.chunks_mut(2) {
            for (v, n) in pair.iter_mut().zip(rng.normals()) {
                *v = n as f32;
            }
        }
        // Gram–Schmidt on a matrix of independent normal values gives a
        // uniformly random orthogonal matrix. Each row is made perpendicular
        // to those before it TWICE, which brings it to within rounding error.
        let mut along = vec![0f32; dims];
        for i in 0..dims {
            if i % 64 == 0 && stop() {
                return None;
            }
            let (done, rest) = m.split_at_mut(i * dims);
            let row = &mut rest[..dims];
            for _ in 0..2 {
                mat_vec(done, row, &mut along[..i]);
                sub_rows(done, &along[..i], row);
            }
            let inv = 1.0 / norm(row);
            row.iter_mut().for_each(|v| *v = (f64::from(*v) * inv) as f32);
        }
        if dim < dims {
            m = m.chunks_exact(dims).flat_map(|r| &r[..dim]).copied().collect();
        }
        Some(Rotation {
            dim,
            dims,
            matrix: m,
        })
    }

    fn apply(&self, v: &[f32]) -> Vec<f32> {
        let mut out = vec![0f32; self.dims];
        mat_vec(&self.matrix, v, &mut out);
        out
    }

    /// [`apply`](Self::apply) to each of the vectors in `v`, one after
    /// another; the results, too, one after another. The same bits.
    fn apply_many(&self, v: &[f32], out: &mut [f32]) {
        /// Matrix rows per round, few enough to stay in L1 at common sizes.
        const ROWS: usize = 4;
        for (i, some) in self.matrix.chunks(ROWS * self.dim).enumerate() {
            let n = some.len() / self.dim;
            for (v, out) in v.chunks_exact(self.dim).zip(out.chunks_exact_mut(self.dims)) {
                mat_vec(some, v, &mut out[i * ROWS..][..n]);
            }
        }
    }
}

fn norm(v: &[f32]) -> f64 {
    v.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>().sqrt()
}

fn dot64(a: &[f32], b: &[f32]) -> f64 {
    a.iter().zip(b).map(|(&a, &b)| f64::from(a) * f64::from(b)).sum()
}

/// `out = a − b`, each difference correctly rounded.
fn minus(a: &[f32], b: &[f32], out: &mut [f32]) {
    for (out, (&a, &b)) in out.iter_mut().zip(a.iter().zip(b)) {
        *out = a - b;
    }
}

// ---------------------------------------------------------------------------
// Codes
// ---------------------------------------------------------------------------

/// What rows are coded against. Shared by every chunk of a sketch.
#[derive(Debug)]
pub(crate) struct Frame {
    rotation: Arc<Rotation>,
    center: Center,
}

/// The codes of [`CHUNK_ROWS`] consecutive rows.
pub(crate) struct Chunk {
    /// One block after another, in `simd::sign_sums`'s layout, from
    /// `codes_at` on: that offset puts them on a cache line boundary.
    codes: Vec<u8>,
    codes_at: usize,
    rows: Vec<BoundRows>,
    /// The largest norm of a row in the chunk.
    norm: f64,
}

/// A row's share of a [`BoundRows`]: what turns the query's side into an
/// estimate and a slack.
#[derive(Debug, Clone, Copy, PartialEq)]
struct RowBound {
    scale: f32,
    spread: f32,
    offset: f32,
}

/// The bound of a row that has no code: infinite, so it is always looked at.
const NO_CODE: RowBound = RowBound {
    scale: 0.0,
    spread: f32::INFINITY,
    offset: 0.0,
};

impl Frame {
    pub(crate) fn new(rotation: Arc<Rotation>, center: Center) -> Frame {
        debug_assert_eq!(rotation.dim, center.vector().len());
        Frame { rotation, center }
    }

    pub(crate) fn rotation(&self) -> &Arc<Rotation> {
        &self.rotation
    }

    fn dims(&self) -> usize {
        self.rotation.dims
    }

    /// Bytes of one block's codes.
    fn block_bytes(&self) -> usize {
        self.dims() / 8 * SIGN_ROWS
    }

    /// Code one chunk. `row(i)` is row `i` of it, or `None` for one that is
    /// not there (never written, deleted, or still being written): it gets an
    /// infinite bound, so if it appears later, searches look at it directly.
    pub(crate) fn encode<'a>(&self, row: impl Fn(usize) -> Option<&'a [f32]>) -> Chunk {
        let bytes = self.block_bytes() * CHUNK_BLOCKS;
        let mut codes = vec![0u8; bytes + 63];
        let codes_at = codes.as_ptr().align_offset(64).min(63);
        let empty = BoundRows {
            scale: [NO_CODE.scale; SIGN_ROWS],
            spread: [NO_CODE.spread; SIGN_ROWS],
            offset: [NO_CODE.offset; SIGN_ROWS],
        };
        let mut rows = vec![empty; CHUNK_BLOCKS];
        let mut largest = 0f64;
        let (dim, dims) = (self.rotation.dim, self.dims());
        let mut residuals = vec![0f32; dim * SIGN_ROWS];
        let mut turned = vec![0f32; dims * SIGN_ROWS];
        let blocks = codes[codes_at..codes_at + bytes].chunks_exact_mut(self.block_bytes());
        for (b, (block, rows)) in blocks.zip(&mut rows).enumerate() {
            let mut norms = [None; SIGN_ROWS];
            for lane in 0..SIGN_ROWS {
                let Some(x) = row(b * SIGN_ROWS + lane) else {
                    continue;
                };
                norms[lane] = super::quant::norm(x);
                if norms[lane].is_some() {
                    minus(x, self.center.vector(), &mut residuals[lane * dim..][..dim]);
                }
            }
            // All 64 at once: a few rows of the matrix stay in cache while
            // every vector passes by.
            self.rotation.apply_many(&residuals, &mut turned);
            for lane in 0..SIGN_ROWS {
                let (r, y) = (&residuals[lane * dim..][..dim], &turned[lane * dims..][..dims]);
                let Some(norm) = norms[lane] else { continue };
                let Some(bound) = self.encode_row(r, y, block, lane) else {
                    continue;
                };
                rows.scale[lane] = bound.scale;
                rows.spread[lane] = bound.spread;
                rows.offset[lane] = bound.offset;
                largest = largest.max(norm);
            }
        }
        Chunk {
            codes,
            codes_at,
            rows,
            norm: largest,
        }
    }

    /// Write the signs of `y`, which is `r` (a row minus the center) rotated,
    /// into lane `lane` of `block`; returns the row's bound. `None` if it has
    /// no usable one.
    fn encode_row(&self, r: &[f32], y: &[f32], block: &mut [u8], lane: usize) -> Option<RowBound> {
        let length = norm(y);
        let sum: f64 = y.iter().map(|&v| f64::from(v).abs()).sum();
        let offset = dot64(r, self.center.vector()) as f32;
        let bound = if length == 0.0 {
            RowBound {
                scale: 0.0,
                spread: 0.0,
                offset,
            }
        } else {
            let root = (self.dims() as f64).sqrt();
            let cos = (sum / (root * length)).min(1.0);
            // About 0.8 for nearly every rotation. Far below that the estimate
            // is no use, and its rounding allowance would not hold.
            if cos < 0.5 {
                return None;
            }
            RowBound {
                scale: (length / (root * cos)) as f32,
                // Rounded up, past the error of the arithmetic above.
                spread: ((length * (1.0 - cos * cos).max(0.0).sqrt() / cos + length * 1e-9)
                    * (1.0 + EPS)) as f32,
                offset,
            }
        };
        for (line, eight) in block.as_chunks_mut::<SIGN_ROWS>().0.iter_mut().zip(y.as_chunks::<8>().0) {
            line[lane] = eight
                .iter()
                .enumerate()
                .fold(0, |byte, (j, &v)| byte | u8::from(v >= 0.0) << j);
        }
        Some(bound)
    }
}

// ---------------------------------------------------------------------------
// Queries
// ---------------------------------------------------------------------------

/// A query prepared for one [`Frame`].
pub(crate) struct SketchQuery {
    /// Lookup tables for `simd::sign_sums`.
    table: Vec<u8>,
    /// Everything but `fixed`, which depends on the chunk.
    bound: BoundQuery,
    /// `fixed` is `allowance.0 + allowance.1 * (the chunk's largest norm)`.
    allowance: (f64, f64),
}

impl SketchQuery {
    /// Prepare `q`. `delta` bounds the chance that any ONE row's upper bound
    /// is too low. `None` for a query that cannot be bounded: a non-finite
    /// coordinate or an extreme norm.
    pub(crate) fn new(frame: &Frame, q: &[f32], delta: f64, rng: &mut Rng) -> Option<SketchQuery> {
        let q_norm = super::quant::norm(q)?;
        let center = frame.center.vector();
        let c_norm = frame.center.norm();
        let dims = frame.dims() as f64;
        let mut r = vec![0f32; q.len()];
        minus(q, center, &mut r);
        let p = frame.rotation.apply(&r);
        let p_norm = norm(&p) * (1.0 + 1e-6);

        let largest = p.iter().fold(0f32, |m, v| m.max(v.abs()));
        // A little over the range, so rounding cannot push a value past it.
        let step = 2.0 * largest / QUERY_LEVELS * (1.0 + 4.0 * f32::EPSILON);
        let inv = if step > 0.0 { 1.0 / step } else { 0.0 };
        let levels: Vec<u8> = p
            .iter()
            .map(|&v| {
                let up = (rng.next() >> 40) as f32 / (1u32 << 24) as f32; // [0, 1)
                (v * inv + 0.5 * QUERY_LEVELS + up).floor().clamp(0.0, QUERY_LEVELS) as u8
            })
            .collect();

        // Entry `n` of a table: over its four dimensions, the level where the
        // row's sign is + and its mirror image where it is −. A row's entries
        // then add up to `Σ ±p`, in steps, offset by half the range per
        // dimension.
        let mut table = vec![0u8; levels.len() * 4];
        for (entries, l) in table.as_chunks_mut::<16>().0.iter_mut().zip(levels.as_chunks::<4>().0) {
            for (n, entry) in entries.iter_mut().enumerate() {
                *entry = l
                    .iter()
                    .enumerate()
                    .map(|(j, &l)| if n >> j & 1 == 1 { l } else { QUERY_LEVELS as u8 - l })
                    .sum();
            }
        }

        let width = (2.0 * -delta.ln()).sqrt();
        // Rounding in `f32`. The score itself (as in `index::quant`), then the
        // rotations: each coordinate is off by at most `per` of the norm, so
        // the whole vector by `√dims` times that, once for the row and once
        // for the query, and as much again for a matrix that is not perfectly
        // orthogonal and for the bound's own arithmetic. Then doubled.
        let score = (q.len() as f64 + 16.0) * EPS;
        let per = (dims / 64.0 + 8.0) * EPS;
        let turned = 2.0 * 4.0 * dims.sqrt() * per;
        Some(SketchQuery {
            table,
            bound: BoundQuery {
                base: dot64(q, center) as f32,
                step,
                origin: (f64::from(step) * -0.5 * f64::from(QUERY_LEVELS) * dims) as f32,
                spread: (width * p_norm / (dims - 1.0).sqrt()) as f32,
                rounding: (width * f64::from(step) * dims.sqrt() / 2.0) as f32,
                fixed: 0.0,
            },
            allowance: (
                ABS_SLACK + turned * (q_norm + c_norm) * c_norm,
                score * q_norm + turned * (q_norm + c_norm),
            ),
        })
    }
}

/// Estimates and upper bounds for one block of rows.
pub(crate) struct BlockBounds {
    pub(crate) estimate: [f32; SIGN_ROWS],
    pub(crate) upper: [f32; SIGN_ROWS],
}

impl BlockBounds {
    pub(crate) const ZERO: BlockBounds = BlockBounds {
        estimate: [0.0; SIGN_ROWS],
        upper: [0.0; SIGN_ROWS],
    };
}

impl Chunk {
    /// The block size follows from the chunk's: see [`Frame::encode`].
    fn block(&self, b: usize) -> &[u8] {
        let size = (self.codes.len() - 63) / CHUNK_BLOCKS;
        &self.codes[self.codes_at + b * size..][..size]
    }

    /// Bounds for block `b` and each of `M` queries; returns, for each, the
    /// rows whose upper bound reaches `floors[m]` (or is unknown).
    pub(crate) fn bound<const M: usize>(
        &self,
        b: usize,
        queries: [&SketchQuery; M],
        floors: [f32; M],
        out: &mut [BlockBounds; M],
    ) -> [u64; M] {
        let mut sums = [[0u16; SIGN_ROWS]; M];
        sign_sums(self.block(b), queries.map(|q| &q.table[..]), &mut sums);
        std::array::from_fn(|m| {
            let q = queries[m];
            let bound = BoundQuery {
                fixed: (q.allowance.0 + q.allowance.1 * self.norm) as f32,
                ..q.bound
            };
            let out = &mut out[m];
            bound_rows(&sums[m], &self.rows[b], &bound, floors[m], &mut out.estimate, &mut out.upper)
        })
    }

    /// Bytes this chunk holds.
    pub(crate) fn bytes(&self) -> usize {
        self.codes.len() + self.rows.len() * size_of::<BoundRows>()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::simd::dot;

    fn rotation(dim: usize, seed: u64) -> Rotation {
        Rotation::random(dim, &mut Rng::from_seed(seed), &|| false).unwrap()
    }

    fn frame(dim: usize, seed: u64, center: Vec<f32>) -> Frame {
        Frame::new(Arc::new(rotation(dim, seed)), Center::new(center).unwrap())
    }

    fn gaussian(dim: usize, rng: &mut Rng) -> Vec<f32> {
        (0..dim).map(|_| rng.normals()[0] as f32).collect()
    }

    /// Estimate and upper bound of every row in `rows` (at most a chunk).
    fn bounds(f: &Frame, rows: &[Vec<f32>], q: &[f32], delta: f64, rng: &mut Rng) -> Vec<(f32, f32)> {
        let chunk = f.encode(|i| rows.get(i).map(|r| &r[..]));
        let query = SketchQuery::new(f, q, delta, rng).unwrap();
        let mut out = Vec::new();
        for b in 0..rows.len().div_ceil(SIGN_ROWS) {
            let mut bb = [BlockBounds::ZERO];
            chunk.bound(b, [&query], [f32::NEG_INFINITY], &mut bb);
            out.extend(bb[0].estimate.iter().copied().zip(bb[0].upper));
        }
        out.truncate(rows.len());
        out
    }

    #[test]
    fn a_rotation_keeps_lengths_and_angles() {
        for dim in [64usize, 100, 128, 300, 768] {
            let r = rotation(dim, dim as u64);
            assert_eq!(r.dims % SIGN_DIMS, 0);
            assert!(r.dims >= dim && r.dims < dim + SIGN_DIMS);
            let mut rng = Rng::from_seed(5);
            for _ in 0..20 {
                let (a, b) = (gaussian(dim, &mut rng), gaussian(dim, &mut rng));
                let (ra, rb) = (r.apply(&a), r.apply(&b));
                let scale = norm(&a) * norm(&b);
                assert!((dot64(&ra, &rb) - dot64(&a, &b)).abs() < 1e-5 * scale, "dim={dim}");
                assert!((norm(&ra) / norm(&a) - 1.0).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn rotating_many_gives_the_same_bits_as_one_by_one() {
        for dim in [64usize, 100, 768] {
            let r = rotation(dim, 9);
            let mut rng = Rng::from_seed(6);
            let v: Vec<f32> = (0..3).flat_map(|_| gaussian(dim, &mut rng)).collect();
            let mut many = vec![0f32; 3 * r.dims];
            r.apply_many(&v, &mut many);
            let one: Vec<f32> = v.chunks_exact(dim).flat_map(|v| r.apply(v)).collect();
            assert_eq!(many, one);
        }
    }

    #[test]
    fn rotations_follow_their_seed_and_can_be_stopped() {
        assert_eq!(rotation(64, 1).matrix, rotation(64, 1).matrix);
        assert_ne!(rotation(64, 1).matrix, rotation(64, 2).matrix);
        assert!(Rotation::random(64, &mut Rng::from_seed(1), &|| true).is_none());
        // Two from the operating system never agree.
        assert_ne!(Rng::from_os().next(), Rng::from_os().next());
    }

    /// A fixed unit vector lands on a uniformly random point: each coordinate
    /// has mean 0 and variance 1/D, wherever it started. This is the one
    /// property of the rotation the bound rests on.
    #[test]
    fn a_rotation_sends_any_direction_anywhere() {
        let dim = 64;
        for axis in [0usize, 63] {
            let mut v = vec![0f32; dim];
            v[axis] = 1.0;
            let (mut sum, mut sq, mut fourth) = (vec![0f64; dim], vec![0f64; dim], 0f64);
            let n = 3000;
            for turned in spread(n, |seed| rotation(dim, 1000 + seed).apply(&v)) {
                for (j, &y) in turned.iter().enumerate() {
                    let y = f64::from(y) * (dim as f64).sqrt();
                    sum[j] += y;
                    sq[j] += y * y;
                    fourth += y.powi(4);
                }
            }
            let n = n as f64;
            for j in 0..dim {
                assert!((sum[j] / n).abs() < 5.0 / n.sqrt(), "axis={axis} j={j} mean {}", sum[j] / n);
                assert!((sq[j] / n - 1.0).abs() < 5.0 * (2.0 / n).sqrt(), "axis={axis} j={j}");
            }
            // E[y⁴] on the sphere is 3D/(D+2), just under a normal's 3.
            let fourth = fourth / (n * dim as f64);
            assert!((fourth - 3.0 * 64.0 / 66.0).abs() < 0.1, "fourth moment {fourth}");
        }
    }

    /// (what it is, row, query, center)
    type Pair = (&'static str, Vec<f32>, Vec<f32>, Vec<f32>);

    /// Row and query pairs picked to be awkward.
    fn awkward(dim: usize) -> Vec<Pair> {
        let mut r = Rng::from_seed(99);
        let axis = |i: usize, v: f32| {
            let mut a = vec![0f32; dim];
            a[i] = v;
            a
        };
        let noise = gaussian(dim, &mut r);
        let other = gaussian(dim, &mut r);
        let zero = vec![0f32; dim];
        let ones = vec![1f32; dim];
        let signs: Vec<f32> = (0..dim).map(|i| if i % 2 == 0 { 1.0 } else { -1.0 }).collect();
        let add = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a + b).collect::<Vec<f32>>();
        vec![
            ("random", noise.clone(), other.clone(), zero.clone()),
            ("same vector", noise.clone(), noise.clone(), zero.clone()),
            ("opposite", noise.clone(), noise.iter().map(|v| -v).collect(), zero.clone()),
            ("one axis", axis(3, 1.0), axis(3, 1.0), zero.clone()),
            ("two axes", axis(3, 1.0), axis(4, 1.0), zero.clone()),
            ("all equal", ones.clone(), ones.clone(), zero.clone()),
            ("signs", ones.clone(), signs.clone(), zero.clone()),
            ("spiky query", ones.clone(), add(&axis(7, 50.0), &noise), zero),
            ("far center", add(&noise, &axis(9, 30.0)), add(&other, &axis(9, 30.0)), axis(9, 30.0)),
            ("wrong center", noise, other, axis(9, 30.0)),
        ]
    }

    /// THE test of the bound: over many rotations, a row's upper bound may be
    /// too low at most a fraction `delta` of the time, for every awkward pair.
    /// Real searches use a `delta` no test could observe failing, so this uses
    /// ones it can.
    #[test]
    fn the_bound_fails_no_more_often_than_promised() {
        let dim = 64;
        let rounds = 4000;
        let pairs = awkward(dim);
        let deltas = [0.3, 0.05, 0.005];
        let results = spread(rounds, |round| {
            let mut failures = vec![[0usize; 3]; pairs.len()];
            // The error in units of its own predicted deviation.
            let mut squares = vec![0f64; pairs.len()];
            let rotation = Arc::new(rotation(dim, 50_000 + round));
            let mut rng = Rng::from_seed(round);
            for (i, (_, x, q, c)) in pairs.iter().enumerate() {
                let f = Frame::new(Arc::clone(&rotation), Center::new(c.clone()).unwrap());
                let score = dot(q, x);
                let chunk = f.encode(|lane| (lane == 5).then_some(&x[..]));
                for (d, &delta) in deltas.iter().enumerate() {
                    let query = SketchQuery::new(&f, q, delta, &mut rng).unwrap();
                    let mut out = [BlockBounds::ZERO];
                    chunk.bound(0, [&query], [0.0], &mut out);
                    let (estimate, upper) = (out[0].estimate[5], out[0].upper[5]);
                    failures[i][d] = usize::from(upper < score);
                    if d == 0 {
                        let deviation = f64::from(upper - estimate) / (-2.0 * delta.ln()).sqrt();
                        squares[i] = (f64::from(score - estimate) / deviation.max(1e-30)).powi(2);
                    }
                }
            }
            (failures, squares)
        });
        let mut failures = vec![[0usize; 3]; pairs.len()];
        let mut squares = vec![0f64; pairs.len()];
        for (f, q) in &results {
            for i in 0..pairs.len() {
                (0..3).for_each(|d| failures[i][d] += f[i][d]);
                squares[i] += q[i];
            }
        }
        for (i, (name, ..)) in pairs.iter().enumerate() {
            for (d, &delta) in deltas.iter().enumerate() {
                let expected = delta * rounds as f64;
                let allowed = expected + 4.0 * expected.sqrt() + 1.0;
                assert!(
                    failures[i][d] as f64 <= allowed,
                    "{name}: {} failures in {rounds} at delta {delta}",
                    failures[i][d]
                );
            }
            let variance = squares[i] / rounds as f64;
            assert!(variance < 1.1, "{name}: the error's variance is {variance} times the prediction");
        }
        // And the prediction is not uselessly loose either: for an ordinary
        // pair the real spread is close to it.
        let random = squares[0] / rounds as f64;
        assert!(random > 0.5, "the bound is much wider than it needs to be: {random}");
    }

    /// Run `work(0..n)` on all cores and collect the results in order.
    fn spread<T: Send>(n: u64, work: impl Fn(u64) -> T + Sync) -> Vec<T> {
        let threads = std::thread::available_parallelism().map_or(4, |n| n.get()) as u64;
        let mut all: Vec<(u64, T)> = std::thread::scope(|s| {
            let handles: Vec<_> = (0..threads)
                .map(|t| {
                    let work = &work;
                    s.spawn(move || {
                        (t..n)
                            .step_by(threads as usize)
                            .map(|i| (i, work(i)))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            handles.into_iter().flat_map(|h| h.join().unwrap()).collect()
        });
        all.sort_by_key(|(i, _)| *i);
        all.into_iter().map(|(_, t)| t).collect()
    }

    /// The other half of the slack, on its own: for a row that its code
    /// describes perfectly, the only error is the rounding of the query, and
    /// that too may pass the bound at most a fraction `delta` of the time.
    /// (For ordinary rows it is hidden by the row's own, larger error.)
    #[test]
    fn rounding_the_query_is_covered_by_itself() {
        let dim = 64;
        let mut rng = Rng::from_seed(31);
        let f = frame(dim, 17, vec![0.0; dim]);
        // Rows the rotation turns into exactly ±1 in every coordinate.
        let signs: Vec<Vec<f32>> = (0..8)
            .map(|_| (0..dim).map(|_| if rng.next() & 1 == 1 { 1.0 } else { -1.0 }).collect())
            .collect();
        let rows: Vec<Vec<f32>> = signs
            .iter()
            .map(|s| {
                let column = |j: usize| (0..dim).map(|i| f.rotation.matrix[i * dim + j] * s[i]).sum();
                (0..dim).map(column).collect()
            })
            .collect();
        let chunk = f.encode(|i| rows.get(i).map(|r| &r[..]));
        assert!(chunk.rows[0].spread[..8].iter().all(|&s| s < 1e-2), "the code is the whole row");
        let (queries, tries) = (20, 500);
        for (delta, tight) in [(0.3f64, true), (0.05, false), (0.005, false)] {
            let (mut failures, mut error, mut square, mut predicted) = (0usize, 0f64, 0f64, 0f64);
            for _ in 0..queries {
                let q = gaussian(dim, &mut rng);
                for _ in 0..tries {
                    let query = SketchQuery::new(&f, &q, delta, &mut rng).unwrap();
                    let mut out = [BlockBounds::ZERO];
                    chunk.bound(0, [&query], [0.0], &mut out);
                    for (lane, x) in rows.iter().enumerate() {
                        let (estimate, upper, score) =
                            (out[0].estimate[lane], out[0].upper[lane], dot(&q, x));
                        failures += usize::from(upper < score);
                        error += f64::from(estimate - score);
                        square += f64::from(estimate - score).powi(2);
                        predicted += (f64::from(upper - estimate) / (-2.0 * delta.ln()).sqrt()).powi(2);
                    }
                }
            }
            let n = (queries * tries * rows.len()) as f64;
            let allowed = delta * n;
            assert!(failures as f64 <= allowed + 4.0 * allowed.sqrt(), "delta {delta}: {failures} of {n}");
            if tight {
                // Right on average, and with the spread the bound assumes, or
                // less: half to all of it.
                let deviation = (square / n).sqrt();
                assert!((error / n).abs() < 6.0 * deviation / n.sqrt(), "biased by {}", error / n);
                assert!(square < predicted && square > 0.2 * predicted, "{square} against {predicted}");
            }
        }
    }

    /// At the real setting, nothing may ever fail.
    #[test]
    fn at_the_real_setting_no_bound_is_ever_too_low() {
        let cases: Vec<(usize, u64)> = [(64usize, 12), (100, 8), (256, 6), (768, 2)]
            .iter()
            .flat_map(|&(dim, seeds)| (0..seeds).map(move |s| (dim, s)))
            .collect();
        let checked: usize = spread(cases.len() as u64, |case| {
            let (dim, seed) = cases[case as usize];
            let mut rng = Rng::from_seed(4000 + case);
            let mut near = |center: &[f32], size: f32| -> Vec<f32> {
                let g = gaussian(dim, &mut rng);
                g.iter().zip(center).map(|(v, c)| v * size + c).collect()
            };
            let center = near(&vec![0.0; dim], 0.7);
            let rows: Vec<Vec<f32>> = (0..256)
                .map(|i| near(&center, [1.0f32, 1e-3, 30.0, 1.0][i % 4]))
                .collect();
            let queries: Vec<Vec<f32>> = (0..25).map(|_| near(&center, 1.0)).collect();
            let f = frame(dim, seed, center);
            let mut checked = 0;
            for q in &queries {
                for (x, (_, upper)) in rows.iter().zip(bounds(&f, &rows, q, FAILURE, &mut rng)) {
                    assert!(upper >= dot(q, x), "dim={dim} seed={seed}");
                    checked += 1;
                }
            }
            checked
        })
        .into_iter()
        .sum();
        assert_eq!(checked, 28 * 256 * 25);
    }

    #[test]
    fn scales_from_tiny_to_huge_stay_bounded() {
        let dim = 128;
        let mut rng = Rng::from_seed(8);
        for size in [0.0f32, 1e-37, 1e-30, 1e-18, 1e-9, 1e6, 1e12, 1e13] {
            let f = frame(dim, 3, gaussian(dim, &mut rng).iter().map(|v| v * size * 0.3).collect());
            let rows: Vec<Vec<f32>> = (0..128)
                .map(|_| gaussian(dim, &mut rng).iter().map(|v| v * size).collect())
                .collect();
            for q_size in [0.0f32, 1e-30, 1e-9, 1.0, 1e12] {
                let q: Vec<f32> = gaussian(dim, &mut rng).iter().map(|v| v * q_size).collect();
                for (x, (_, upper)) in rows.iter().zip(bounds(&f, &rows, &q, FAILURE, &mut rng)) {
                    // A NaN bound keeps its row, so it is as good as infinite.
                    assert!(upper.is_nan() || upper >= dot(&q, x), "size={size:e} q={q_size:e}: {upper}");
                }
            }
        }
    }

    #[test]
    fn rows_without_a_code_are_always_kept() {
        let dim = 64;
        let f = frame(dim, 1, vec![0.5; dim]);
        let good = vec![0.5f32; dim]; // exactly the center: a zero residual
        let mut nan = good.clone();
        nan[1] = f32::NAN;
        let huge = vec![1e20f32; dim];
        let rows = [Some(&good), None, Some(&nan), Some(&huge)];
        let chunk = f.encode(|i| rows.get(i).copied().flatten().map(|r| &r[..]));
        let query = SketchQuery::new(&f, &vec![1.0; dim], FAILURE, &mut Rng::from_seed(1)).unwrap();
        let mut out = [BlockBounds::ZERO];
        let [keep] = chunk.bound(0, [&query], [1e30], &mut out);
        assert_eq!(keep & 0b1111, 0b1110, "only the coded row can be ruled out");
        assert!((out[0].estimate[0] - 32.0).abs() < 1e-3, "a row at the center is known exactly");
        for q in [vec![f32::NAN; dim], vec![1e20; dim]] {
            assert!(SketchQuery::new(&f, &q, FAILURE, &mut Rng::from_seed(1)).is_none());
        }
    }

    /// Several queries at once give each the bounds it gets alone.
    #[test]
    fn queries_bounded_together_match_queries_bounded_alone() {
        let dim = 128;
        let mut rng = Rng::from_seed(12);
        let f = frame(dim, 7, vec![0.1; dim]);
        let rows: Vec<Vec<f32>> = (0..CHUNK_ROWS).map(|_| gaussian(dim, &mut rng)).collect();
        let chunk = f.encode(|i| Some(&rows[i][..]));
        assert!(chunk.bytes() >= CHUNK_ROWS * (dim / 8 + 12));
        let q: Vec<SketchQuery> = (0..4)
            .map(|_| SketchQuery::new(&f, &gaussian(dim, &mut rng), 1e-6, &mut rng).unwrap())
            .collect();
        let floors = [0.0, 5.0, -3.0, 20.0];
        for b in [0, 1, CHUNK_BLOCKS - 1] {
            let mut all = [BlockBounds::ZERO; 4];
            let keep = chunk.bound(b, [&q[0], &q[1], &q[2], &q[3]], floors, &mut all);
            for m in 0..4 {
                let mut one = [BlockBounds::ZERO];
                let [alone] = chunk.bound(b, [&q[m]], [floors[m]], &mut one);
                assert_eq!(alone, keep[m]);
                assert_eq!(one[0].upper, all[m].upper);
                assert_eq!(one[0].estimate, all[m].estimate);
                for (lane, &upper) in one[0].upper.iter().enumerate() {
                    assert_eq!(alone >> lane & 1 == 1, upper >= floors[m]);
                }
            }
        }
    }
}
