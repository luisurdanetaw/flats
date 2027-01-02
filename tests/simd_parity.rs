//! Bit-exact parity tests — CLAUDE.md §8.3 and §12 (Milestone 1).
//!
//! Each enabled SIMD path must produce the exact same `f32` bit pattern as
//! [`scalar::dot`] across the listed dims. If a path drifts, the SIMD code
//! is wrong — *fix it, don't relax the test*.

use flats::simd::scalar;

/// Dimensions from CLAUDE.md §12 — cover pure-tail (1, 7), exact-multiple
/// (8, 16, 32, 128, 768, 1536), and one-past-boundary (9, 15, 31, 127).
const DIMS: &[usize] = &[1, 7, 8, 9, 15, 16, 31, 32, 127, 128, 768, 1536];

/// Deterministic PRNG so failures reproduce. SplitMix64-style; no deps.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1))
    }
    fn next_f32(&mut self) -> f32 {
        // Linear congruential step → upper 24 bits → [-1, 1).
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (self.0 >> 40) as u32 & 0x00FF_FFFF; // 24-bit mantissa magnitude
        let mag = (bits as f32) / ((1u32 << 24) as f32); // [0, 1)
        let sign = if (self.0 >> 63) & 1 == 1 { -1.0 } else { 1.0 };
        sign * mag
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

fn assert_bit_exact(label: &str, dim: usize, seed: u64, expected: f32, got: f32) {
    assert_eq!(
        expected.to_bits(),
        got.to_bits(),
        "{label}: dim={dim} seed={seed} scalar={expected:?} ({:#010x}) other={got:?} ({:#010x})",
        expected.to_bits(),
        got.to_bits()
    );
}

#[test]
#[cfg(target_arch = "x86_64")]
fn avx2_parity_matches_scalar() {
    use flats::simd::avx2;

    if !is_x86_feature_detected!("avx2") || !is_x86_feature_detected!("fma") {
        eprintln!("avx2/fma not available on this host; skipping");
        return;
    }
    for &dim in DIMS {
        for seed in 0..8u64 {
            let mut rng = Rng::new(seed * 0x1234_5678 + dim as u64);
            let a = rng.vec(dim);
            let b = rng.vec(dim);
            let r_ref = scalar::dot(&a, &b);
            // SAFETY: AVX2 + FMA confirmed by `is_x86_feature_detected!` above.
            let r_simd = unsafe { avx2::dot(&a, &b) };
            assert_bit_exact("avx2", dim, seed, r_ref, r_simd);
        }
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn neon_parity_matches_scalar() {
    use flats::simd::neon;

    if !std::arch::is_aarch64_feature_detected!("neon") {
        eprintln!("neon not available on this host; skipping");
        return;
    }
    for &dim in DIMS {
        for seed in 0..8u64 {
            let mut rng = Rng::new(seed * 0x1234_5678 + dim as u64);
            let a = rng.vec(dim);
            let b = rng.vec(dim);
            let r_ref = scalar::dot(&a, &b);
            // SAFETY: NEON confirmed by `is_aarch64_feature_detected!` above
            // (and is in the baseline aarch64 ABI anyway).
            let r_simd = unsafe { neon::dot(&a, &b) };
            assert_bit_exact("neon", dim, seed, r_ref, r_simd);
        }
    }
}

#[test]
fn dispatcher_matches_scalar() {
    for &dim in DIMS {
        for seed in 0..8u64 {
            let mut rng = Rng::new(seed.wrapping_add(0xDEAD_BEEF) ^ dim as u64);
            let a = rng.vec(dim);
            let b = rng.vec(dim);
            let r_ref = scalar::dot(&a, &b);
            let r_disp = flats::dot(&a, &b);
            assert_bit_exact("dispatch", dim, seed, r_ref, r_disp);
        }
    }
}

#[test]
fn scalar_against_textbook_for_tiny_inputs() {
    // Sanity: with small integer-valued inputs we know the exact answer.
    let a = [1.0f32, 2.0, 3.0, 4.0];
    let b = [10.0f32, 20.0, 30.0, 40.0];
    // 10 + 40 + 90 + 160 = 300
    assert_eq!(scalar::dot(&a, &b), 300.0);
    assert_eq!(flats::dot(&a, &b), 300.0);
}

// ---------------------------------------------------------------------------
// 4-bit codes × i8 query (`dot_q4`). Integer arithmetic, so "parity" is plain
// equality — every path must return the exact same i32 as `scalar::dot_q4`,
// over the FULL input domain (any byte, any i8 including -128).
// ---------------------------------------------------------------------------

/// Whole blocks only (the kernels' contract): 1, 2, 6 (768 dims), 12 (1536),
/// and a long run that exercises accumulator range.
const Q4_BLOCKS: &[usize] = &[1, 2, 3, 6, 12, 64];

fn q4_inputs(blocks: usize, seed: u64) -> (Vec<u8>, Vec<i8>) {
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut byte = || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 32) as u8
    };
    let codes = (0..blocks * scalar::Q4_BLOCK_BYTES)
        .map(|_| byte())
        .collect();
    let query = (0..blocks * scalar::Q4_BLOCK_DIMS)
        .map(|_| byte() as i8)
        .collect();
    (codes, query)
}

/// The corner every unsigned×signed kernel can get wrong: all nibbles 15
/// against -128 / 127 (saturation in `maddubs`-style instructions).
fn q4_extremes(blocks: usize) -> Vec<(Vec<u8>, Vec<i8>)> {
    let n = blocks * scalar::Q4_BLOCK_BYTES;
    let d = blocks * scalar::Q4_BLOCK_DIMS;
    vec![
        (vec![0xFF; n], vec![-128; d]),
        (vec![0xFF; n], vec![127; d]),
        (vec![0x0F; n], vec![-128; d]),
        (vec![0xF0; n], vec![127; d]),
        (vec![0x00; n], vec![-1; d]),
    ]
}

fn q4_cases() -> Vec<(usize, Vec<u8>, Vec<i8>)> {
    let mut out = Vec::new();
    for &blocks in Q4_BLOCKS {
        for seed in 0..8u64 {
            let (c, q) = q4_inputs(blocks, seed * 7919 + blocks as u64);
            out.push((blocks, c, q));
        }
        for (c, q) in q4_extremes(blocks) {
            out.push((blocks, c, q));
        }
    }
    out
}

#[test]
fn q4_scalar_matches_an_unpacked_reference() {
    // Pins the LAYOUT, not just self-consistency: unpack by the documented
    // rule and take a plain dot product.
    for (blocks, codes, query) in q4_cases() {
        let mut want = 0i64;
        for b in 0..blocks {
            for j in 0..scalar::Q4_BLOCK_BYTES {
                let byte = codes[b * 64 + j];
                want += i64::from(byte & 0x0F) * i64::from(query[b * 128 + j]);
                want += i64::from(byte >> 4) * i64::from(query[b * 128 + 64 + j]);
            }
        }
        assert_eq!(
            i64::from(scalar::dot_q4(&codes, &query)),
            want,
            "blocks={blocks}"
        );
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn q4_avx2_matches_scalar() {
    use flats::simd::avx2;
    if !is_x86_feature_detected!("avx2") {
        eprintln!("avx2 not available on this host; skipping");
        return;
    }
    for (blocks, codes, query) in q4_cases() {
        // SAFETY: AVX2 confirmed by `is_x86_feature_detected!` above.
        let got = unsafe { avx2::dot_q4(&codes, &query) };
        assert_eq!(got, scalar::dot_q4(&codes, &query), "avx2 blocks={blocks}");
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn q4_avx512_matches_scalar() {
    use flats::simd::avx512;
    if !avx512::q4_supported() {
        eprintln!("avx512f/bw/vnni not available on this host; skipping");
        return;
    }
    for (blocks, codes, query) in q4_cases() {
        // SAFETY: `q4_supported` confirmed avx512f, avx512bw and avx512vnni.
        let got = unsafe { avx512::dot_q4(&codes, &query) };
        assert_eq!(
            got,
            scalar::dot_q4(&codes, &query),
            "avx512 blocks={blocks}"
        );
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn q4_neon_matches_scalar() {
    use flats::simd::neon;
    if !std::arch::is_aarch64_feature_detected!("neon") {
        eprintln!("neon not available on this host; skipping");
        return;
    }
    for (blocks, codes, query) in q4_cases() {
        // SAFETY: NEON confirmed above (and baseline on aarch64).
        let got = unsafe { neon::dot_q4(&codes, &query) };
        assert_eq!(got, scalar::dot_q4(&codes, &query), "neon blocks={blocks}");
    }
}

#[test]
fn q4_dispatcher_matches_scalar() {
    for (blocks, codes, query) in q4_cases() {
        assert_eq!(
            flats::simd::dot_q4(&codes, &query),
            scalar::dot_q4(&codes, &query),
            "dispatch blocks={blocks}"
        );
    }
}

// ---------------------------------------------------------------------------
// 1-bit codes (`sign_sums`, `bound_rows`, `mat_vec`). Every path must return
// the same bits as the scalar one.
// ---------------------------------------------------------------------------

use scalar::{BoundQuery, BoundRows, SIGN_MAX_DIMS, SIGN_MAX_ENTRY, SIGN_ROWS};

const SIGN_TEST_DIMS: &[usize] = &[0, 16, 32, 48, 128, 768, 1536, SIGN_MAX_DIMS];

struct Bytes(u64);
impl Bytes {
    fn word(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn unit(&mut self) -> f32 {
        (self.word() >> 40) as f32 / (1u64 << 24) as f32 - 0.5
    }
}

/// Codes and four tables: random, and the corners (all codes selecting the
/// largest entry everywhere, which is where a narrow sum would overflow).
fn sign_cases() -> Vec<(usize, Vec<u8>, Vec<Vec<u8>>)> {
    let mut out = Vec::new();
    for &dims in SIGN_TEST_DIMS {
        let mut r = Bytes(0x9E37_79B9 + dims as u64);
        for _ in 0..4 {
            let codes = (0..8 * dims).map(|_| (r.word() >> 32) as u8).collect();
            let mut table = || {
                (0..4 * dims)
                    .map(|_| (r.word() >> 32) as u8 % (SIGN_MAX_ENTRY + 1))
                    .collect::<Vec<u8>>()
            };
            let tables = vec![table(), table(), table(), table()];
            out.push((dims, codes, tables));
        }
        for byte in [0x00, 0xFF, 0x0F, 0xF0] {
            let full = vec![SIGN_MAX_ENTRY; 4 * dims];
            out.push((
                dims,
                vec![byte; 8 * dims],
                vec![full.clone(), vec![0; 4 * dims], full.clone(), full],
            ));
        }
    }
    out
}

type Sums<const M: usize> = [[u16; SIGN_ROWS]; M];

/// `kernel` against the scalar one, for one, two and four queries at once.
fn check_sign_sums(
    one: impl Fn(&[u8], [&[u8]; 1], &mut Sums<1>),
    two: impl Fn(&[u8], [&[u8]; 2], &mut Sums<2>),
    four: impl Fn(&[u8], [&[u8]; 4], &mut Sums<4>),
) {
    for (dims, codes, t) in sign_cases() {
        let mut want = [[1u16; SIGN_ROWS]; 4];
        scalar::sign_sums(&codes, [&t[0][..], &t[1], &t[2], &t[3]], &mut want);
        // Start from garbage: a kernel must overwrite, not accumulate.
        let mut got = [[7u16; SIGN_ROWS]; 4];
        four(&codes, [&t[0], &t[1], &t[2], &t[3]], &mut got);
        assert_eq!(got, want, "four queries, dims={dims}");
        let mut got = [[7u16; SIGN_ROWS]; 2];
        two(&codes, [&t[2], &t[1]], &mut got);
        assert_eq!(got, [want[2], want[1]], "two queries, dims={dims}");
        let mut got = [[7u16; SIGN_ROWS]; 1];
        one(&codes, [&t[3]], &mut got);
        assert_eq!(got[0], want[3], "one query, dims={dims}");
    }
}

#[test]
fn sign_scalar_matches_an_unpacked_reference() {
    // Pins the LAYOUT: read each row's bits one dimension at a time.
    for (dims, codes, t) in sign_cases() {
        let mut got = [[0u16; SIGN_ROWS]; 1];
        scalar::sign_sums(&codes, [&t[0][..]], &mut got);
        for (row, &got) in got[0].iter().enumerate() {
            let bit = |dim: usize| codes[dim / 8 * SIGN_ROWS + row] >> (dim % 8) & 1;
            let want: u32 = (0..dims / 4)
                .map(|g| {
                    let nibble = (0..4).map(|j| bit(4 * g + j) << j).sum::<u8>();
                    u32::from(t[0][16 * g + usize::from(nibble)])
                })
                .sum();
            assert_eq!(u32::from(got), want, "dims={dims} row={row}");
        }
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn sign_avx2_matches_scalar() {
    use flats::simd::avx2::sign_sums;
    if !is_x86_feature_detected!("avx2") {
        eprintln!("avx2 not available on this host; skipping");
        return;
    }
    // SAFETY: AVX2 confirmed above.
    check_sign_sums(
        |c, t, o| unsafe { sign_sums(c, t, o) },
        |c, t, o| unsafe { sign_sums(c, t, o) },
        |c, t, o| unsafe { sign_sums(c, t, o) },
    );
}

#[test]
#[cfg(target_arch = "x86_64")]
fn sign_avx512_matches_scalar() {
    use flats::simd::avx512::{sign_sums, sign_supported};
    if !sign_supported() {
        eprintln!("avx512bw not available on this host; skipping");
        return;
    }
    // SAFETY: the features are confirmed by `sign_supported` above.
    check_sign_sums(
        |c, t, o| unsafe { sign_sums(c, t, o) },
        |c, t, o| unsafe { sign_sums(c, t, o) },
        |c, t, o| unsafe { sign_sums(c, t, o) },
    );
}

#[test]
#[cfg(target_arch = "aarch64")]
fn sign_neon_matches_scalar() {
    use flats::simd::neon::sign_sums;
    if !std::arch::is_aarch64_feature_detected!("neon") {
        eprintln!("neon not available on this host; skipping");
        return;
    }
    // SAFETY: NEON confirmed above.
    check_sign_sums(
        |c, t, o| unsafe { sign_sums(c, t, o) },
        |c, t, o| unsafe { sign_sums(c, t, o) },
        |c, t, o| unsafe { sign_sums(c, t, o) },
    );
}

#[test]
fn sign_dispatcher_matches_scalar() {
    check_sign_sums(
        flats::simd::sign_sums,
        flats::simd::sign_sums,
        flats::simd::sign_sums,
    );
}

#[test]
fn sign_sums_refuses_a_bad_shape() {
    let refused = |codes: usize, table: usize| {
        std::panic::catch_unwind(|| {
            flats::simd::sign_sums(
                &vec![0; codes],
                [&vec![0u8; table][..]],
                &mut [[0; SIGN_ROWS]; 1],
            )
        })
        .is_err()
    };
    assert!(!refused(128, 64));
    assert!(refused(64, 32), "half a step");
    assert!(refused(128, 63), "short table");
    assert!(refused(128, 128), "long table");
    assert!(
        refused(8 * SIGN_MAX_DIMS + 128, 4 * SIGN_MAX_DIMS + 64),
        "too wide"
    );
}

/// Every build of `bound_rows` and `mat_vec` gives the same bits.
#[test]
fn bound_rows_and_mat_vec_are_the_same_bits_everywhere() {
    let mut r = Bytes(77);
    for round in 0..200 {
        let size = [1.0f32, 1e-20, 1e18, 1e30][round % 4];
        let mut column = || -> [f32; SIGN_ROWS] { std::array::from_fn(|_| r.unit() * size) };
        let mut rows = BoundRows {
            scale: column(),
            spread: column(),
            offset: column(),
        };
        if round % 5 == 0 {
            rows.spread[3] = f32::INFINITY;
            rows.scale[9] = f32::NAN;
            (rows.offset[11], rows.spread[11]) = (f32::NEG_INFINITY, f32::INFINITY);
        }
        let sums: [u16; SIGN_ROWS] = std::array::from_fn(|_| r.word() as u16);
        let q = BoundQuery {
            base: r.unit(),
            step: r.unit(),
            origin: r.unit(),
            spread: r.unit(),
            rounding: r.unit(),
            fixed: 1e-6,
        };
        let floor = r.unit() * size;
        let run = |f: &dyn Fn(&mut [f32; SIGN_ROWS], &mut [f32; SIGN_ROWS]) -> u64| {
            let (mut e, mut u) = ([0f32; SIGN_ROWS], [0f32; SIGN_ROWS]);
            let keep = f(&mut e, &mut u);
            // NaN payloads may differ; being NaN may not.
            let bits =
                |v: [f32; SIGN_ROWS]| v.map(|x| if x.is_nan() { u32::MAX } else { x.to_bits() });
            (keep, bits(e), bits(u))
        };
        let want = run(&|e, u| scalar::bound_rows(&sums, &rows, &q, floor, e, u));
        assert_eq!(
            run(&|e, u| flats::simd::bound_rows(&sums, &rows, &q, floor, e, u)),
            want
        );
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 confirmed above.
            let avx2 = |e: &mut _, u: &mut _| unsafe {
                flats::simd::avx2::bound_rows(&sums, &rows, &q, floor, e, u)
            };
            assert_eq!(run(&avx2), want);
        }
        for (i, &u) in want.2.iter().enumerate() {
            let below = u != u32::MAX && f32::from_bits(u) < floor;
            assert_eq!(
                want.0 >> i & 1 == 0,
                below,
                "row {i} must be dropped only if below the floor"
            );
        }

        let (d, n) = ([1usize, 16, 63, 64, 65, 200, 768][round % 7], 1 + round % 9);
        let matrix: Vec<f32> = (0..d * n).map(|_| r.unit()).collect();
        let v: Vec<f32> = (0..d).map(|_| r.unit()).collect();
        let (mut want, mut got) = (vec![1f32; n], vec![2f32; n]);
        scalar::mat_vec(&matrix, &v, &mut want);
        flats::simd::mat_vec(&matrix, &v, &mut got);
        assert_eq!(
            got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
            want.iter().map(|x| x.to_bits()).collect::<Vec<_>>()
        );
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") {
            use flats::simd::avx2;
            // SAFETY: AVX2 confirmed above.
            unsafe { avx2::mat_vec(&matrix, &v, &mut got) };
            assert_eq!(got, want);
        }
        let (mut left, mut right) = (v.clone(), v.clone());
        scalar::sub_rows(&matrix, &want, &mut left);
        flats::simd::sub_rows(&matrix, &want, &mut right);
        assert_eq!(left, right);
        // Within the documented error of the exact product.
        for (row, &got) in matrix.chunks_exact(d).zip(&want) {
            let exact: f64 = row
                .iter()
                .zip(&v)
                .map(|(&a, &b)| f64::from(a) * f64::from(b))
                .sum();
            let norm = |x: &[f32]| x.iter().map(|&a| f64::from(a).powi(2)).sum::<f64>().sqrt();
            let allowed = (d as f64 / 64.0 + 8.0) * f64::from(f32::EPSILON) * norm(row) * norm(&v);
            assert!((f64::from(got) - exact).abs() <= allowed + 1e-37, "d={d}");
        }
    }
}
