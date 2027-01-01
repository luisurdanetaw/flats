//! SIMD kernel microbench. Raw timing harness — no `criterion` dep
//! (CLAUDE.md §2, §11). Run with:
//!
//! ```sh
//! cargo bench --bench simd
//! ```
//!
//! Reports ns/call and effective GB/s (bytes read = 2 * dim * 4) per kernel.
//! The CI gate for Milestone 1 is "AVX2 ≥ 4× scalar @ dim=768" — eyeball it
//! in the printed numbers; auto-checking lives outside this harness.

use std::hint::black_box;
use std::time::{Duration, Instant};

use flats::simd::scalar;

const TARGET: Duration = Duration::from_millis(250);
const DIMS: &[usize] = &[128, 768, 1536, 4096];

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(1))
    }
    fn next_f32(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (self.0 >> 40) as u32 & 0x00FF_FFFF;
        let mag = (bits as f32) / ((1u32 << 24) as f32);
        let sign = if (self.0 >> 63) & 1 == 1 { -1.0 } else { 1.0 };
        sign * mag
    }
    fn vec(&mut self, n: usize) -> Vec<f32> {
        (0..n).map(|_| self.next_f32()).collect()
    }
}

fn run<F: Fn(&[f32], &[f32]) -> f32>(name: &str, dim: usize, a: &[f32], b: &[f32], f: F) -> f64 {
    // Pilot timing: double `iters` until we cross TARGET. The last pass is
    // the one we report — earlier passes serve as warmup.
    let mut iters: u64 = 1024;
    loop {
        let start = Instant::now();
        let mut sink = 0.0f32;
        for _ in 0..iters {
            // black_box on inputs prevents the compiler from hoisting the
            // dot product out of the loop.
            let r = f(black_box(a), black_box(b));
            sink += black_box(r);
        }
        let elapsed = start.elapsed();
        black_box(sink);

        if elapsed >= TARGET || iters >= 1_000_000_000 {
            let ns_per = elapsed.as_nanos() as f64 / iters as f64;
            let bytes_per_call = 8.0 * dim as f64;
            let gbps = bytes_per_call / ns_per; // bytes/ns == GB/s
            println!(
                "  {:<14} dim={:<5} {:>10.2} ns/call  {:>7.2} GB/s  ({} iters, {:.2?})",
                name, dim, ns_per, gbps, iters, elapsed
            );
            return ns_per;
        }
        iters = iters.saturating_mul(4);
    }
}

/// 1-bit codes: one block of 64 rows, for one query and for four at once.
fn sign_sums() {
    println!("1-bit codes, ns per row and query (one query | four together):");
    let mut rng = Rng::new(3);
    for dim in [128usize, 768, 1536] {
        let codes: Vec<u8> = (0..8 * dim)
            .map(|_| (rng.next_f32() * 127.0) as i8 as u8)
            .collect();
        let table: Vec<u8> = (0..4 * dim)
            .map(|_| (rng.next_f32().abs() * 60.0) as u8)
            .collect();
        let time = |f: &mut dyn FnMut()| {
            let start = Instant::now();
            let mut n = 0u32;
            while start.elapsed() < TARGET {
                (0..256).for_each(|_| f());
                n += 256;
            }
            start.elapsed().as_nanos() as f64 / f64::from(n) / 64.0
        };
        let mut out = [[0u16; 64]; 4];
        let one = time(&mut || {
            let t = [black_box(&table[..])];
            flats::simd::sign_sums(
                black_box(&codes),
                t,
                black_box(out.first_chunk_mut::<1>().expect("4 >= 1")),
            )
        });
        let four = time(&mut || {
            flats::simd::sign_sums(
                black_box(&codes),
                [black_box(&table[..]); 4],
                black_box(&mut out),
            )
        });
        println!("  dim={dim:<5} {one:>6.2} | {:>6.2}", four / 4.0);
    }
    let column = |rng: &mut Rng| std::array::from_fn(|_| rng.next_f32());
    let rows = flats::simd::BoundRows {
        scale: column(&mut rng),
        spread: column(&mut rng),
        offset: column(&mut rng),
    };
    let q = flats::simd::BoundQuery {
        base: 0.1,
        step: 0.01,
        origin: -3.0,
        spread: 0.3,
        rounding: 0.01,
        fixed: 1e-5,
    };
    let (sums, mut estimate, mut upper) = ([300u16; 64], [0f32; 64], [0f32; 64]);
    let start = Instant::now();
    let mut n = 0u32;
    while start.elapsed() < TARGET {
        for _ in 0..256 {
            black_box(flats::simd::bound_rows(
                black_box(&sums),
                black_box(&rows),
                &q,
                black_box(0.5),
                &mut estimate,
                &mut upper,
            ));
        }
        n += 256;
    }
    let ns = start.elapsed().as_nanos() as f64 / f64::from(n) / 64.0;
    println!("  bounds from the sums: {ns:.2} ns per row");
}

fn main() {
    sign_sums();
    println!(
        "flats SIMD bench — selected kernel: {:?}",
        flats::simd::selected_kernel()
    );
    println!();

    for &dim in DIMS {
        let mut rng_a = Rng::new(0xA5A5_A5A5);
        let mut rng_b = Rng::new(0x5A5A_5A5A);
        let a = rng_a.vec(dim);
        let b = rng_b.vec(dim);

        println!("dim = {dim}");
        let scalar_ns = run("scalar", dim, &a, &b, scalar::dot);
        let relaxed_ns = run("scalar_relaxed", dim, &a, &b, scalar::dot_relaxed); // ← ADD
        println!(
            "    speedup: scalar_relaxed/scalar = {:.2}x",
            scalar_ns / relaxed_ns
        ); // ← ADD

        #[cfg(target_arch = "x86_64")]
        {
            if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
                // SAFETY: features confirmed above.
                let simd_ns = run("avx2+fma", dim, &a, &b, |a, b| unsafe {
                    flats::simd::avx2::dot(a, b)
                });
                println!("    speedup: avx2/scalar = {:.2}x", scalar_ns / simd_ns);
                println!(
                    "    speedup: avx2/scalar_relaxed = {:.2}x",
                    relaxed_ns / simd_ns
                ); // ← ADD
            } else {
                println!("    avx2+fma: not available on this host");
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            if std::arch::is_aarch64_feature_detected!("neon") {
                // SAFETY: neon confirmed above (and baseline on aarch64).
                let simd_ns = run("neon", dim, &a, &b, |a, b| unsafe {
                    flats::simd::neon::dot(a, b)
                });
                println!("    speedup: neon/scalar = {:.2}x", scalar_ns / simd_ns);
            } else {
                println!("    neon: not available on this host");
            }
        }

        // Dispatched path — first call warms the cache; the bench loop then
        // measures the hot path including the atomic load + match.
        let _warm = flats::dot(&a, &b);
        black_box(_warm);
        run("dispatch", dim, &a, &b, flats::dot);
        println!();
    }
}
