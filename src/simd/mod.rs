//! Dot-product kernels with cached runtime dispatch.
//!
//! The public entry point [`dot`] auto-selects the fastest implementation
//! available on the host CPU on first call and caches the choice in an
//! `AtomicU8` (CLAUDE.md §8.2). No build-time feature flags: one binary
//! runs on every supported CPU.
//!
//! ## Bit-exact correctness
//!
//! All SIMD paths must agree with [`scalar::dot`] bit-for-bit (CLAUDE.md §8.3).
//! That is achieved by:
//!
//! 1. Every kernel processes the input in 8-element chunks and keeps 8
//!    parallel lane accumulators, regardless of native register width.
//! 2. Every kernel reduces by spilling the 8 lanes to a scratch array and
//!    summing them with a sequential left-fold (`tmp[0] + tmp[1] + … + tmp[7]`).
//! 3. Every kernel uses single-rounding FMA: [`f32::mul_add`] in scalar,
//!    `_mm256_fmadd_ps` on x86_64, `vfmaq_f32` on aarch64.
//! 4. The scalar tail is identical across kernels.
//!
//! ## 4-bit codes
//!
//! [`dot_q4`] scores packed 4-bit codes against an `i8` query for the
//! quantized first pass of a search (see `index::quant`). It is integer
//! arithmetic with no possible overflow, so every path returns the SAME `i32`
//! — parity is plain equality. It has its own dispatch, because its best path
//! (AVX-512 VNNI) needs features the `f32` kernels do not.
//!
//! ## 1-bit codes
//!
//! [`sign_sums`] adds up table lookups for 64 rows of 1-bit codes, for one or
//! several queries at once; also integers, also plain equality. [`bound_rows`]
//! turns the sums into score bounds and [`mat_vec`] rotates a vector: both are
//! ordinary Rust loops compiled once per instruction set, with no fused
//! operations, so their results are the same bits everywhere too. See
//! `index::sketch` for what they are for.

use core::sync::atomic::{AtomicU8, Ordering};

pub mod scalar;

#[cfg(target_arch = "x86_64")]
pub mod avx2;

#[cfg(target_arch = "x86_64")]
pub mod avx512;

#[cfg(target_arch = "aarch64")]
pub mod neon;

const KIND_UNINIT: u8 = 0;
const KIND_SCALAR: u8 = 1;
#[cfg(target_arch = "x86_64")]
const KIND_AVX2: u8 = 2;
#[cfg(target_arch = "aarch64")]
const KIND_NEON: u8 = 3;

static KIND: AtomicU8 = AtomicU8::new(KIND_UNINIT);

fn detect() -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return KIND_AVX2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return KIND_NEON;
        }
    }
    KIND_SCALAR
}

fn cached_kind() -> u8 {
    let v = KIND.load(Ordering::Relaxed);
    if v != KIND_UNINIT {
        return v;
    }
    // A benign race here is fine: every thread computes the same answer and
    // the store is idempotent. `Relaxed` is sufficient since the byte carries
    // no other data.
    let d = detect();
    KIND.store(d, Ordering::Relaxed);
    d
}

/// Dot product of two `f32` slices.
///
/// Selects the fastest available kernel on first call and caches the choice.
/// Panics if the slices have different lengths.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len(), "dot: length mismatch");
    match cached_kind() {
        #[cfg(target_arch = "x86_64")]
        KIND_AVX2 => {
            // SAFETY: `cached_kind` only returns `KIND_AVX2` after
            // `is_x86_feature_detected!` confirmed both `avx2` and `fma`.
            unsafe { avx2::dot(a, b) }
        }
        #[cfg(target_arch = "aarch64")]
        KIND_NEON => {
            // SAFETY: `cached_kind` only returns `KIND_NEON` after
            // `is_aarch64_feature_detected!` confirmed `neon`.
            unsafe { neon::dot(a, b) }
        }
        _ => scalar::dot(a, b),
    }
}

/// Identifier of the kernel that the dispatcher will use on this host.
///
/// Resolves and caches the choice on first call. Useful for tests, benches,
/// and diagnostics.
pub fn selected_kernel() -> Kernel {
    match cached_kind() {
        #[cfg(target_arch = "x86_64")]
        KIND_AVX2 => Kernel::Avx2Fma,
        #[cfg(target_arch = "aarch64")]
        KIND_NEON => Kernel::Neon,
        _ => Kernel::Scalar,
    }
}

/// The kernel selected by the runtime dispatcher.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kernel {
    /// Portable scalar reference (also the bit-exact oracle).
    Scalar,
    /// x86_64 AVX2 + FMA path.
    Avx2Fma,
    /// aarch64 NEON path.
    Neon,
}

pub use scalar::{Q4_BLOCK_BYTES, Q4_BLOCK_DIMS};

const Q4_UNINIT: u8 = 0;
const Q4_SCALAR: u8 = 1;
#[cfg(target_arch = "x86_64")]
const Q4_AVX2: u8 = 2;
#[cfg(target_arch = "x86_64")]
const Q4_AVX512: u8 = 3;
#[cfg(target_arch = "aarch64")]
const Q4_NEON: u8 = 4;

static Q4_KIND: AtomicU8 = AtomicU8::new(Q4_UNINIT);

fn detect_q4() -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512::q4_supported() {
            return Q4_AVX512;
        }
        if is_x86_feature_detected!("avx2") {
            return Q4_AVX2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return Q4_NEON;
        }
    }
    Q4_SCALAR
}

fn cached_q4_kind() -> u8 {
    let v = Q4_KIND.load(Ordering::Relaxed);
    if v != Q4_UNINIT {
        return v;
    }
    // Same benign race as `cached_kind`: every thread detects the same answer.
    let d = detect_q4();
    Q4_KIND.store(d, Ordering::Relaxed);
    d
}

/// Dot product of packed 4-bit codes with an `i8` query.
///
/// Layout and exactness contract: [`scalar::dot_q4`]. Selects the fastest
/// kernel on first call and caches the choice. Panics unless `query.len() ==
/// 2 * codes.len()` and both are whole blocks.
pub fn dot_q4(codes: &[u8], query: &[i8]) -> i32 {
    match cached_q4_kind() {
        #[cfg(target_arch = "x86_64")]
        Q4_AVX512 => {
            // SAFETY: `cached_q4_kind` returns `Q4_AVX512` only after
            // `avx512::q4_supported` confirmed avx512f, avx512bw and avx512vnni.
            unsafe { avx512::dot_q4(codes, query) }
        }
        #[cfg(target_arch = "x86_64")]
        Q4_AVX2 => {
            // SAFETY: `cached_q4_kind` returns `Q4_AVX2` only after
            // `is_x86_feature_detected!("avx2")`.
            unsafe { avx2::dot_q4(codes, query) }
        }
        #[cfg(target_arch = "aarch64")]
        Q4_NEON => {
            // SAFETY: `cached_q4_kind` returns `Q4_NEON` only after
            // `is_aarch64_feature_detected!("neon")`.
            unsafe { neon::dot_q4(codes, query) }
        }
        _ => scalar::dot_q4(codes, query),
    }
}

/// The kernel [`dot_q4`] dispatches to on this host (resolved on first call).
pub fn selected_q4_kernel() -> Q4Kernel {
    match cached_q4_kind() {
        #[cfg(target_arch = "x86_64")]
        Q4_AVX512 => Q4Kernel::Avx512Vnni,
        #[cfg(target_arch = "x86_64")]
        Q4_AVX2 => Q4Kernel::Avx2,
        #[cfg(target_arch = "aarch64")]
        Q4_NEON => Q4Kernel::Neon,
        _ => Q4Kernel::Scalar,
    }
}

/// The kernel selected for [`dot_q4`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Q4Kernel {
    /// Portable scalar reference.
    Scalar,
    /// x86_64 AVX2 (`vpmaddubsw`).
    Avx2,
    /// x86_64 AVX-512 VNNI (`vpdpbusd`).
    Avx512Vnni,
    /// aarch64 NEON.
    Neon,
}

pub use scalar::{BoundQuery, BoundRows, SIGN_DIMS, SIGN_MAX_DIMS, SIGN_MAX_ENTRY, SIGN_ROWS};

const SIGN_UNINIT: u8 = 0;
const SIGN_SCALAR: u8 = 1;
#[cfg(target_arch = "x86_64")]
const SIGN_AVX2: u8 = 2;
#[cfg(target_arch = "x86_64")]
const SIGN_AVX512: u8 = 3;
#[cfg(target_arch = "aarch64")]
const SIGN_NEON: u8 = 4;

static SIGN_KIND: AtomicU8 = AtomicU8::new(SIGN_UNINIT);

fn detect_sign() -> u8 {
    #[cfg(target_arch = "x86_64")]
    {
        if avx512::sign_supported() {
            return SIGN_AVX512;
        }
        if is_x86_feature_detected!("avx2") {
            return SIGN_AVX2;
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return SIGN_NEON;
        }
    }
    SIGN_SCALAR
}

fn cached_sign_kind() -> u8 {
    let v = SIGN_KIND.load(Ordering::Relaxed);
    if v != SIGN_UNINIT {
        return v;
    }
    // Same benign race as `cached_kind`: every thread detects the same answer.
    let d = detect_sign();
    SIGN_KIND.store(d, Ordering::Relaxed);
    d
}

/// Table sums for 64 rows of 1-bit codes and `M` queries.
///
/// Layout and contract: [`scalar::sign_sums`]. Selects the fastest kernel on
/// first call and caches the choice.
#[inline]
pub fn sign_sums<const M: usize>(
    codes: &[u8],
    tables: [&[u8]; M],
    out: &mut [[u16; SIGN_ROWS]; M],
) {
    match cached_sign_kind() {
        #[cfg(target_arch = "x86_64")]
        SIGN_AVX512 => {
            // SAFETY: `cached_sign_kind` returns `SIGN_AVX512` only after
            // `avx512::sign_supported` confirmed avx512f and avx512bw.
            unsafe { avx512::sign_sums(codes, tables, out) }
        }
        #[cfg(target_arch = "x86_64")]
        SIGN_AVX2 => {
            // SAFETY: `cached_sign_kind` returns `SIGN_AVX2` only after
            // `is_x86_feature_detected!("avx2")`.
            unsafe { avx2::sign_sums(codes, tables, out) }
        }
        #[cfg(target_arch = "aarch64")]
        SIGN_NEON => {
            // SAFETY: `cached_sign_kind` returns `SIGN_NEON` only after
            // `is_aarch64_feature_detected!("neon")`.
            unsafe { neon::sign_sums(codes, tables, out) }
        }
        _ => scalar::sign_sums(codes, tables, out),
    }
}

/// Score bounds for 64 rows; see [`scalar::bound_rows`].
#[inline]
pub fn bound_rows(
    sums: &[u16; SIGN_ROWS],
    rows: &BoundRows,
    q: &BoundQuery,
    floor: f32,
    estimate: &mut [f32; SIGN_ROWS],
    upper: &mut [f32; SIGN_ROWS],
) -> u64 {
    match cached_sign_kind() {
        #[cfg(target_arch = "x86_64")]
        SIGN_AVX512 => {
            // SAFETY: as in `sign_sums`.
            unsafe { avx512::bound_rows(sums, rows, q, floor, estimate, upper) }
        }
        #[cfg(target_arch = "x86_64")]
        SIGN_AVX2 => {
            // SAFETY: as in `sign_sums`.
            unsafe { avx2::bound_rows(sums, rows, q, floor, estimate, upper) }
        }
        // NEON is part of the aarch64 baseline, so the plain build has it.
        _ => scalar::bound_rows(sums, rows, q, floor, estimate, upper),
    }
}

/// Matrix times vector; see [`scalar::mat_vec`].
pub fn mat_vec(matrix: &[f32], v: &[f32], out: &mut [f32]) {
    match cached_sign_kind() {
        #[cfg(target_arch = "x86_64")]
        SIGN_AVX512 => {
            // SAFETY: as in `sign_sums`.
            unsafe { avx512::mat_vec(matrix, v, out) }
        }
        #[cfg(target_arch = "x86_64")]
        SIGN_AVX2 => {
            // SAFETY: as in `sign_sums`.
            unsafe { avx2::mat_vec(matrix, v, out) }
        }
        _ => scalar::mat_vec(matrix, v, out),
    }
}

/// Subtract a weighted sum of a matrix's rows; see [`scalar::sub_rows`].
pub fn sub_rows(matrix: &[f32], weights: &[f32], v: &mut [f32]) {
    match cached_sign_kind() {
        #[cfg(target_arch = "x86_64")]
        SIGN_AVX512 => {
            // SAFETY: as in `sign_sums`.
            unsafe { avx512::sub_rows(matrix, weights, v) }
        }
        #[cfg(target_arch = "x86_64")]
        SIGN_AVX2 => {
            // SAFETY: as in `sign_sums`.
            unsafe { avx2::sub_rows(matrix, weights, v) }
        }
        _ => scalar::sub_rows(matrix, weights, v),
    }
}

/// Ask the CPU to start loading `data`, which is about to be read. Changes
/// speed only; does nothing where there is no such instruction on stable Rust.
#[inline(always)]
pub fn prefetch<T>(data: &[T]) {
    #[cfg(target_arch = "x86_64")]
    {
        use core::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
        let (start, len) = (data.as_ptr().cast::<i8>(), size_of_val(data));
        for at in (0..len).step_by(64) {
            // SAFETY: SSE is part of the x86_64 baseline, a prefetch never
            // faults, and the pointer stays inside `data`.
            unsafe { _mm_prefetch::<_MM_HINT_T0>(start.add(at)) };
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = data;
}
