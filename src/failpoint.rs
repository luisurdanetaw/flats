//! Fault injection for tests: named points in the durability paths that can
//! be made to fail on demand. Compiled only with the `failpoints` feature;
//! without it, every [`fail_point!`](crate::fail_point) expands to nothing.
//!
//! A failpoint returns an I/O error exactly where a real one could happen: a
//! full disk at a write, `EIO` at an fsync, a failed rename. Failing at a
//! point and then dropping the database without a clean close leaves the
//! files exactly as a crash at that point would, which is how
//! `tests/failpoints.rs` crashes the engine at every step of a checkpoint, a
//! commit, a compaction flip, a WAL truncation and a catalog write.
//!
//! What is armed is process-wide. Tests that arm one must not
//! run concurrently with each other.

use std::collections::BTreeMap;
use std::io;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering};

/// Every failpoint in the engine. A test can assert each one was reached.
pub const SITES: &[&str] = &[
    "wal.before_write",
    "wal.torn_write",
    "wal.before_fsync",
    "wal.after_fsync",
    "wal.truncate.before_rename",
    "checkpoint.before_flat_header",
    "checkpoint.before_metadata",
    "checkpoint.before_tuples",
    "checkpoint.before_catalog",
    "snapshot.before_rename",
    "catalog.before_write",
    "compact.before_flip",
    "compact.between_renames",
    "index.create.before_header",
];

/// Points inside the cleanup after another failure, or ones only some systems
/// have: a sweep that fails one thing at a time can't reach them.
pub const CLEANUP_SITES: &[&str] = &[
    "wal.roll_back",
    "compact.sync_set_aside",
    "compact.put_back",
    "compact.commit",
    "compact.sync_commit",
    "backup.before_collection",
];

struct State {
    /// The armed points, and how many hits to let through before failing.
    armed: Vec<(&'static str, u64)>,
    hits: BTreeMap<&'static str, u64>,
}

static STATE: Mutex<State> = Mutex::new(State {
    armed: Vec::new(),
    hits: BTreeMap::new(),
});
static FIRED: AtomicU64 = AtomicU64::new(0);

fn state() -> std::sync::MutexGuard<'static, State> {
    STATE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Make `site` fail on its `skip + 1`-th hit from now (and only then).
/// Replaces any point already armed.
pub fn arm(site: &'static str, skip: u64) {
    state().armed = vec![(site, skip)];
}

/// Arm `site` as well as what is armed already, so that the cleanup after the
/// first failure can fail too.
pub fn arm_also(site: &'static str, skip: u64) {
    state().armed.push((site, skip));
}

/// Disarm every armed point.
pub fn disarm() {
    state().armed.clear();
}

/// How many times any failpoint has fired in this process.
pub fn fired() -> u64 {
    FIRED.load(Ordering::SeqCst)
}

/// How many times `site` has been reached in this process, firing or not.
pub fn hits(site: &str) -> u64 {
    state().hits.get(site).copied().unwrap_or(0)
}

/// Called at each failpoint (through [`fail_point!`](crate::fail_point)).
pub fn hit(site: &'static str) -> io::Result<()> {
    let mut s = state();
    *s.hits.entry(site).or_insert(0) += 1;
    let Some(at) = s.armed.iter().position(|(armed, _)| *armed == site) else {
        return Ok(());
    };
    if s.armed[at].1 > 0 {
        s.armed[at].1 -= 1;
        return Ok(());
    }
    s.armed.remove(at);
    FIRED.fetch_add(1, Ordering::SeqCst);
    Err(io::Error::other(format!("failpoint {site}")))
}

// ---------------------------------------------------------------------------
// Pause points: hold a thread at a named step until the test releases it, so
// a race that real timing almost never produces can be produced on demand.
// ---------------------------------------------------------------------------

/// Every pause point in the engine.
pub const PAUSE_SITES: &[&str] = &["vm.open_cursors.between_ops"];

struct Pause {
    armed: Option<(&'static str, u64)>,
    parked: bool,
    released: bool,
}

static PAUSE: Mutex<Pause> = Mutex::new(Pause {
    armed: None,
    parked: false,
    released: false,
});
static PAUSE_CV: std::sync::Condvar = std::sync::Condvar::new();

fn pause_state() -> std::sync::MutexGuard<'static, Pause> {
    PAUSE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Park the next thread to reach `site` (after letting `skip` through)
/// until [`release`]. One thread, once.
pub fn arm_pause(site: &'static str, skip: u64) {
    let mut p = pause_state();
    p.armed = Some((site, skip));
    p.parked = false;
    p.released = false;
}

/// Wait up to `timeout` for a thread to park at the armed point.
pub fn wait_parked(timeout: std::time::Duration) -> bool {
    let p = pause_state();
    let (p, _) = PAUSE_CV
        .wait_timeout_while(p, timeout, |p| !p.parked)
        .unwrap_or_else(|e| e.into_inner());
    p.parked
}

/// Let the parked thread go (and disarm).
pub fn release() {
    let mut p = pause_state();
    p.armed = None;
    p.released = true;
    PAUSE_CV.notify_all();
}

/// Called at each pause point (through `pause_point!`).
pub fn pause(site: &'static str) {
    *state().hits.entry(site).or_insert(0) += 1;
    let mut p = pause_state();
    match &mut p.armed {
        Some((armed, skip)) if *armed == site => {
            if *skip > 0 {
                *skip -= 1;
                return;
            }
            p.armed = None;
            p.parked = true;
            PAUSE_CV.notify_all();
            while !p.released {
                p = PAUSE_CV.wait(p).unwrap_or_else(|e| e.into_inner());
            }
        }
        _ => {}
    }
}
