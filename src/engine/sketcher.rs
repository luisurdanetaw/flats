//! The background thread that builds the 1-bit search codes of large
//! collections (`index::one_bit`).
//!
//! A SEARCH asks for them, not a write: a collection nobody searches costs
//! nothing. The search that asks does not wait; it runs on the 4-bit codes,
//! as do all others until the 1-bit ones are there. They live in memory, so a
//! collection gets new ones after every open and every compaction.

use std::collections::HashSet;
use std::io;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;

use super::{Collection, SharedCatalog, catalog_snapshot};

/// Smallest collection worth 1-bit codes: below it a search takes well under
/// a millisecond without.
pub(super) const MIN_ROWS: usize = 1 << 15;

#[derive(Default)]
struct Shared {
    /// Collections asked for and not finished, so that each is queued once.
    queued: Mutex<HashSet<u32>>,
    stop: AtomicBool,
    /// `Db::set_strict_search`: no 1-bit codes.
    strict: AtomicBool,
}

impl Shared {
    fn queued(&self) -> std::sync::MutexGuard<'_, HashSet<u32>> {
        self.queued.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

pub(super) struct Sketcher {
    shared: Arc<Shared>,
    catalog: SharedCatalog,
    nudge: Option<Sender<u32>>,
    join: Option<JoinHandle<()>>,
}

impl Sketcher {
    pub(super) fn spawn(catalog: SharedCatalog) -> io::Result<Sketcher> {
        let (nudge, rx) = mpsc::channel::<u32>();
        let shared = Arc::new(Shared::default());
        let (inner, cat) = (Arc::clone(&shared), SharedCatalog::clone(&catalog));
        let join = std::thread::Builder::new()
            .name("flats-sketcher".into())
            .spawn(move || {
                while let Ok(id) = rx.recv() {
                    // A panic here must not take the thread, or the codes of
                    // every other collection, with it. The id stays queued, so
                    // a collection that panics once is not tried again.
                    let built = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        build(&inner, &cat, id);
                    }));
                    if built.is_ok() {
                        inner.queued().remove(&id);
                    }
                }
            })?;
        Ok(Sketcher {
            shared,
            catalog,
            nudge: Some(nudge),
            join: Some(join),
        })
    }

    pub(super) fn strict(&self) -> bool {
        self.shared.strict.load(Ordering::Acquire)
    }

    /// Turn the 1-bit codes off, dropping those there are, or back on.
    pub(super) fn set_strict(&self, strict: bool) {
        self.shared.strict.store(strict, Ordering::Release);
        if strict {
            for coll in catalog_snapshot(&self.catalog).values() {
                coll.reader.clear_sketch();
            }
        }
    }

    /// A search is running on `coll`: see to it that it gets its codes.
    pub(super) fn searched(&self, coll: &Collection) {
        if coll.reader.len() < MIN_ROWS || self.strict() || coll.reader.sketch_missing() == 0 {
            return;
        }
        let id = coll.config.id;
        if self.shared.queued().insert(id)
            && let Some(nudge) = &self.nudge
        {
            let _ = nudge.send(id);
        }
    }

    /// Abandon what is being built and end the thread.
    pub(super) fn stop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.nudge = None;
        if let Some(join) = self.join.take() {
            let _ = join.join();
        }
    }
}

fn build(shared: &Shared, catalog: &SharedCatalog, id: u32) {
    let Some(coll) = catalog_snapshot(catalog).get(&id).cloned() else {
        return;
    };
    // Also give up on a collection that was dropped, or replaced by a
    // compaction: its codes would serve no one, and holding on to it keeps
    // its files mapped.
    let stop = || {
        shared.stop.load(Ordering::Acquire)
            || shared.strict.load(Ordering::Acquire)
            || !catalog_snapshot(catalog)
                .get(&id)
                .is_some_and(|now| Arc::ptr_eq(now, &coll))
    };
    let live = coll.live.resolve();
    coll.reader.extend_sketch(live.bits(), &stop);
}
