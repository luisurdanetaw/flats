//! Threads that help searches, kept between searches.
//!
//! Starting a thread costs about as much as a small search. So helpers are
//! shared by the whole process, started as needed, and leave after
//! [`IDLE`] without work: a program that stops searching is left with none.
//!
//! [`together`] is the only way in. The calling thread does the work too, and
//! never waits for a helper to BEGIN: one that is late finds the door closed.
//! So with every helper busy, or none to be had, the caller just does it all.

use std::collections::VecDeque;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError, Weak};
use std::time::Duration;

/// How long a helper waits for work before it leaves.
const IDLE: Duration = Duration::from_secs(5);

/// Something several threads can do at once. Each calls [`work`](Self::work)
/// once; it returns when there is nothing left to take.
pub(super) trait Work: Send + Sync {
    fn work(&self);
}

/// Who is working on one job. Separate from the job, so that a helper can let
/// go of the job BEFORE it says it is finished: once [`together`] returns, no
/// helper holds the index, or its mapped file, any more.
#[derive(Default)]
struct Door {
    state: Mutex<DoorState>,
    left: Condvar,
}

#[derive(Default)]
struct DoorState {
    inside: usize,
    closed: bool,
    panicked: bool,
}

impl Door {
    fn lock(&self) -> MutexGuard<'_, DoorState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Let nobody else in, and wait for those inside. Says whether one
    /// panicked.
    fn close(&self) -> bool {
        let mut state = self.lock();
        state.closed = true;
        while state.inside > 0 {
            state = self.left.wait(state).unwrap_or_else(PoisonError::into_inner);
        }
        state.panicked
    }
}

/// Closes the door even if the caller's own share of the work panics.
struct Closing<'a>(&'a Door);

impl Drop for Closing<'_> {
    fn drop(&mut self) {
        self.0.close();
    }
}

struct Job {
    work: Weak<dyn Work>,
    door: Arc<Door>,
}

impl Job {
    fn help(self) {
        {
            let mut state = self.door.lock();
            if state.closed {
                return;
            }
            state.inside += 1;
        }
        let result = catch_unwind(AssertUnwindSafe(|| {
            if let Some(work) = self.work.upgrade() {
                work.work();
            }
            // `work`, a share of the job, is gone here.
        }));
        let mut state = self.door.lock();
        state.inside -= 1;
        state.panicked |= result.is_err();
        drop(state);
        self.door.left.notify_all();
    }
}

#[derive(Default)]
struct Crew {
    jobs: VecDeque<Job>,
    idle: usize,
    threads: usize,
}

static CREW: Mutex<Crew> = Mutex::new(Crew {
    jobs: VecDeque::new(),
    idle: 0,
    threads: 0,
});
static WANTED: Condvar = Condvar::new();

fn crew() -> MutexGuard<'static, Crew> {
    CREW.lock().unwrap_or_else(PoisonError::into_inner)
}

/// Most helpers to keep: one per hardware thread. More could not run at once.
pub(super) fn most_threads() -> usize {
    std::thread::available_parallelism().map_or(1, |n| n.get())
}

/// Have up to `helpers` other threads join this one in `work`. Returns once
/// every thread that joined is done and has let go of `work`. Panics if any
/// of them did.
pub(super) fn together(work: &Arc<dyn Work>, helpers: usize) {
    if helpers == 0 {
        return work.work();
    }
    let door = Arc::new(Door::default());
    {
        let mut crew = crew();
        for _ in 0..helpers {
            crew.jobs.push_back(Job {
                work: Arc::downgrade(work),
                door: Arc::clone(&door),
            });
        }
        while crew.jobs.len() > crew.idle && crew.threads < most_threads() {
            let name = "flats-search".to_string();
            if std::thread::Builder::new().name(name).spawn(helper).is_err() {
                break; // whoever is there will do
            }
            crew.threads += 1;
            // Not idle yet, but on its way to the queue.
            crew.idle += 1;
        }
    }
    for _ in 0..helpers {
        WANTED.notify_one();
    }
    let closing = Closing(&door);
    work.work();
    drop(closing);
    assert!(!door.close(), "a search thread panicked");
}

/// A helper's life. It counts as idle from the moment it is started.
fn helper() {
    let mut crew = crew();
    loop {
        if let Some(job) = crew.jobs.pop_front() {
            crew.idle -= 1;
            drop(crew);
            job.help();
            crew = self::crew();
            crew.idle += 1;
            continue;
        }
        let (back, waited) = WANTED
            .wait_timeout(crew, IDLE)
            .unwrap_or_else(PoisonError::into_inner);
        crew = back;
        if waited.timed_out() && crew.jobs.is_empty() {
            crew.idle -= 1;
            crew.threads -= 1;
            return;
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::thread::ThreadId;

    use super::*;

    /// Hands out `n` tickets; the thread that takes `panic_at` panics.
    struct Count {
        next: AtomicUsize,
        n: usize,
        taken: AtomicUsize,
        threads: Mutex<HashSet<ThreadId>>,
        pause: Duration,
        panic_at: usize,
    }

    impl Work for Count {
        fn work(&self) {
            self.threads.lock().unwrap_or_else(PoisonError::into_inner).insert(std::thread::current().id());
            loop {
                let ticket = self.next.fetch_add(1, Ordering::Relaxed);
                if ticket >= self.n {
                    return;
                }
                assert!(ticket != self.panic_at, "as told");
                std::thread::sleep(self.pause);
                self.taken.fetch_add(1, Ordering::Relaxed);
            }
        }
    }

    fn count(n: usize, pause_us: u64, panic_at: usize) -> Arc<Count> {
        Arc::new(Count {
            next: AtomicUsize::new(0),
            n,
            taken: AtomicUsize::new(0),
            threads: Mutex::default(),
            pause: Duration::from_micros(pause_us),
            panic_at,
        })
    }

    #[test]
    fn all_the_work_is_done_and_let_go_of_when_it_returns() {
        for round in 0..300 {
            let c = count(40, if round % 10 == 0 { 300 } else { 0 }, usize::MAX);
            let work: Arc<dyn Work> = c.clone();
            together(&work, round % 9);
            drop(work);
            assert_eq!(c.taken.load(Ordering::Relaxed), 40);
            assert_eq!(Arc::strong_count(&c), 1, "a helper still holds the job");
        }
    }

    #[test]
    fn helpers_do_help() {
        if most_threads() < 2 {
            return;
        }
        let c = count(200, 500, usize::MAX);
        let work: Arc<dyn Work> = c.clone();
        together(&work, 3);
        assert!(c.threads.lock().unwrap().len() > 1);
    }

    #[test]
    fn many_callers_at_once_each_get_their_work_done() {
        std::thread::scope(|s| {
            for _ in 0..32 {
                s.spawn(|| {
                    for _ in 0..50 {
                        let c = count(20, 0, usize::MAX);
                        let work: Arc<dyn Work> = c.clone();
                        together(&work, 7);
                        assert_eq!(c.taken.load(Ordering::Relaxed), 20);
                    }
                });
            }
        });
        assert!(crew().threads <= most_threads());
    }

    #[test]
    fn a_panic_reaches_the_caller_and_harms_nobody_else() {
        for panic_at in [0, 5, 25] {
            let c = count(30, 100, panic_at);
            let work: Arc<dyn Work> = c.clone();
            let result = catch_unwind(AssertUnwindSafe(|| together(&work, 4)));
            assert!(result.is_err());
            drop(work);
            assert_eq!(Arc::strong_count(&c), 1);
            let after = count(30, 0, usize::MAX);
            let work: Arc<dyn Work> = after.clone();
            together(&work, 4);
            assert_eq!(after.taken.load(Ordering::Relaxed), 30);
        }
    }

    /// A helper that panics has taken work with it, so the caller must hear of
    /// it even though its own share went well.
    #[test]
    fn a_panic_in_a_helper_alone_reaches_the_caller() {
        struct OnlyHelpersPanic {
            caller: ThreadId,
            helped: AtomicUsize,
        }
        impl Work for OnlyHelpersPanic {
            fn work(&self) {
                if std::thread::current().id() != self.caller {
                    self.helped.fetch_add(1, Ordering::SeqCst);
                    panic!("as told");
                }
                // Wait for a helper, but not for ever: there may be none.
                let started = std::time::Instant::now();
                while self.helped.load(Ordering::SeqCst) == 0 && started.elapsed() < IDLE {
                    std::thread::yield_now();
                }
            }
        }
        let job = Arc::new(OnlyHelpersPanic {
            caller: std::thread::current().id(),
            helped: AtomicUsize::new(0),
        });
        let work: Arc<dyn Work> = job.clone();
        let result = catch_unwind(AssertUnwindSafe(|| together(&work, 2)));
        assert_eq!(result.is_err(), job.helped.load(Ordering::SeqCst) > 0);
        assert!(result.is_err() || most_threads() == 1, "no helper came");
    }
}
