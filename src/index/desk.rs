//! Which searches share a scan.
//!
//! A scan's cost is mostly reading the codes, and one reading can serve many
//! queries. So at most one shared scan runs on an index at a time, and the
//! searches that arrive meanwhile wait and share the next one, as writes share
//! a group commit. A search that finds no scan running starts at once, so one
//! that is alone never waits.
//!
//! There is no thread in charge. The search that starts a scan LEADS it: its
//! own thread runs it (with helpers) for everyone on board, hands out the
//! results, and then makes the one that has waited longest the next leader.
//! Every way out of leading, a panic included, goes through [`Lead`]'s `Drop`,
//! so those who wait are always woken.

use std::collections::VecDeque;
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::time::Duration;

/// Most searches in one scan. More would add to the time each of them takes
/// and save little: by then reading the codes is a small part of the cost.
pub(super) const MOST: usize = 32;

/// How often a waiting search looks whether its statement was stopped.
const LOOK_UP: Duration = Duration::from_millis(1);

/// A search at the desk.
pub(super) struct Ticket<S, R> {
    pub(super) search: S,
    place: Mutex<Place<R>>,
    moved: Condvar,
}

enum Place<R> {
    /// In the queue.
    Waiting,
    /// In the queue, and to lead the next scan.
    Chosen,
    /// On board a scan.
    Boarded,
    /// The scan is over; `None` if it failed.
    Done(Option<R>),
}

impl<S, R> Ticket<S, R> {
    /// For a search that goes without a desk.
    pub(super) fn alone(search: S) -> Arc<Ticket<S, R>> {
        Arc::new(Ticket {
            search,
            place: Mutex::new(Place::Boarded),
            moved: Condvar::new(),
        })
    }

    fn place(&self) -> MutexGuard<'_, Place<R>> {
        self.place.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn set(&self, place: Place<R>) {
        *self.place() = place;
        self.moved.notify_one();
    }
}

/// One index's desk.
pub(super) struct Desk<S, R> {
    queue: Mutex<Queue<S, R>>,
}

struct Queue<S, R> {
    /// Someone leads a scan, or has been chosen to.
    busy: bool,
    waiting: VecDeque<Arc<Ticket<S, R>>>,
}

impl<S, R> Default for Desk<S, R> {
    fn default() -> Self {
        Desk {
            queue: Mutex::new(Queue {
                busy: false,
                waiting: VecDeque::new(),
            }),
        }
    }
}

/// The right, and the duty, to run the next scan.
struct Lead<'a, S, R> {
    desk: &'a Desk<S, R>,
    boarded: Vec<Arc<Ticket<S, R>>>,
}

impl<S, R> Drop for Lead<'_, S, R> {
    fn drop(&mut self) {
        // Whoever has no result by now is not going to get one.
        for ticket in &self.boarded {
            let mut place = ticket.place();
            if matches!(*place, Place::Boarded) {
                *place = Place::Done(None);
                drop(place);
                ticket.moved.notify_one();
            }
        }
        let mut queue = self.desk.queue();
        match queue.waiting.front() {
            Some(next) => next.set(Place::Chosen),
            None => queue.busy = false,
        }
    }
}

impl<S, R> Desk<S, R> {
    fn queue(&self) -> MutexGuard<'_, Queue<S, R>> {
        self.queue.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Get `search` done, alone or along with others.
    ///
    /// `together(a, b)` says whether two searches can share a scan. `scan` runs
    /// one and returns a result for each search, in order. `stopped` is asked
    /// now and then while waiting, and ends the wait with its error.
    ///
    /// `Ok(None)`: the scan this search was in failed (it panicked, in the
    /// thread that led it).
    pub(super) fn share<E>(
        &self,
        search: S,
        together: impl Fn(&S, &S) -> bool,
        scan: impl FnOnce(&[Arc<Ticket<S, R>>]) -> Vec<R>,
        stopped: impl Fn() -> Result<(), E>,
    ) -> Result<Option<R>, E> {
        let mine = Arc::new(Ticket {
            search,
            place: Mutex::new(Place::Waiting),
            moved: Condvar::new(),
        });
        {
            let mut queue = self.queue();
            queue.waiting.push_back(Arc::clone(&mine));
            if !queue.busy {
                queue.busy = true;
                *mine.place() = Place::Chosen;
            }
        }
        self.wait(&mine, stopped)?;
        if let Place::Done(result) = &mut *mine.place() {
            return Ok(result.take());
        }

        // Chosen.
        let mut lead = Lead {
            desk: self,
            boarded: vec![Arc::clone(&mine)],
        };
        {
            let mut queue = self.queue();
            let mut left = VecDeque::new();
            for ticket in queue.waiting.drain(..) {
                if Arc::ptr_eq(&ticket, &mine) {
                    continue;
                }
                if lead.boarded.len() < MOST && together(&mine.search, &ticket.search) {
                    lead.boarded.push(ticket);
                } else {
                    left.push_back(ticket);
                }
            }
            queue.waiting = left;
            // Under the queue's lock: see `leave`.
            for ticket in &lead.boarded {
                *ticket.place() = Place::Boarded;
            }
        }
        let results = scan(&lead.boarded);
        debug_assert_eq!(results.len(), lead.boarded.len());
        for (ticket, result) in lead.boarded.iter().zip(results) {
            ticket.set(Place::Done(Some(result)));
        }
        drop(lead);
        let Place::Done(result) = &mut *mine.place() else {
            return Ok(None);
        };
        Ok(result.take())
    }

    /// Wait to be chosen or done.
    fn wait<E>(&self, mine: &Arc<Ticket<S, R>>, stopped: impl Fn() -> Result<(), E>) -> Result<(), E> {
        loop {
            let place = mine.place();
            if matches!(*place, Place::Chosen | Place::Done(_)) {
                return Ok(());
            }
            let (place, _) = mine
                .moved
                .wait_timeout(place, LOOK_UP)
                .unwrap_or_else(PoisonError::into_inner);
            if matches!(*place, Place::Chosen | Place::Done(_)) {
                return Ok(());
            }
            drop(place);
            if let Err(e) = stopped() {
                self.leave(mine);
                return Err(e);
            }
        }
    }

    /// A search whose statement was stopped goes. If it is on board a scan,
    /// that goes on without it; if it was just chosen, someone else must lead.
    fn leave(&self, mine: &Arc<Ticket<S, R>>) {
        let chosen = {
            let mut queue = self.queue();
            queue.waiting.retain(|t| !Arc::ptr_eq(t, mine));
            matches!(*mine.place(), Place::Chosen)
        };
        if chosen {
            drop(Lead {
                desk: self,
                boarded: Vec::new(),
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::time::Instant;

    use super::*;

    type Numbers = Desk<u64, u64>;

    fn never() -> Result<(), ()> {
        Ok(())
    }

    fn doubled(batch: &[Arc<Ticket<u64, u64>>]) -> Vec<u64> {
        batch.iter().map(|t| t.search * 2).collect()
    }

    #[test]
    fn a_lone_search_leads_its_own_scan_at_once() {
        let desk = Numbers::default();
        for i in 0..10 {
            let scan = |b: &[Arc<Ticket<u64, u64>>]| {
                assert_eq!(b.len(), 1);
                doubled(b)
            };
            assert_eq!(desk.share(i, |_, _| true, scan, never), Ok(Some(i * 2)));
        }
        assert!(!desk.queue().busy);
    }

    /// Hammer one desk: everyone gets their own result, one scan runs at a
    /// time, only compatible searches share one, and sharing does happen.
    #[test]
    fn everyone_gets_their_own_result_and_scans_never_overlap() {
        let desk = Numbers::default();
        let (scans, largest) = (AtomicUsize::new(0), AtomicUsize::new(0));
        let running = AtomicBool::new(false);
        std::thread::scope(|s| {
            for t in 0..40u64 {
                let (desk, scans, largest, running) = (&desk, &scans, &largest, &running);
                s.spawn(move || {
                    for i in 0..100 {
                        let x = t * 1000 + i;
                        let scan = |b: &[Arc<Ticket<u64, u64>>]| {
                            assert!(!running.swap(true, Ordering::SeqCst), "two scans at once");
                            assert!(b.len() <= MOST);
                            assert!(b.iter().all(|t| t.search % 2 == b[0].search % 2), "mixed");
                            scans.fetch_add(1, Ordering::Relaxed);
                            largest.fetch_max(b.len(), Ordering::Relaxed);
                            std::thread::yield_now();
                            let out = doubled(b);
                            running.store(false, Ordering::SeqCst);
                            out
                        };
                        let got = desk.share(x, |a, b| a % 2 == b % 2, scan, never);
                        assert_eq!(got, Ok(Some(x * 2)));
                    }
                });
            }
        });
        assert!(scans.load(Ordering::Relaxed) < 4000, "nobody ever shared");
        assert!(largest.load(Ordering::Relaxed) > 1);
        let queue = desk.queue();
        assert!(!queue.busy && queue.waiting.is_empty());
    }

    /// Searches that give up at any moment, and scans that panic, leave nobody
    /// waiting and the desk free.
    #[test]
    fn leaving_and_panicking_strand_nobody() {
        let desk = Numbers::default();
        let (left, failed, done) = (AtomicUsize::new(0), AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| {
            for t in 0..24u64 {
                let (desk, left, failed, done) = (&desk, &left, &failed, &done);
                s.spawn(move || {
                    for i in 0..60 {
                        let x = t * 1000 + i;
                        let patience = Duration::from_micros((x * 37) % 3000);
                        let since = Instant::now();
                        let stopped = || if x % 3 == 0 && since.elapsed() > patience { Err(()) } else { Ok(()) };
                        let scan = |b: &[Arc<Ticket<u64, u64>>]| {
                            std::thread::sleep(Duration::from_micros(300));
                            assert!(x % 7 != 0, "as told");
                            doubled(b)
                        };
                        let got = catch_unwind(AssertUnwindSafe(|| desk.share(x, |_, _| true, scan, stopped)));
                        match got {
                            Ok(Ok(Some(y))) => {
                                assert_eq!(y, x * 2);
                                done.fetch_add(1, Ordering::Relaxed);
                            }
                            Ok(Err(())) => {
                                assert_eq!(x % 3, 0);
                                left.fetch_add(1, Ordering::Relaxed);
                            }
                            Ok(Ok(None)) | Err(_) => {
                                failed.fetch_add(1, Ordering::Relaxed);
                            }
                        }
                    }
                });
            }
        });
        // How often each happens depends on the machine's timer: the next test
        // makes sure of every one.
        let all = [&left, &failed, &done].map(|n| n.load(Ordering::Relaxed));
        assert_eq!(all.iter().sum::<usize>(), 24 * 60, "{all:?}");
        let queue = desk.queue();
        assert!(!queue.busy && queue.waiting.is_empty());
    }

    /// The same outcomes, none left to chance: while one scan is held up, a
    /// search gives up, and the two behind it share a scan that panics.
    #[test]
    fn one_leaves_and_two_share_a_scan_that_panics() {
        let desk = Numbers::default();
        let waiting = |n: usize| {
            while desk.queue().waiting.len() != n {
                std::thread::yield_now();
            }
        };
        let (started, begun) = std::sync::mpsc::channel();
        let (release, held) = std::sync::mpsc::channel::<()>();
        std::thread::scope(|s| {
            let desk = &desk;
            let first = s.spawn(move || {
                let scan = |b: &[Arc<Ticket<u64, u64>>]| {
                    started.send(()).unwrap();
                    held.recv().unwrap();
                    doubled(b)
                };
                desk.share(1, |_, _| true, scan, never)
            });
            begun.recv().unwrap();

            let unused = |_: &[Arc<Ticket<u64, u64>>]| -> Vec<u64> { panic!("it never led") };
            assert_eq!(desk.share(2, |_, _| true, unused, || Err(())), Err(()));
            assert!(desk.queue().waiting.is_empty(), "it left the queue");

            let pair = [3, 4].map(|x| {
                s.spawn(move || {
                    let scan = |b: &[Arc<Ticket<u64, u64>>]| -> Vec<u64> {
                        assert_eq!(b.len(), 2);
                        std::panic::panic_any("as told")
                    };
                    catch_unwind(AssertUnwindSafe(|| desk.share(x, |_, _| true, scan, never)))
                })
            });
            waiting(2);
            release.send(()).unwrap();
            assert_eq!(first.join().unwrap(), Ok(Some(2)));
            let mut led = 0;
            for p in pair {
                match p.join().unwrap() {
                    Err(panic) => {
                        assert_eq!(panic.downcast_ref(), Some(&"as told"));
                        led += 1;
                    }
                    Ok(got) => assert_eq!(got, Ok(None)),
                }
            }
            assert_eq!(led, 1);
        });
        assert_eq!(desk.share(5, |_, _| true, doubled, never), Ok(Some(10)));
        assert!(!desk.queue().busy);
    }

    /// The oldest waiting search is never passed over for good, even when it
    /// can share with nobody.
    #[test]
    fn an_odd_one_out_is_served() {
        let desk = Numbers::default();
        let stop = AtomicBool::new(false);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    while !stop.load(Ordering::Relaxed) {
                        desk.share(2, |a, b| a == b, doubled, never).unwrap();
                    }
                });
            }
            for i in 0..50 {
                assert_eq!(desk.share(2 * i + 1, |a, b| a == b, doubled, never), Ok(Some(4 * i + 2)));
            }
            stop.store(true, Ordering::Relaxed);
        });
    }

    /// The one chosen to lead next may leave at that very moment. The lead
    /// must pass to the next in line, or to nobody.
    #[test]
    fn a_chosen_leader_that_leaves_passes_the_lead_on() {
        let desk = Numbers::default();
        let first: Arc<Ticket<u64, u64>> = Ticket::alone(1);
        let second: Arc<Ticket<u64, u64>> = Ticket::alone(2);
        first.set(Place::Chosen);
        second.set(Place::Waiting);
        {
            let mut queue = desk.queue();
            queue.busy = true;
            queue.waiting = VecDeque::from([Arc::clone(&first), Arc::clone(&second)]);
        }
        desk.leave(&first);
        assert!(matches!(*second.place(), Place::Chosen));
        assert_eq!(desk.queue().waiting.len(), 1);
        desk.leave(&second);
        assert!(!desk.queue().busy, "nobody is left");
        assert_eq!(desk.share(3, |_, _| true, doubled, never), Ok(Some(6)));
    }
}
