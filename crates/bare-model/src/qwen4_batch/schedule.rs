use std::collections::VecDeque;
use std::sync::{Condvar, Mutex};
use std::time::Duration;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum LaneWork {
    HeavyPrefill,
    Interactive,
}

struct State {
    // Keep a long prompt at the front across chunks so it can reach decode.
    heavy_turns: VecDeque<usize>,
    heavy_running: bool,
    interactive_running: usize,
    waiting: Vec<Option<LaneWork>>,
    served: Vec<bool>,
}

pub(super) struct LaneSchedule {
    state: Mutex<State>,
    changed: Condvar,
}

impl LaneSchedule {
    pub(super) fn new(lanes: usize) -> Self {
        Self {
            state: Mutex::new(State {
                heavy_turns: VecDeque::new(),
                heavy_running: false,
                interactive_running: 0,
                waiting: vec![None; lanes],
                served: vec![false; lanes],
            }),
            changed: Condvar::new(),
        }
    }

    pub(super) fn lane<'a>(
        &'a self,
        index: usize,
        is_cancelled: &'a dyn Fn() -> bool,
    ) -> ScheduledLane<'a> {
        ScheduledLane {
            schedule: self,
            index,
            is_cancelled,
        }
    }

    #[cfg(test)]
    fn wait_for_waiter(&self, index: usize) {
        let (_guard, timeout) = self
            .changed
            .wait_timeout_while(
                self.state.lock().unwrap(),
                Duration::from_secs(3),
                |state| state.waiting[index].is_none(),
            )
            .unwrap();
        assert!(
            !timeout.timed_out(),
            "lane {index} did not wait for a permit"
        );
    }
}

pub(super) struct ScheduledLane<'a> {
    schedule: &'a LaneSchedule,
    index: usize,
    is_cancelled: &'a dyn Fn() -> bool,
}

impl ScheduledLane<'_> {
    pub(super) fn acquire(&self, work: LaneWork) -> Option<LanePermit<'_>> {
        let schedule = self.schedule;
        let index = self.index;
        let mut state = schedule.state.lock().unwrap();
        if work == LaneWork::HeavyPrefill && !state.heavy_turns.contains(&index) {
            state.heavy_turns.push_back(index);
        }
        state.waiting[index] = Some(work);
        schedule.changed.notify_all();
        loop {
            // Invoke the caller outside the mutex: an unwind cannot poison the
            // coordinator, and dropping this lane clears the waiter and turn.
            drop(state);
            if (self.is_cancelled)() {
                self.finish_prefill();
                return None;
            }
            state = schedule.state.lock().unwrap();
            let ready = !state.heavy_running
                && match work {
                    LaneWork::Interactive => state.heavy_turns.is_empty() || !state.served[index],
                    LaneWork::HeavyPrefill => {
                        state.heavy_turns.front() == Some(&index)
                            && state.interactive_running == 0
                            && !state
                                .waiting
                                .iter()
                                .zip(&state.served)
                                .any(|(pending, served)| {
                                    *pending == Some(LaneWork::Interactive) && !served
                                })
                    }
                };
            if ready {
                state.waiting[index] = None;
                match work {
                    LaneWork::HeavyPrefill => state.heavy_running = true,
                    LaneWork::Interactive => {
                        state.interactive_running += 1;
                        if !state.heavy_turns.is_empty() {
                            state.served[index] = true;
                        }
                    }
                }
                return Some(LanePermit {
                    schedule,
                    work,
                    _lane: self,
                });
            }
            // The HTTP cancellation flag does not notify the coordinator.
            state = schedule
                .changed
                .wait_timeout(state, Duration::from_millis(10))
                .unwrap()
                .0;
        }
    }

    pub(super) fn finish_prefill(&self) {
        let mut state = self.schedule.state.lock().unwrap();
        state.waiting[self.index] = None;
        state.heavy_turns.retain(|&lane| lane != self.index);
        self.schedule.changed.notify_all();
    }
}

impl Drop for ScheduledLane<'_> {
    fn drop(&mut self) {
        self.finish_prefill();
    }
}

pub(super) struct LanePermit<'a> {
    schedule: &'a LaneSchedule,
    work: LaneWork,
    _lane: &'a ScheduledLane<'a>,
}

impl Drop for LanePermit<'_> {
    fn drop(&mut self) {
        let mut state = self.schedule.state.lock().unwrap();
        match self.work {
            LaneWork::HeavyPrefill => {
                state.heavy_running = false;
                state.served.fill(false);
            }
            LaneWork::Interactive => state.interactive_running -= 1,
        }
        self.schedule.changed.notify_all();
    }
}

/// Keep admission on the server thread. Only idle lanes may be inspected or
/// reassigned, and a completed choice releases its lane before the next poll.
pub fn dispatch<J, W: Send>(
    lanes: usize,
    jobs: Vec<J>,
    mut next: impl FnMut(Duration) -> Option<Vec<J>>,
    mut prepare: impl FnMut(J, &[usize]) -> Option<(usize, W)>,
    serve: impl Fn(usize, W) + Sync,
) {
    use std::sync::mpsc;
    struct Done(usize, mpsc::Sender<usize>);
    impl Drop for Done {
        fn drop(&mut self) {
            let _ = self.1.send(self.0);
        }
    }

    let mut queue = VecDeque::from(jobs);
    let mut idle: Vec<_> = (0..lanes).collect();
    let (done, finished) = mpsc::channel();
    let serve = &serve;
    std::thread::scope(|scope| loop {
        idle.extend(finished.try_iter());
        while !idle.is_empty() {
            let Some(job) = queue.pop_front() else { break };
            let Some((id, work)) = prepare(job, &idle) else {
                continue;
            };
            idle.swap_remove(idle.iter().position(|&i| i == id).expect("idle lane"));
            let guard = Done(id, done.clone());
            scope.spawn(move || {
                let _guard = guard;
                serve(id, work);
            });
        }
        if idle.len() == lanes {
            break;
        }
        if idle.is_empty() {
            idle.push(finished.recv().unwrap());
        } else {
            // A non-joinable caller or a queued checkpoint can return immediately.
            let poll = Duration::from_millis(1);
            let start = std::time::Instant::now();
            if let Some(new) = next(poll) {
                queue.extend(new);
            } else if let Ok(id) = finished.recv_timeout(poll.saturating_sub(start.elapsed())) {
                idle.push(id);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::{LaneSchedule, LaneWork};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc;
    use std::time::Duration;

    const TIMEOUT: Duration = Duration::from_secs(3);

    #[test]
    fn interactive_round_between_heavy_chunks_is_bounded() {
        let schedule = LaneSchedule::new(3);
        std::thread::scope(|scope| {
            let heavy = schedule.lane(0, &|| false);
            let first = heavy.acquire(LaneWork::HeavyPrefill).unwrap();
            let (events, order) = mpsc::channel();
            let interactive_events = events.clone();
            let schedule_ref = &schedule;
            scope.spawn(move || {
                let lane = schedule_ref.lane(1, &|| false);
                let first = lane.acquire(LaneWork::Interactive).unwrap();
                interactive_events.send("interactive").unwrap();
                drop(first);
                let _second = lane.acquire(LaneWork::Interactive).unwrap();
                interactive_events.send("interactive again").unwrap();
            });
            schedule.wait_for_waiter(1);
            drop(first);
            assert_eq!(order.recv_timeout(TIMEOUT).unwrap(), "interactive");
            let second = heavy.acquire(LaneWork::HeavyPrefill).unwrap();
            events.send("heavy").unwrap();
            assert_eq!(order.recv_timeout(TIMEOUT).unwrap(), "heavy");
            drop(second);
            assert_eq!(order.recv_timeout(TIMEOUT).unwrap(), "interactive again");
        });
    }

    #[test]
    fn cancelled_waiter_never_receives_permit() {
        let schedule = LaneSchedule::new(2);
        let cancelled = AtomicBool::new(false);
        let (done, finished) = mpsc::channel();
        let (cleanup_done, finish_cleanup) = mpsc::channel();
        std::thread::scope(|scope| {
            let active = schedule.lane(0, &|| false);
            let _permit = active.acquire(LaneWork::HeavyPrefill).unwrap();
            let cancelled_ref = &cancelled;
            let schedule_ref = &schedule;
            scope.spawn(move || {
                let is_cancelled = || cancelled_ref.load(Ordering::Relaxed);
                let lane = schedule_ref.lane(1, &is_cancelled);
                done.send(lane.acquire(LaneWork::HeavyPrefill).is_none())
                    .unwrap();
                finish_cleanup.recv_timeout(TIMEOUT).unwrap();
            });
            schedule.wait_for_waiter(1);
            cancelled.store(true, Ordering::Relaxed);
            assert!(finished.recv_timeout(TIMEOUT).unwrap());
            {
                let state = schedule.state.lock().unwrap();
                assert!(state.waiting[1].is_none());
                assert!(!state.heavy_turns.contains(&1));
            }
            cleanup_done.send(()).unwrap();
        });
    }

    #[test]
    fn unwound_worker_releases_heavy_turn() {
        let schedule = LaneSchedule::new(2);
        let result = std::panic::catch_unwind(|| {
            let lane = schedule.lane(0, &|| false);
            let _permit = lane.acquire(LaneWork::HeavyPrefill).unwrap();
            panic!("simulated lane error");
        });
        assert!(result.is_err());
        let lane = schedule.lane(1, &|| false);
        assert!(lane.acquire(LaneWork::HeavyPrefill).is_some());
    }

    #[test]
    fn joins_after_batch_window_and_refills_freed_lane_before_first_finishes() {
        let (ready, started) = mpsc::channel();
        let (release, wait) = mpsc::channel();
        let wait = std::sync::Mutex::new(wait);
        let mut joined = 0;
        super::dispatch(
            2,
            vec![0],
            |_| {
                if joined == 0 {
                    started.recv_timeout(TIMEOUT).unwrap();
                    std::thread::sleep(Duration::from_millis(5));
                }
                joined += 1;
                (joined <= 2).then(|| vec![joined])
            },
            |job, idle| Some((idle[0], job)),
            |lane, job| {
                if job == 0 {
                    assert_eq!(lane, 0);
                    ready.send(()).unwrap();
                    wait.lock().unwrap().recv_timeout(TIMEOUT).unwrap();
                } else {
                    assert_eq!(lane, 1);
                    if job == 2 {
                        release.send(()).unwrap();
                    }
                }
            },
        );
        assert!(joined >= 2);
    }
}
