//! Physical-memory budget for demand-paged CUDA VMM arenas on unified memory.
//!
//! Virtual reservations are cheap and may exceed RAM; physical commits may not. Every
//! commit follows the same protocol:
//!
//! 1. `VmmBudgetTracker::try_reserve_commit` admits the bytes, or denies them.
//! 2. The caller creates and maps the physical memory.
//! 3. The caller calls `VmmCommitGuard::confirm`, or drops the guard if step 2 failed.
//!
//! This module only does accounting. It never calls CUDA.

use crate::mem_guard::{
    HostMemInfo, MemoryGuard, MemoryGuardConfig, MemoryGuardError, MemoryProfile, GIB, MIB,
};
use std::fmt;
use std::sync::{Arc, Mutex, MutexGuard};

/// Source of host memory readings, replaceable in tests.
///
/// `VmmBudgetTracker` calls this while holding its lock, so implementations must not call
/// back into the tracker.
pub trait HostMemProvider: Send + Sync {
    fn read_host_mem(&self) -> Result<HostMemInfo, MemoryGuardError>;
}

/// Reads `/proc/meminfo`.
pub struct ProcMemInfoProvider;

impl HostMemProvider for ProcMemInfoProvider {
    fn read_host_mem(&self) -> Result<HostMemInfo, MemoryGuardError> {
        HostMemInfo::read_proc_meminfo().map_err(|e| MemoryGuardError::Io(e.to_string()))
    }
}

#[derive(Debug, Clone)]
pub struct VmmBudgetPolicy {
    pub max_mem_bytes: Option<u64>,
    pub os_reserve_bytes: Option<u64>,
    /// Resident bytes outside the VMM arenas (weights, scratch), counted against the ceiling.
    pub fixed_resident_bytes: u64,
    pub max_virtual_bytes: Option<u64>,
    /// Re-read host memory on every commit and require live headroom.
    pub check_live_meminfo: bool,
}

impl VmmBudgetPolicy {
    pub fn from_guard_config(cfg: &MemoryGuardConfig, fixed_resident_bytes: u64) -> Self {
        Self {
            max_mem_bytes: cfg.max_mem_bytes,
            os_reserve_bytes: cfg.os_reserve_bytes,
            fixed_resident_bytes,
            max_virtual_bytes: None,
            check_live_meminfo: true,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VmmBudgetError {
    /// The commit would push this process over its own ceiling.
    ProcessCeilingExceeded {
        requested_delta_bytes: u64,
        current_committed_bytes: u64,
        in_flight_bytes: u64,
        fixed_resident_bytes: u64,
        hard_ceiling_bytes: u64,
    },
    /// The host does not have enough free memory right now.
    HostHeadroomExceeded {
        requested_delta_bytes: u64,
        mem_available_bytes: u64,
        os_reserve_bytes: u64,
    },
    VirtualLimitExceeded {
        requested_bytes: u64,
        current_reserved_bytes: u64,
        max_virtual_bytes: u64,
    },
    MemInfoIo(String),
    ArithmeticOverflow,
}

fn gib(bytes: u64) -> f64 {
    bytes as f64 / GIB as f64
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / MIB as f64
}

impl fmt::Display for VmmBudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VmmBudgetError::ProcessCeilingExceeded {
                requested_delta_bytes,
                current_committed_bytes,
                in_flight_bytes,
                fixed_resident_bytes,
                hard_ceiling_bytes,
            } => write!(
                f,
                "VMM commit of {:.2} MiB exceeds process ceiling {:.2} GiB (fixed {:.2} GiB, committed {:.2} GiB, in flight {:.2} MiB)",
                mib(*requested_delta_bytes),
                gib(*hard_ceiling_bytes),
                gib(*fixed_resident_bytes),
                gib(*current_committed_bytes),
                mib(*in_flight_bytes)
            ),
            VmmBudgetError::HostHeadroomExceeded {
                requested_delta_bytes,
                mem_available_bytes,
                os_reserve_bytes,
            } => write!(
                f,
                "VMM commit of {:.2} MiB exceeds host headroom: MemAvailable {:.2} GiB, OS reserve {:.2} GiB",
                mib(*requested_delta_bytes),
                gib(*mem_available_bytes),
                gib(*os_reserve_bytes)
            ),
            VmmBudgetError::VirtualLimitExceeded {
                requested_bytes,
                current_reserved_bytes,
                max_virtual_bytes,
            } => write!(
                f,
                "VMM reservation of {:.2} GiB exceeds virtual limit {:.2} GiB ({:.2} GiB already reserved)",
                gib(*requested_bytes),
                gib(*max_virtual_bytes),
                gib(*current_reserved_bytes)
            ),
            VmmBudgetError::MemInfoIo(msg) => write!(f, "VMM budget meminfo error: {msg}"),
            VmmBudgetError::ArithmeticOverflow => write!(f, "VMM budget arithmetic overflow"),
        }
    }
}

impl std::error::Error for VmmBudgetError {}

impl From<MemoryGuardError> for VmmBudgetError {
    fn from(err: MemoryGuardError) -> Self {
        match err {
            MemoryGuardError::Io(msg) => VmmBudgetError::MemInfoIo(msg),
            other => VmmBudgetError::MemInfoIo(other.to_string()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VmmBudgetSnapshot {
    pub fixed_resident_bytes: u64,
    pub reserved_virtual_bytes: u64,
    pub committed_physical_bytes: u64,
    pub in_flight_commit_bytes: u64,
    pub peak_committed_physical_bytes: u64,
    /// Process (profile) ceiling: effective total minus OS reserve. Unlike
    /// `VmmStartupPlan::hard_ceiling_bytes`, it excludes live host pressure, which is
    /// checked separately on each commit.
    pub hard_ceiling_bytes: u64,
    pub os_reserve_bytes: u64,
    pub commit_count: u64,
    pub decommit_count: u64,
    pub denied_count: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmmStartupPlan {
    pub profile: MemoryProfile,
    /// The lower of the profile ceiling and the live host ceiling, as in `MemoryBudget`.
    pub hard_ceiling_bytes: u64,
    pub os_reserve_bytes: u64,
    pub fixed_resident_bytes: u64,
    pub initial_kv_commit_bytes: u64,
    pub max_kv_virtual_bytes: u64,
    pub headroom_for_growth_bytes: u64,
    pub oversubscribed_virtual: bool,
    pub warnings: Vec<String>,
}

/// Checks that the fixed footprint plus the initial KV commit fits in physical memory.
///
/// The full virtual KV size may exceed the ceiling; that only sets
/// `oversubscribed_virtual` and adds a warning.
pub fn plan_vmm_startup(
    guard: &MemoryGuard,
    info: &HostMemInfo,
    fixed_resident_bytes: u64,
    initial_kv_commit_bytes: u64,
    max_kv_virtual_bytes: u64,
) -> Result<VmmStartupPlan, MemoryGuardError> {
    // Zero weights always fit, so this yields the ceiling and host warnings by themselves.
    let budget = guard.compute_budget_from_info(info, 0)?;
    let hard_ceiling_bytes = budget.hard_ceiling_bytes;
    let mut warnings = budget.warnings;

    let initial_total = fixed_resident_bytes
        .checked_add(initial_kv_commit_bytes)
        .filter(|&total| total <= hard_ceiling_bytes)
        .ok_or(MemoryGuardError::WeightsExceedCeiling {
            weights_bytes: fixed_resident_bytes.saturating_add(initial_kv_commit_bytes),
            hard_ceiling_bytes,
        })?;

    let oversubscribed_virtual = fixed_resident_bytes
        .checked_add(max_kv_virtual_bytes)
        .is_none_or(|total| total > hard_ceiling_bytes);
    if oversubscribed_virtual {
        warnings.push(format!(
            "Virtual KV reservation ({:.2} GiB) plus fixed memory ({:.2} GiB) exceeds the physical ceiling ({:.2} GiB); VMM will serve shorter sequences and enforce physical headroom at runtime",
            gib(max_kv_virtual_bytes),
            gib(fixed_resident_bytes),
            gib(hard_ceiling_bytes)
        ));
    }

    Ok(VmmStartupPlan {
        profile: budget.profile,
        hard_ceiling_bytes,
        os_reserve_bytes: budget.os_reserve_bytes,
        fixed_resident_bytes,
        initial_kv_commit_bytes,
        max_kv_virtual_bytes,
        headroom_for_growth_bytes: hard_ceiling_bytes.saturating_sub(initial_total),
        oversubscribed_virtual,
        warnings,
    })
}

#[derive(Debug)]
struct TrackerState {
    policy: VmmBudgetPolicy,
    /// Same limits as `policy`, in the form that owns the profile and reserve rules.
    guard: MemoryGuard,
    reserved_virtual_bytes: u64,
    committed_physical_bytes: u64,
    in_flight_commit_bytes: u64,
    peak_committed_physical_bytes: u64,
    profile_ceiling_bytes: u64,
    os_reserve_bytes: u64,
    commit_count: u64,
    decommit_count: u64,
    denied_count: u64,
}

impl TrackerState {
    fn refresh_limits(&mut self, info: &HostMemInfo) {
        let (_, effective_total, os_reserve) = self.guard.resolve_profile_and_limits(info);
        self.os_reserve_bytes = os_reserve;
        self.profile_ceiling_bytes = effective_total.saturating_sub(os_reserve);
    }

    fn admit_reservation(&mut self, requested_bytes: u64) -> Result<(), VmmBudgetError> {
        let projected = self
            .reserved_virtual_bytes
            .checked_add(requested_bytes)
            .ok_or(VmmBudgetError::ArithmeticOverflow)?;
        if let Some(max_virtual_bytes) = self.policy.max_virtual_bytes {
            if projected > max_virtual_bytes {
                return Err(VmmBudgetError::VirtualLimitExceeded {
                    requested_bytes,
                    current_reserved_bytes: self.reserved_virtual_bytes,
                    max_virtual_bytes,
                });
            }
        }
        self.reserved_virtual_bytes = projected;
        Ok(())
    }

    fn admit_commit(
        &mut self,
        provider: &dyn HostMemProvider,
        delta_bytes: u64,
    ) -> Result<(), VmmBudgetError> {
        let in_flight_plus_delta = self
            .in_flight_commit_bytes
            .checked_add(delta_bytes)
            .ok_or(VmmBudgetError::ArithmeticOverflow)?;
        let projected = self
            .policy
            .fixed_resident_bytes
            .checked_add(self.committed_physical_bytes)
            .and_then(|total| total.checked_add(in_flight_plus_delta))
            .ok_or(VmmBudgetError::ArithmeticOverflow)?;

        let live = if self.policy.check_live_meminfo {
            let info = provider.read_host_mem()?;
            self.refresh_limits(&info);
            Some(info)
        } else {
            None
        };

        if projected > self.profile_ceiling_bytes {
            return Err(VmmBudgetError::ProcessCeilingExceeded {
                requested_delta_bytes: delta_bytes,
                current_committed_bytes: self.committed_physical_bytes,
                in_flight_bytes: self.in_flight_commit_bytes,
                fixed_resident_bytes: self.policy.fixed_resident_bytes,
                hard_ceiling_bytes: self.profile_ceiling_bytes,
            });
        }

        // MemAvailable already reflects committed memory. In-flight bytes may not be
        // allocated yet, so they are charged here as well.
        if let Some(info) = live {
            let safe_free = info
                .mem_available_bytes
                .saturating_sub(self.os_reserve_bytes);
            if in_flight_plus_delta > safe_free {
                return Err(VmmBudgetError::HostHeadroomExceeded {
                    requested_delta_bytes: delta_bytes,
                    mem_available_bytes: info.mem_available_bytes,
                    os_reserve_bytes: self.os_reserve_bytes,
                });
            }
        }

        self.in_flight_commit_bytes = in_flight_plus_delta;
        Ok(())
    }

    fn count_denial<T>(&mut self, result: Result<T, VmmBudgetError>) -> Result<T, VmmBudgetError> {
        if result.is_err() {
            self.denied_count += 1;
        }
        result
    }
}

/// Locks the state, recovering from poisoning so that `Drop` never panics. A panicking
/// provider is the only outside code run under the lock, and it runs before any counter
/// changes, so recovered state is consistent.
fn lock(state: &Mutex<TrackerState>) -> MutexGuard<'_, TrackerState> {
    state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Shared accounting for virtual reservations and physical commits. Clones share state.
#[derive(Clone)]
pub struct VmmBudgetTracker {
    state: Arc<Mutex<TrackerState>>,
    provider: Arc<dyn HostMemProvider>,
}

impl VmmBudgetTracker {
    pub fn new(policy: VmmBudgetPolicy) -> Result<Self, VmmBudgetError> {
        Self::new_with_provider(policy, Arc::new(ProcMemInfoProvider))
    }

    /// Reads host memory once to set the initial limits, even when
    /// `check_live_meminfo` is false.
    pub fn new_with_provider(
        policy: VmmBudgetPolicy,
        provider: Arc<dyn HostMemProvider>,
    ) -> Result<Self, VmmBudgetError> {
        let info = provider.read_host_mem()?;
        let guard = MemoryGuard::new(MemoryGuardConfig {
            max_mem_bytes: policy.max_mem_bytes,
            os_reserve_bytes: policy.os_reserve_bytes,
        });
        let mut state = TrackerState {
            policy,
            guard,
            reserved_virtual_bytes: 0,
            committed_physical_bytes: 0,
            in_flight_commit_bytes: 0,
            peak_committed_physical_bytes: 0,
            profile_ceiling_bytes: 0,
            os_reserve_bytes: 0,
            commit_count: 0,
            decommit_count: 0,
            denied_count: 0,
        };
        state.refresh_limits(&info);
        Ok(Self {
            state: Arc::new(Mutex::new(state)),
            provider,
        })
    }

    /// Records a virtual address reservation, released when the handle drops.
    pub fn register_reservation(
        &self,
        reserved_bytes: u64,
    ) -> Result<VmmReservationHandle, VmmBudgetError> {
        let mut state = lock(&self.state);
        let admitted = state.admit_reservation(reserved_bytes);
        state.count_denial(admitted)?;
        Ok(VmmReservationHandle {
            state: Arc::clone(&self.state),
            reserved_bytes,
        })
    }

    /// Admits `delta_bytes` of new physical memory, or denies it.
    ///
    /// Call this before allocating. The check and the in-flight charge happen under one
    /// lock, so concurrent callers cannot spend the same headroom twice.
    pub fn try_reserve_commit(&self, delta_bytes: u64) -> Result<VmmCommitGuard, VmmBudgetError> {
        if delta_bytes > 0 {
            let mut state = lock(&self.state);
            let admitted = state.admit_commit(self.provider.as_ref(), delta_bytes);
            state.count_denial(admitted)?;
        }
        Ok(VmmCommitGuard {
            state: Arc::clone(&self.state),
            delta_bytes,
            active: delta_bytes > 0,
        })
    }

    /// Records physical memory returned to the host. Call this after the memory has been
    /// unmapped and released, not before.
    pub fn record_decommit(&self, freed_bytes: u64) {
        if freed_bytes == 0 {
            return;
        }
        let mut state = lock(&self.state);
        state.committed_physical_bytes = state.committed_physical_bytes.saturating_sub(freed_bytes);
        state.decommit_count += 1;
    }

    pub fn snapshot(&self) -> VmmBudgetSnapshot {
        let state = lock(&self.state);
        VmmBudgetSnapshot {
            fixed_resident_bytes: state.policy.fixed_resident_bytes,
            reserved_virtual_bytes: state.reserved_virtual_bytes,
            committed_physical_bytes: state.committed_physical_bytes,
            in_flight_commit_bytes: state.in_flight_commit_bytes,
            peak_committed_physical_bytes: state.peak_committed_physical_bytes,
            hard_ceiling_bytes: state.profile_ceiling_bytes,
            os_reserve_bytes: state.os_reserve_bytes,
            commit_count: state.commit_count,
            decommit_count: state.decommit_count,
            denied_count: state.denied_count,
        }
    }
}

/// Holds a virtual reservation in the budget until dropped.
#[derive(Debug)]
#[must_use = "dropping the handle releases the reservation"]
pub struct VmmReservationHandle {
    state: Arc<Mutex<TrackerState>>,
    reserved_bytes: u64,
}

impl VmmReservationHandle {
    pub fn reserved_bytes(&self) -> u64 {
        self.reserved_bytes
    }
}

impl Drop for VmmReservationHandle {
    fn drop(&mut self) {
        let mut state = lock(&self.state);
        state.reserved_virtual_bytes = state
            .reserved_virtual_bytes
            .saturating_sub(self.reserved_bytes);
    }
}

/// An admitted commit that is not yet confirmed. Dropping it rolls the budget back.
#[derive(Debug)]
#[must_use = "dropping the guard rolls back the commit"]
pub struct VmmCommitGuard {
    state: Arc<Mutex<TrackerState>>,
    delta_bytes: u64,
    active: bool,
}

impl VmmCommitGuard {
    pub fn delta_bytes(&self) -> u64 {
        self.delta_bytes
    }

    /// Marks the bytes as committed. Call this once the memory is allocated and mapped.
    pub fn confirm(mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let mut state = lock(&self.state);
        state.in_flight_commit_bytes = state
            .in_flight_commit_bytes
            .saturating_sub(self.delta_bytes);
        state.committed_physical_bytes = state
            .committed_physical_bytes
            .saturating_add(self.delta_bytes);
        state.peak_committed_physical_bytes = state
            .peak_committed_physical_bytes
            .max(state.committed_physical_bytes);
        state.commit_count += 1;
    }

    /// Rolls the commit back, the same as dropping the guard.
    pub fn abort(self) {
        drop(self);
    }
}

impl Drop for VmmCommitGuard {
    fn drop(&mut self) {
        if self.active {
            let mut state = lock(&self.state);
            state.in_flight_commit_bytes = state
                .in_flight_commit_bytes
                .saturating_sub(self.delta_bytes);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
    use std::sync::Barrier;

    struct MockHost {
        total: u64,
        available: AtomicU64,
        reads: AtomicUsize,
        fail: AtomicBool,
        panic: AtomicBool,
    }

    impl MockHost {
        fn new(total: u64, available: u64) -> Arc<Self> {
            Arc::new(Self {
                total,
                available: AtomicU64::new(available),
                reads: AtomicUsize::new(0),
                fail: AtomicBool::new(false),
                panic: AtomicBool::new(false),
            })
        }
    }

    impl HostMemProvider for MockHost {
        fn read_host_mem(&self) -> Result<HostMemInfo, MemoryGuardError> {
            self.reads.fetch_add(1, Ordering::SeqCst);
            assert!(!self.panic.load(Ordering::SeqCst), "mock provider panic");
            if self.fail.load(Ordering::SeqCst) {
                return Err(MemoryGuardError::Io("mock failure".into()));
            }
            Ok(host(self.total, self.available.load(Ordering::SeqCst)))
        }
    }

    fn host(total: u64, available: u64) -> HostMemInfo {
        HostMemInfo {
            mem_total_bytes: total,
            mem_available_bytes: available,
            swap_total_bytes: 0,
            swap_free_bytes: 0,
        }
    }

    fn policy(fixed_resident_bytes: u64) -> VmmBudgetPolicy {
        VmmBudgetPolicy::from_guard_config(&MemoryGuardConfig::default(), fixed_resident_bytes)
    }

    fn tracker(policy: VmmBudgetPolicy, mock: &Arc<MockHost>) -> VmmBudgetTracker {
        VmmBudgetTracker::new_with_provider(policy, mock.clone()).unwrap()
    }

    #[test]
    fn startup_plan_fits_within_ceiling() {
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let plan = plan_vmm_startup(
            &guard,
            &host(64 * GIB, 60 * GIB),
            20 * GIB,
            2 * GIB,
            30 * GIB,
        )
        .unwrap();
        assert_eq!(
            plan,
            VmmStartupPlan {
                profile: MemoryProfile::Spark64GB,
                hard_ceiling_bytes: 52 * GIB,
                os_reserve_bytes: 8 * GIB,
                fixed_resident_bytes: 20 * GIB,
                initial_kv_commit_bytes: 2 * GIB,
                max_kv_virtual_bytes: 30 * GIB,
                headroom_for_growth_bytes: 30 * GIB,
                oversubscribed_virtual: false,
                warnings: vec![],
            }
        );
    }

    #[test]
    fn startup_plan_rejects_initial_over_ceiling() {
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let info = host(64 * GIB, 60 * GIB);
        // Exactly at the ceiling fits; one byte more does not.
        let plan = plan_vmm_startup(&guard, &info, 50 * GIB, 2 * GIB, 2 * GIB).unwrap();
        assert_eq!(plan.headroom_for_growth_bytes, 0);
        for (initial, expected) in [(2 * GIB + 1, 52 * GIB + 1), (u64::MAX, u64::MAX)] {
            match plan_vmm_startup(&guard, &info, 50 * GIB, initial, 2 * GIB).unwrap_err() {
                MemoryGuardError::WeightsExceedCeiling {
                    weights_bytes,
                    hard_ceiling_bytes,
                } => {
                    assert_eq!(weights_bytes, expected);
                    assert_eq!(hard_ceiling_bytes, 52 * GIB);
                }
                other => panic!("unexpected error: {other}"),
            }
        }
    }

    #[test]
    fn startup_plan_allows_oversubscribed_virtual_with_warning() {
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        for max_virtual in [33 * GIB, u64::MAX] {
            let plan = plan_vmm_startup(
                &guard,
                &host(64 * GIB, 60 * GIB),
                20 * GIB,
                GIB,
                max_virtual,
            )
            .unwrap();
            assert!(plan.oversubscribed_virtual);
            assert_eq!(plan.headroom_for_growth_bytes, 31 * GIB);
            assert_eq!(plan.warnings.len(), 1);
            assert!(plan.warnings[0].contains("shorter sequences"));
        }
    }

    #[test]
    fn startup_plan_reports_host_pressure() {
        let guard = MemoryGuard::new(MemoryGuardConfig::default());
        let plan = plan_vmm_startup(&guard, &host(121 * GIB, 12 * GIB), 0, 0, 0).unwrap();
        assert_eq!(plan.hard_ceiling_bytes, 0);
        assert_eq!(plan.warnings.len(), 2);
        assert!(plan.warnings[0].contains("Co-resident"));
        assert!(plan.warnings[1].contains("OS reserve"));
    }

    #[test]
    fn resolved_limits_match_compute_budget() {
        for total in [64 * GIB, 72 * GIB, 72 * GIB + 1, 121 * GIB] {
            for max_mem_bytes in [None, Some(48 * GIB), Some(100 * GIB)] {
                for os_reserve_bytes in [None, Some(5 * GIB)] {
                    let guard = MemoryGuard::new(MemoryGuardConfig {
                        max_mem_bytes,
                        os_reserve_bytes,
                    });
                    let info = host(total, 40 * GIB);
                    let budget = guard.compute_budget_from_info(&info, 0).unwrap();
                    assert_eq!(
                        guard.resolve_profile_and_limits(&info),
                        (
                            budget.profile,
                            budget.effective_total_bytes,
                            budget.os_reserve_bytes
                        )
                    );
                    assert_eq!(guard.config().max_mem_bytes, max_mem_bytes);
                }
            }
        }
    }

    #[test]
    fn commit_confirm_updates_committed_peak_and_count() {
        let mock = MockHost::new(64 * GIB, 60 * GIB);
        let t = tracker(policy(20 * GIB), &mock);
        let guard = t.try_reserve_commit(3 * GIB).unwrap();
        assert_eq!(guard.delta_bytes(), 3 * GIB);
        let s = t.snapshot();
        assert_eq!(s.in_flight_commit_bytes, 3 * GIB);
        assert_eq!((s.committed_physical_bytes, s.commit_count), (0, 0));

        guard.confirm();
        t.try_reserve_commit(GIB).unwrap().confirm();
        assert_eq!(
            t.snapshot(),
            VmmBudgetSnapshot {
                fixed_resident_bytes: 20 * GIB,
                reserved_virtual_bytes: 0,
                committed_physical_bytes: 4 * GIB,
                in_flight_commit_bytes: 0,
                peak_committed_physical_bytes: 4 * GIB,
                hard_ceiling_bytes: 56 * GIB,
                os_reserve_bytes: 8 * GIB,
                commit_count: 2,
                decommit_count: 0,
                denied_count: 0,
            }
        );
    }

    #[test]
    fn commit_guard_drop_and_abort_roll_back_in_flight() {
        let mock = MockHost::new(64 * GIB, 60 * GIB);
        let t = tracker(policy(0), &mock);
        let before = t.snapshot();
        let dropped = t.try_reserve_commit(GIB).unwrap();
        let aborted = t.try_reserve_commit(2 * GIB).unwrap();
        assert_eq!(t.snapshot().in_flight_commit_bytes, 3 * GIB);
        drop(dropped);
        assert_eq!(t.snapshot().in_flight_commit_bytes, 2 * GIB);
        aborted.abort();
        assert_eq!(t.snapshot(), before);
    }

    #[test]
    fn concurrent_commits_cannot_double_spend_headroom_or_ceiling() {
        const THREADS: usize = 16;
        // Five 1 GiB commits fit in each case: first the live headroom binds
        // (13 - 8 GiB), then the process ceiling (64 - 8 - 51 GiB).
        for (available, fixed, headroom_binds) in [(13 * GIB, 0, true), (60 * GIB, 51 * GIB, false)]
        {
            let mock = MockHost::new(64 * GIB, available);
            let t = tracker(policy(fixed), &mock);
            let start = Barrier::new(THREADS);
            let results: Vec<_> = std::thread::scope(|scope| {
                let handles: Vec<_> = (0..THREADS)
                    .map(|_| {
                        scope.spawn(|| {
                            start.wait();
                            t.try_reserve_commit(GIB)
                        })
                    })
                    .collect();
                handles.into_iter().map(|h| h.join().unwrap()).collect()
            });

            let mut granted = Vec::new();
            for result in results {
                match result {
                    Ok(guard) => granted.push(guard),
                    Err(VmmBudgetError::HostHeadroomExceeded { .. }) => assert!(headroom_binds),
                    Err(VmmBudgetError::ProcessCeilingExceeded { .. }) => assert!(!headroom_binds),
                    Err(other) => panic!("unexpected error: {other}"),
                }
            }
            assert_eq!(granted.len(), 5);
            assert_eq!(t.snapshot().in_flight_commit_bytes, 5 * GIB);
            assert_eq!(t.snapshot().denied_count, (THREADS - 5) as u64);

            std::thread::scope(|scope| {
                for guard in granted {
                    scope.spawn(move || guard.confirm());
                }
            });
            let s = t.snapshot();
            assert_eq!(s.in_flight_commit_bytes, 0);
            assert_eq!(s.committed_physical_bytes, 5 * GIB);
            assert_eq!(s.commit_count, 5);
        }
    }

    #[test]
    fn dynamic_host_pressure_denies_commit_and_counts_denial() {
        let mock = MockHost::new(64 * GIB, 60 * GIB);
        let t = tracker(policy(0), &mock);
        t.try_reserve_commit(GIB).unwrap().confirm();

        mock.available.store(9 * GIB, Ordering::SeqCst);
        let err = t.try_reserve_commit(GIB + 1).unwrap_err();
        assert_eq!(
            err,
            VmmBudgetError::HostHeadroomExceeded {
                requested_delta_bytes: GIB + 1,
                mem_available_bytes: 9 * GIB,
                os_reserve_bytes: 8 * GIB,
            }
        );
        assert!(err.to_string().contains("host headroom"));
        let s = t.snapshot();
        assert_eq!(s.denied_count, 1);
        assert_eq!(s.in_flight_commit_bytes, 0);
        assert_eq!(s.committed_physical_bytes, GIB);

        // Exactly the remaining headroom is admitted.
        t.try_reserve_commit(GIB).unwrap().confirm();
    }

    #[test]
    fn decommit_frees_budget_and_preserves_peak() {
        let mock = MockHost::new(64 * GIB, 64 * GIB);
        let t = tracker(policy(50 * GIB), &mock);
        t.try_reserve_commit(6 * GIB).unwrap().confirm();
        assert!(t.try_reserve_commit(GIB).is_err());

        t.record_decommit(0);
        assert_eq!(t.snapshot().decommit_count, 0);
        t.record_decommit(2 * GIB);
        let s = t.snapshot();
        assert_eq!(s.committed_physical_bytes, 4 * GIB);
        assert_eq!(s.peak_committed_physical_bytes, 6 * GIB);
        assert_eq!(s.decommit_count, 1);

        t.try_reserve_commit(GIB).unwrap().confirm();
        assert_eq!(t.snapshot().peak_committed_physical_bytes, 6 * GIB);
        t.record_decommit(100 * GIB);
        assert_eq!(t.snapshot().committed_physical_bytes, 0);
    }

    #[test]
    fn reservation_handle_tracks_and_releases_on_drop() {
        let mock = MockHost::new(64 * GIB, 60 * GIB);
        let t = tracker(policy(0), &mock);
        // Virtual reservations may exceed physical memory.
        let a = t.register_reservation(500 * GIB).unwrap();
        let b = t.clone().register_reservation(GIB).unwrap();
        assert_eq!(a.reserved_bytes(), 500 * GIB);
        assert_eq!(t.snapshot().reserved_virtual_bytes, 501 * GIB);
        assert_eq!(t.snapshot().committed_physical_bytes, 0);
        drop(a);
        assert_eq!(t.snapshot().reserved_virtual_bytes, GIB);
        drop(b);
        assert_eq!(t.snapshot().reserved_virtual_bytes, 0);
    }

    #[test]
    fn virtual_limit_enforcement_and_denial_count() {
        let mock = MockHost::new(64 * GIB, 60 * GIB);
        let t = tracker(
            VmmBudgetPolicy {
                max_virtual_bytes: Some(10 * GIB),
                ..policy(0)
            },
            &mock,
        );
        let held = t.register_reservation(8 * GIB).unwrap();
        assert_eq!(
            t.register_reservation(3 * GIB).unwrap_err(),
            VmmBudgetError::VirtualLimitExceeded {
                requested_bytes: 3 * GIB,
                current_reserved_bytes: 8 * GIB,
                max_virtual_bytes: 10 * GIB,
            }
        );
        assert_eq!(t.snapshot().denied_count, 1);
        assert_eq!(t.snapshot().reserved_virtual_bytes, 8 * GIB);
        drop(held);
        let _full = t.register_reservation(10 * GIB).unwrap();
    }

    #[test]
    fn zero_byte_commit_is_fast_path_without_reading_provider() {
        let mock = MockHost::new(64 * GIB, 60 * GIB);
        let t = tracker(policy(0), &mock);
        let before = t.snapshot();
        let reads = mock.reads.load(Ordering::SeqCst);
        mock.fail.store(true, Ordering::SeqCst);
        t.try_reserve_commit(0).unwrap().confirm();
        t.try_reserve_commit(0).unwrap().abort();
        assert_eq!(mock.reads.load(Ordering::SeqCst), reads);
        assert_eq!(t.snapshot(), before);
    }

    #[test]
    fn arithmetic_overflow_returns_error_and_counts_denial() {
        let mock = MockHost::new(64 * GIB, 60 * GIB);
        let t = tracker(policy(GIB), &mock);
        assert_eq!(
            t.try_reserve_commit(u64::MAX).unwrap_err(),
            VmmBudgetError::ArithmeticOverflow
        );
        assert_eq!(t.snapshot().denied_count, 1);
        let _held = t.register_reservation(1).unwrap();
        assert_eq!(
            t.register_reservation(u64::MAX).unwrap_err(),
            VmmBudgetError::ArithmeticOverflow
        );
        let s = t.snapshot();
        assert_eq!(s.denied_count, 2);
        assert_eq!((s.in_flight_commit_bytes, s.reserved_virtual_bytes), (0, 1));
    }

    #[test]
    fn profile_ceiling_denies_even_when_host_has_free_ram() {
        let mock = MockHost::new(121 * GIB, 110 * GIB);
        for check_live_meminfo in [true, false] {
            let t = tracker(
                VmmBudgetPolicy {
                    max_mem_bytes: Some(64 * GIB),
                    check_live_meminfo,
                    ..policy(50 * GIB)
                },
                &mock,
            );
            t.try_reserve_commit(4 * GIB).unwrap().confirm();
            let _in_flight = t.try_reserve_commit(GIB).unwrap();
            assert_eq!(
                t.try_reserve_commit(2 * GIB).unwrap_err(),
                VmmBudgetError::ProcessCeilingExceeded {
                    requested_delta_bytes: 2 * GIB,
                    current_committed_bytes: 4 * GIB,
                    in_flight_bytes: GIB,
                    fixed_resident_bytes: 50 * GIB,
                    hard_ceiling_bytes: 56 * GIB,
                }
            );
            assert_eq!(t.snapshot().denied_count, 1);
        }
    }

    #[test]
    fn meminfo_io_error_maps_cleanly_and_counts_denial() {
        let mock = MockHost::new(64 * GIB, 60 * GIB);
        let t = tracker(policy(0), &mock);
        mock.fail.store(true, Ordering::SeqCst);
        let expected = VmmBudgetError::MemInfoIo("mock failure".into());
        assert_eq!(t.try_reserve_commit(GIB).unwrap_err(), expected);
        let s = t.snapshot();
        assert_eq!((s.denied_count, s.in_flight_commit_bytes), (1, 0));
        assert_eq!(
            VmmBudgetTracker::new_with_provider(policy(0), mock.clone()).err(),
            Some(expected)
        );
    }

    #[test]
    fn disabled_live_check_reads_provider_only_at_construction() {
        let mock = MockHost::new(64 * GIB, 0);
        let t = tracker(
            VmmBudgetPolicy {
                check_live_meminfo: false,
                ..policy(0)
            },
            &mock,
        );
        t.try_reserve_commit(56 * GIB).unwrap().confirm();
        assert_eq!(mock.reads.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn poisoned_lock_still_rolls_back_and_admits() {
        let mock = MockHost::new(64 * GIB, 60 * GIB);
        let t = tracker(policy(0), &mock);
        let guard = t.try_reserve_commit(GIB).unwrap();
        mock.panic.store(true, Ordering::SeqCst);
        let panicked = std::thread::scope(|scope| {
            scope
                .spawn(|| t.try_reserve_commit(GIB).is_ok())
                .join()
                .is_err()
        });
        assert!(panicked && t.state.is_poisoned());
        mock.panic.store(false, Ordering::SeqCst);
        drop(guard);
        assert_eq!(t.snapshot().in_flight_commit_bytes, 0);
        t.try_reserve_commit(GIB).unwrap().confirm();
        assert_eq!(t.snapshot().committed_physical_bytes, GIB);
    }

    #[test]
    fn default_provider_and_shared_types_are_thread_safe() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<VmmBudgetTracker>();
        assert_send_sync::<VmmCommitGuard>();
        assert_send_sync::<VmmReservationHandle>();
        assert!(VmmBudgetTracker::new(policy(0)).is_ok());
    }
}
