//! Tiny zero-dependency persistent worker pool for low-latency data-parallel fanout.
//!
//! Avoids repeated OS thread-spawn latency (~150–250 µs per `std::thread::scope`) on hot
//! per-turn operations (CPU dense embedding scans, multi-head RoPE materialization, and
//! parallel planar batch ingestion). Workers spin briefly (~20 µs) for back-to-back calls
//! and then park on a `Condvar` consuming 0% CPU while idle.

use std::any::Any;
use std::panic::{AssertUnwindSafe, catch_unwind, resume_unwind};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex, OnceLock};
use std::thread;

type WorkFn = fn(*const (), usize);

struct Job {
    func: WorkFn,
    ctx: *const (),
    total: usize,
    next_idx: AtomicUsize,
    remaining: AtomicUsize,
    aborted: AtomicBool,
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct PoolInner {
    num_workers: usize,
    /// Monotonically incremented whenever a new job is published.
    epoch: AtomicUsize,
    /// Pointer to the currently active stack-allocated `Job` (valid while `remaining > 0`).
    active_job: AtomicUsize,
    /// Number of workers currently inside the active-job section (SeqCst fence prevents UAF).
    active_refs: AtomicUsize,
    /// Guards the `Condvar` for parked workers and serializes outer `parallel_for` callers.
    wake_mu: Mutex<usize>,
    wake_cv: Condvar,
    /// Outer caller serialization so nested/concurrent `parallel_for` never collide.
    caller_mu: Mutex<()>,
    in_flight: AtomicBool,
}

static POOL: OnceLock<PoolInner> = OnceLock::new();

fn init_pool() -> PoolInner {
    let cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    // Prefer physical core count on SMT systems (>=16 logical CPUs) so sub-millisecond
    // AVX-512/memory-bound loops avoid futex thundering herds and L1/L2 cache thrashing.
    let total_threads = if cpus >= 16 {
        (cpus / 2).clamp(1, 16)
    } else {
        cpus.clamp(1, 12)
    };
    let num_workers = total_threads.saturating_sub(1);
    PoolInner {
        num_workers,
        epoch: AtomicUsize::new(0),
        active_job: AtomicUsize::new(0),
        active_refs: AtomicUsize::new(0),
        wake_mu: Mutex::new(0),
        wake_cv: Condvar::new(),
        caller_mu: Mutex::new(()),
        in_flight: AtomicBool::new(false),
    }
}

fn ensure_pool() -> &'static PoolInner {
    let pool = POOL.get_or_init(init_pool);
    static SPAWNED: OnceLock<()> = OnceLock::new();
    SPAWNED.get_or_init(|| {
        for _ in 0..pool.num_workers {
            let _ = thread::Builder::new()
                .name("narmer-worker".into())
                .spawn(move || worker_loop(pool));
        }
    });
    pool
}

fn worker_loop(pool: &PoolInner) {
    let mut seen_epoch = 0usize;
    loop {
        // Brief spin before parking so back-to-back calls wake in ~2–5 µs.
        let mut cur = pool.epoch.load(Ordering::Acquire);
        if cur == seen_epoch {
            for _ in 0..256 {
                std::hint::spin_loop();
                cur = pool.epoch.load(Ordering::Acquire);
                if cur != seen_epoch {
                    break;
                }
            }
        }
        if cur == seen_epoch {
            let mut guard = match pool.wake_mu.lock() {
                Ok(g) => g,
                Err(poison) => poison.into_inner(),
            };
            while *guard == seen_epoch {
                guard = match pool.wake_cv.wait(guard) {
                    Ok(g) => g,
                    Err(poison) => poison.into_inner(),
                };
            }
            cur = *guard;
        }
        seen_epoch = cur;

        // SeqCst enter/exit fence paired with caller's `active_job = 0` store + `active_refs == 0` wait.
        struct RefGuard<'a>(&'a PoolInner);
        impl Drop for RefGuard<'_> {
            fn drop(&mut self) {
                self.0.active_refs.fetch_sub(1, Ordering::SeqCst);
            }
        }
        pool.active_refs.fetch_add(1, Ordering::SeqCst);
        let _ref_guard = RefGuard(pool);
        let job_ptr = pool.active_job.load(Ordering::SeqCst) as *const Job;
        if !job_ptr.is_null() {
            // SAFETY: `job_ptr` stays valid until `active_refs` returns to 0 after `active_job = 0`.
            let job = unsafe { &*job_ptr };
            run_job_slices(job);
        }
    }
}

#[inline]
fn run_job_slices(job: &Job) {
    loop {
        let idx = job.next_idx.fetch_add(1, Ordering::Relaxed);
        if idx >= job.total {
            break;
        }
        if !job.aborted.load(Ordering::Acquire) {
            let res = catch_unwind(AssertUnwindSafe(|| (job.func)(job.ctx, idx)));
            if let Err(payload) = res {
                job.aborted.store(true, Ordering::Release);
                let mut slot = match job.panic.lock() {
                    Ok(g) => g,
                    Err(poison) => poison.into_inner(),
                };
                if slot.is_none() {
                    *slot = Some(payload);
                }
            }
        }
        job.remaining.fetch_sub(1, Ordering::Release);
    }
}

/// Executes `f(idx)` for every `idx in 0..total` in parallel across the persistent worker pool
/// (plus the calling thread). Falls back to sequential execution when `total <= 1` or when
/// called recursively inside an active parallel region.
pub fn parallel_for<F>(total: usize, f: F)
where
    F: Fn(usize) + Sync,
{
    if total == 0 {
        return;
    }
    if total == 1 {
        f(0);
        return;
    }
    let pool = ensure_pool();
    if pool.num_workers == 0 || pool.in_flight.load(Ordering::Acquire) {
        for i in 0..total {
            f(i);
        }
        return;
    }

    let _outer_guard = match pool.caller_mu.lock() {
        Ok(g) => g,
        Err(poison) => poison.into_inner(),
    };
    pool.in_flight.store(true, Ordering::Release);

    fn trampoline<F: Fn(usize) + Sync>(ctx: *const (), idx: usize) {
        let f = unsafe { &*(ctx as *const F) };
        f(idx);
    }

    let job = Job {
        func: trampoline::<F>,
        ctx: (&f as *const F).cast::<()>(),
        total,
        next_idx: AtomicUsize::new(0),
        remaining: AtomicUsize::new(total),
        aborted: AtomicBool::new(false),
        panic: Mutex::new(None),
    };

    // RAII guard ensures `active_job` is cleared and every worker exits before `job` is dropped,
    // even if a panic unwinds through `parallel_for`.
    struct JobGuard<'a> {
        pool: &'a PoolInner,
        job: &'a Job,
    }
    impl Drop for JobGuard<'_> {
        fn drop(&mut self) {
            while self.job.remaining.load(Ordering::Acquire) > 0 {
                std::hint::spin_loop();
            }
            self.pool.active_job.store(0, Ordering::SeqCst);
            while self.pool.active_refs.load(Ordering::SeqCst) > 0 {
                std::hint::spin_loop();
            }
            self.pool.in_flight.store(false, Ordering::Release);
        }
    }

    pool.active_job
        .store((&job as *const Job) as usize, Ordering::Release);
    let _job_guard = JobGuard { pool, job: &job };
    let next_epoch = pool.epoch.fetch_add(1, Ordering::AcqRel) + 1;
    {
        let mut guard = match pool.wake_mu.lock() {
            Ok(g) => g,
            Err(poison) => poison.into_inner(),
        };
        *guard = next_epoch;
        pool.wake_cv.notify_all();
    }

    // Calling thread participates directly so we never waste a core.
    run_job_slices(&job);
    drop(_job_guard);

    let captured_panic = match job.panic.lock() {
        Ok(mut g) => g.take(),
        Err(poison) => poison.into_inner().take(),
    };
    if let Some(payload) = captured_panic {
        resume_unwind(payload);
    }
}

/// Returns total participating threads (`1 + num_workers`).
pub fn thread_count() -> usize {
    ensure_pool().num_workers + 1
}

/// Returns an estimate of physical core count for memory-bandwidth-bound parallel loops
/// where SMT sibling threads can contend for L1/L2 cache capacity.
pub fn physical_thread_count() -> usize {
    let cpus = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    let phys = if cpus >= 16 {
        (cpus / 2).clamp(1, 16)
    } else {
        cpus.clamp(1, 12)
    };
    phys.min(thread_count())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_for_panic_propagates_cleanly_without_deadlock_or_uaf() {
        let res = catch_unwind(|| {
            parallel_for(64, |i| {
                if i == 17 {
                    panic!("synthetic worker panic");
                }
            });
        });
        assert!(res.is_err(), "expected panic to propagate to caller");

        // Pool must remain completely healthy after a worker/caller panic.
        let sum = AtomicUsize::new(0);
        parallel_for(64, |i| {
            sum.fetch_add(i, Ordering::Relaxed);
        });
        assert_eq!(sum.load(Ordering::Acquire), 63 * 64 / 2);
    }
}
