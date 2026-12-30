use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};

use ennbo::metric_auto::{auto_fit, fit_workspace_bytes, AUTO_K};

struct CountingAllocator;

static HELD: AtomicUsize = AtomicUsize::new(0);
static PEAK: AtomicUsize = AtomicUsize::new(0);

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let held = HELD.fetch_add(layout.size(), Ordering::Relaxed) + layout.size();
        PEAK.fetch_max(held, Ordering::Relaxed);
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        HELD.fetch_sub(layout.size(), Ordering::Relaxed);
        System.dealloc(ptr, layout);
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn peak_growth(work: impl FnOnce()) -> usize {
    let before = HELD.load(Ordering::Relaxed);
    PEAK.store(before, Ordering::Relaxed);
    work();
    PEAK.load(Ordering::Relaxed) - before
}

fn uniform(len: usize) -> Vec<f64> {
    let mut state = 88_172_645_463_325_252u64;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    (0..len).map(|_| next()).collect()
}

fn assert_fits_stay_within_their_workspace(shapes: &[(usize, usize, usize)]) {
    for &(n, d, m) in shapes {
        let x = uniform(n * d);
        let y: Vec<f64> = (0..n * m).map(|i| (6.0 * x[i / m * d]).sin() + 0.1 * (i % m) as f64).collect();
        let started = std::time::Instant::now();
        let used = peak_growth(|| {
            auto_fit(&x, n, d, &y, m, AUTO_K, &[]).unwrap();
        });
        let allowed = fit_workspace_bytes(n, d, m);
        println!("n={n} d={d} m={m}: used {used}, allowed {allowed}, {:?}", started.elapsed());
        assert!(used <= allowed, "n={n} d={d} m={m}: used {used} bytes, allowed {allowed}");
    }
}

#[test]
fn a_fit_allocates_no_more_than_the_workspace_computed_for_it() {
    let few_dims = [(100, 1, 1), (1_500, 3, 2), (1_000, 10, 1), (300, 30, 1)];
    let many_dims = [(120, 100, 3), (100, 257, 1)];
    assert_fits_stay_within_their_workspace(&few_dims);
    assert_fits_stay_within_their_workspace(&many_dims);
}
