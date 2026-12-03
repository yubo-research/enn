use ennbo::EpistemicNearestNeighbors;
use ndarray::Array2;
use std::collections::HashMap;
use std::hint::black_box;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;
use tempfile::TempDir;

const ROW_COUNTS: [usize; 5] = [1_000, 3_000, 10_000, 30_000, 100_000];
const BASELINE_ROWS: usize = ROW_COUNTS[0];
const NUM_ADDS: usize = 32;
const MAX_SECS_PER_BASELINE_SEC: f64 = 2.5;
const BLOCKS_PER_ATTEMPT: usize = 3;
const MAX_MEASUREMENT_ATTEMPTS: usize = 25;

fn row_f64(i: usize) -> f64 {
    f64::from(u32::try_from(i).unwrap_or(u32::MAX))
}

fn cached_array<F>(
    cache: &OnceLock<Mutex<HashMap<usize, Array2<f64>>>>,
    n: usize,
    build: F,
) -> Array2<f64>
where
    F: FnOnce(usize) -> Array2<f64>,
{
    let cache = cache.get_or_init(|| Mutex::new(HashMap::new()));
    let mut guard = cache.lock().expect("deterministic data cache");
    if let Some(array) = guard.get(&n) {
        return array.clone();
    }
    let array = build(n);
    guard.insert(n, array.clone());
    array
}

static X_CACHE: OnceLock<Mutex<HashMap<usize, Array2<f64>>>> = OnceLock::new();
static Y_CACHE: OnceLock<Mutex<HashMap<usize, Array2<f64>>>> = OnceLock::new();
static YVAR_CACHE: OnceLock<Mutex<HashMap<usize, Array2<f64>>>> = OnceLock::new();

fn deterministic_x(n: usize) -> Array2<f64> {
    cached_array(&X_CACHE, n, |n| {
        Array2::from_shape_fn((n, 2), |(i, j)| {
            let base = row_f64(i);
            if j == 0 {
                base * 0.001
            } else {
                (base * 0.017).sin()
            }
        })
    })
}

fn deterministic_y(n: usize) -> Array2<f64> {
    cached_array(&Y_CACHE, n, |n| {
        Array2::from_shape_fn((n, 1), |(i, _)| (row_f64(i) * 0.013).cos())
    })
}

fn deterministic_yvar(n: usize) -> Array2<f64> {
    cached_array(&YVAR_CACHE, n, |n| Array2::from_elem((n, 1), 1e-6))
}

fn layout(dir: &TempDir, weighting: bool) -> ennbo::EnnLayout {
    ennbo::EnnLayout::new(dir.path(), weighting).unwrap()
}

fn model_with_rows(dir: &TempDir, n: usize, scale_x: bool) -> EpistemicNearestNeighbors {
    EpistemicNearestNeighbors::new(
        deterministic_x(n),
        deterministic_y(n),
        None,
        layout(dir, scale_x),
    )
    .unwrap()
}

fn model_with_rows_and_yvar(dir: &TempDir, n: usize, scale_x: bool) -> EpistemicNearestNeighbors {
    EpistemicNearestNeighbors::new(
        deterministic_x(n),
        deterministic_y(n),
        Some(deterministic_yvar(n)),
        layout(dir, scale_x),
    )
    .unwrap()
}

struct SizedModel {
    rows: usize,
    _dir: TempDir,
    model: EpistemicNearestNeighbors,
    next_row: usize,
}

fn add_one(model: &mut EpistemicNearestNeighbors, i: usize, with_yvar: bool) {
    let fi = row_f64(i);
    let x = Array2::from_shape_vec(
        (1, 2),
        vec![
            fi.mul_add(0.001, 10_000.0),
            fi.mul_add(0.017, 10_000.0).sin(),
        ],
    )
    .unwrap();
    let y = Array2::from_shape_vec((1, 1), vec![fi.mul_add(0.013, 10_000.0).cos()]).unwrap();
    let yvar = if with_yvar {
        Some(deterministic_yvar(1))
    } else {
        None
    };
    match yvar.as_ref() {
        Some(yv) => model.add(&x.view(), &y.view(), Some(&yv.view())).unwrap(),
        None => model.add(&x.view(), &y.view(), None).unwrap(),
    }
}

fn build_sized_model(rows: usize, scale_x: bool, with_yvar: bool) -> SizedModel {
    let dir = TempDir::new().unwrap();
    let mut model = if with_yvar {
        model_with_rows_and_yvar(&dir, rows, scale_x)
    } else {
        model_with_rows(&dir, rows, scale_x)
    };
    add_one(&mut model, 0, with_yvar);
    SizedModel {
        rows,
        _dir: dir,
        model,
        next_row: 1,
    }
}

fn timed_block_secs(sized: &mut SizedModel, with_yvar: bool) -> f64 {
    let first = sized.next_row;
    let start = Instant::now();
    for i in first..first + NUM_ADDS {
        add_one(&mut sized.model, i, with_yvar);
    }
    let elapsed = start.elapsed().as_secs_f64();
    sized.next_row = first + NUM_ADDS;
    black_box(sized.model.len());
    elapsed
}

// Load from other processes only ever adds time, so the fastest block is the
// best estimate of the true cost. Blocks are interleaved across row counts so
// a burst of load does not penalize one size only.
fn refine_min_timings(models: &mut [SizedModel], best: &mut [f64], with_yvar: bool) {
    for _ in 0..BLOCKS_PER_ATTEMPT {
        for (sized, slot) in models.iter_mut().zip(best.iter_mut()) {
            *slot = slot.min(timed_block_secs(sized, with_yvar));
        }
    }
}

fn flat_growth_violation(
    measurements: &[(usize, f64)],
    scale_x: bool,
    with_yvar: bool,
) -> Option<String> {
    let baseline_secs = measurements
        .iter()
        .find(|(n, _)| *n == BASELINE_ROWS)
        .map(|(_, t)| *t)
        .expect("baseline row count must be measured");
    if baseline_secs <= 0.0 {
        return Some(format!(
            "baseline timing must be positive: {measurements:?}"
        ));
    }

    let budget_secs = baseline_secs * MAX_SECS_PER_BASELINE_SEC;
    let mut observed_peak_ratio = 1.0_f64;
    for &(n, secs) in measurements {
        let ratio = secs / baseline_secs;
        observed_peak_ratio = observed_peak_ratio.max(ratio);
        if secs > budget_secs {
            return Some(format!(
                "single-row add at n={n} took {secs}s, budget {budget_secs}s \
                 ({MAX_SECS_PER_BASELINE_SEC}x baseline {BASELINE_ROWS}={baseline_secs}s) \
                 scale_x={scale_x} with_yvar={with_yvar}: {measurements:?}",
            ));
        }
    }
    if observed_peak_ratio > MAX_SECS_PER_BASELINE_SEC {
        return Some(format!(
            "peak ratio {observed_peak_ratio} exceeds calibrated cap {MAX_SECS_PER_BASELINE_SEC} \
             scale_x={scale_x} with_yvar={with_yvar}: {measurements:?}",
        ));
    }
    None
}

fn assert_flat_growth_for_config(scale_x: bool, with_yvar: bool) {
    let mut models: Vec<SizedModel> = ROW_COUNTS
        .into_iter()
        .map(|n| build_sized_model(n, scale_x, with_yvar))
        .collect();
    let mut best = vec![f64::INFINITY; models.len()];
    let mut last_message = String::new();
    for _ in 0..MAX_MEASUREMENT_ATTEMPTS {
        refine_min_timings(&mut models, &mut best, with_yvar);
        let measurements: Vec<(usize, f64)> = models
            .iter()
            .zip(best.iter())
            .map(|(sized, &secs)| (sized.rows, secs))
            .collect();
        match flat_growth_violation(&measurements, scale_x, with_yvar) {
            Some(message) => last_message = message,
            None => return,
        }
    }
    panic!("flat growth check failed after {MAX_MEASUREMENT_ATTEMPTS} attempts: {last_message}");
}

#[test]
fn single_row_add_flat_growth_scale_x_false_yvar_false() {
    assert_flat_growth_for_config(false, false);
}

#[test]
fn single_row_add_flat_growth_scale_x_false_yvar_true() {
    assert_flat_growth_for_config(false, true);
}

#[test]
fn scale_x_true_incremental_add_succeeds() {
    let dir = TempDir::new().unwrap();
    let mut model = model_with_rows(&dir, 100, true);
    let x = deterministic_x(1);
    let y = deterministic_y(1);
    model
        .add(&x.view(), &y.view(), None)
        .expect("scale_x=true incremental add must succeed on nonempty model");
    assert_eq!(model.len(), 101);
}
