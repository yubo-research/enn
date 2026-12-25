use super::super::*;
use crate::params::{ENNParams, PosteriorFlags};
use crate::store_files::Y_MOMENTS_FILE;
use ndarray::{concatenate, s, Axis};
use rand::{rngs::StdRng, RngExt, SeedableRng};
use std::path::Path;
use tempfile::TempDir;

fn wave(i: usize, j: usize) -> f64 {
    ((i * 7919 + j * 104_729 + 13) as f64 * 0.618_033_988_75).fract()
}

struct Data {
    x: Array2<f64>,
    y: Array2<f64>,
    yvar: Option<Array2<f64>>,
}

impl Data {
    fn new(n: usize, metrics: usize, with_yvar: bool) -> Self {
        Self {
            x: Array2::from_shape_fn((n, 100), |(i, j)| wave(i, j)),
            y: Array2::from_shape_fn((n, metrics), |(i, m)| 5.0 + wave(i, 200 + m)),
            yvar: with_yvar.then(|| Array2::from_shape_fn((n, metrics), |(i, m)| 0.1 * wave(i, 300 + m))),
        }
    }

    fn outputs_at(&self, rows: &[usize]) -> (Array2<f64>, Option<Array2<f64>>) {
        let pick = |a: &Array2<f64>| a.select(Axis(0), rows);
        (pick(&self.y), self.yvar.as_ref().map(pick))
    }

    fn with_new_outputs(&self, rows: &[usize]) -> Self {
        let (mut y, mut yvar) = (self.y.clone(), self.yvar.clone());
        for (at, &row) in rows.iter().enumerate() {
            y.row_mut(row).mapv_inplace(|v| 40.0 + 3.0 * at as f64 - v);
            if let Some(yvar) = yvar.as_mut() {
                yvar.row_mut(row).mapv_inplace(|v| v + 0.3);
            }
        }
        Self { x: self.x.clone(), y, yvar }
    }

    fn build(&self, dir: &Path) -> EpistemicNearestNeighbors {
        let layout = EnnLayout::new(dir, false).unwrap();
        EpistemicNearestNeighbors::new(self.x.clone(), self.y.clone(), self.yvar.clone(), layout).unwrap()
    }
}

fn replace(model: &mut EpistemicNearestNeighbors, data: &Data, rows: &[usize]) -> Result<(), ENNError> {
    let (y, yvar) = data.outputs_at(rows);
    let outputs = RowOutputs {
        y: y.view(),
        yvar: yvar.as_ref().map(|v| v.view()),
        num_trials: None,
    };
    model.replace_rows(rows, &outputs)
}

fn assert_same_posterior(a: &EpistemicNearestNeighbors, b: &EpistemicNearestNeighbors, x: &Array2<f64>, what: &str) {
    let params = ENNParams::new(1, 0.7, 0.2).unwrap().with_tau(0.4).unwrap();
    let flags = PosteriorFlags::new();
    let (pa, pb) = (a.posterior(&x.view(), &params, &flags).unwrap(), b.posterior(&x.view(), &params, &flags).unwrap());
    let total = crate::likelihood::Uncertainty::Total;
    let (da, _) = a.posterior_function_draw(&x.view(), &params, &[1, 2], &flags).unwrap();
    let (db, _) = b.posterior_function_draw(&x.view(), &params, &[1, 2], &flags).unwrap();
    let close = |u: &[f64], v: &[f64]| u.iter().zip(v).all(|(p, q)| (p - q).abs() <= 1e-9 * q.abs().max(1.0));
    let flat = |v: &ndarray::ArrayD<f64>| v.iter().copied().collect::<Vec<f64>>();
    assert!(close(&flat(pa.latent_mean()), &flat(pb.latent_mean())), "{what}: mean");
    assert!(close(&flat(&pa.latent_se(total)), &flat(&pb.latent_se(total))), "{what}: se");
    assert!(close(&flat(&da.into_dyn()), &flat(&db.into_dyn())), "{what}: draws");
}

fn replacements_equal_a_store_built_with_the_new_values(n: usize, metrics: usize, with_yvar: bool) {
    let dirs = [TempDir::new().unwrap(), TempDir::new().unwrap()];
    let old = Data::new(n, metrics, with_yvar);
    let rows = [0, 3, n / 2, n - 1];
    let new = old.with_new_outputs(&rows);
    let queries = new.x.select(Axis(0), &[0, 3, 5, n / 2, n - 1]);
    let mut model = old.build(dirs[0].path());
    let mut built = new.build(dirs[1].path());
    replace(&mut model, &old, &rows[..1]).unwrap();
    replace(&mut model, &new, &rows).unwrap();
    assert_same_posterior(&model, &built, &queries, "open");
    let more = Data::new(2 * n, metrics, with_yvar);
    let tail = |a: &Array2<f64>| a.slice(s![n.., ..]).to_owned();
    let (x, y, yvar) = (tail(&more.x), tail(&more.y), more.yvar.as_ref().map(tail));
    for m in [&mut model, &mut built] {
        m.add(&x.view(), &y.view(), yvar.as_ref().map(|v| v.view()).as_ref()).unwrap();
    }
    assert_same_posterior(&model, &built, &queries, "after merges");
    drop(model);
    let model = EpistemicNearestNeighbors::open(dirs[0].path()).unwrap();
    assert_same_posterior(&model, &built, &queries, "reopened");
}

#[test]
fn replacing_in_a_scanned_store_equals_building_it_anew() {
    replacements_equal_a_store_built_with_the_new_values(200, 1, true);
    replacements_equal_a_store_built_with_the_new_values(200, 3, false);
}

#[test]
fn replacing_in_an_indexed_store_equals_building_it_anew() {
    replacements_equal_a_store_built_with_the_new_values(1200, 1, false);
}

#[test]
fn replacing_in_an_indexed_store_with_several_metrics_equals_building_it_anew() {
    replacements_equal_a_store_built_with_the_new_values(1200, 3, true);
}

#[test]
fn a_rejected_replacement_leaves_the_store_and_its_format_version_alone() {
    let dir = TempDir::new().unwrap();
    let data = Data::new(20, 1, false);
    let mut model = data.build(dir.path());
    let version = |dir: &Path| std::fs::read_to_string(dir.join("store_identity.json")).unwrap();
    let before = version(dir.path());
    let mut bad = data.with_new_outputs(&[4]);
    bad.y[[4, 0]] = f64::NAN;
    assert!(replace(&mut model, &bad, &[4]).is_err());
    assert!(model.replace_rows(&[20], &RowOutputs { y: ndarray::array![[1.0]].view(), yvar: None, num_trials: None }).is_err());
    assert_eq!(model.rows().row_y(4).unwrap(), data.y.row(4));
    assert_eq!(version(dir.path()), before);
    replace(&mut model, &data.with_new_outputs(&[4]), &[4]).unwrap();
    assert!(version(dir.path()).contains("\"version\":3"), "earlier builds must refuse the store");
}

#[test]
fn moments_lost_in_an_interrupted_replacement_are_summed_again_on_open() {
    let dir = TempDir::new().unwrap();
    let data = Data::new(300, 2, false);
    let mut model = data.build(dir.path());
    replace(&mut model, &data.with_new_outputs(&[7]), &[7]).unwrap();
    let (scale, mean) = (model.y_scale().clone(), model.moments().mean(model.families()).unwrap());
    drop(model);
    std::fs::remove_file(dir.path().join(Y_MOMENTS_FILE)).unwrap();
    let model = EpistemicNearestNeighbors::open(dir.path()).unwrap();
    let error = concatenate![Axis(0), model.y_scale() - &scale, model.moments().mean(model.families()).unwrap() - &mean];
    assert!(error.iter().all(|e| e.abs() < 1e-12), "{error}");
}

#[test]
fn the_metric_is_learned_from_replaced_values_in_open_and_reopened_models() {
    let d = 3;
    let mut rng = StdRng::seed_from_u64(3);
    let x = Array2::from_shape_simple_fn((400, d), || rng.random::<f64>());
    let depends_on = |dim: usize| x.column(dim).mapv(|v| (6.0 * v).sin()).insert_axis(Axis(1));
    let (old, new) = (depends_on(0), depends_on(2));
    let weights = |first_y: &Array2<f64>, replaced: bool, reopened: bool| {
        let dir = TempDir::new().unwrap();
        let layout = EnnLayout::new(dir.path(), true).unwrap();
        let mut model = EpistemicNearestNeighbors::new_empty(d, 1, layout).unwrap();
        model.metric_configure(Some(1e9), None, None).unwrap();
        model.add(&x.slice(s![..300, ..]), &first_y.slice(s![..300, ..]), None).unwrap();
        if replaced {
            let rows: Vec<usize> = (0..300).collect();
            let outputs = RowOutputs { y: new.slice(s![..300, ..]), yvar: None, num_trials: None };
            model.replace_rows(&rows, &outputs).unwrap();
        }
        if reopened {
            drop(model);
            model = EpistemicNearestNeighbors::open(dir.path()).unwrap();
        }
        model.metric_configure(Some(1.000_001), None, None).unwrap();
        model.auto_metric.as_mut().unwrap().refit_on_next_row();
        model.add(&x.slice(s![300.., ..]), &new.slice(s![300.., ..]), None).unwrap();
        model.metric_weights().unwrap().to_vec()
    };
    let expected = weights(&new, false, false);
    assert!(expected[2] > 10.0 * expected[0], "precondition: the new values are learned, {expected:?}");
    assert_eq!(weights(&old, true, false), expected);
    assert_eq!(weights(&old, true, true), expected);
}
