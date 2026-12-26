use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

pub const FIT_EVERY_CHANGE_MAX_ROWS: usize = 100;
pub const FIT_GROWTH: f64 = 1.3;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct DataVersion {
    pub(crate) rows: usize,
    pub(crate) replacements: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct FitSchedule {
    fitted: Option<DataVersion>,
}

impl FitSchedule {
    pub(crate) fn is_due(&self, now: DataVersion) -> bool {
        let Some(fitted) = self.fitted else {
            return true;
        };
        if now.rows <= FIT_EVERY_CHANGE_MAX_ROWS {
            return now != fitted;
        }
        now.rows < fitted.rows || now.rows >= rows_after_growth(fitted.rows)
    }

    pub(crate) fn record_fit(&mut self, at: DataVersion) {
        self.fitted = Some(at);
    }
}

fn rows_after_growth(rows: usize) -> usize {
    (FIT_GROWTH * rows as f64).ceil() as usize
}

#[derive(Debug)]
pub(crate) struct StoreChanges {
    store: u64,
    replacements: u64,
}

impl StoreChanges {
    pub(crate) fn of_new_store() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        Self {
            store: NEXT.fetch_add(1, Ordering::Relaxed),
            replacements: 0,
        }
    }

    pub(crate) fn store(&self) -> u64 {
        self.store
    }

    pub(crate) fn note_replacement(&mut self) {
        self.replacements += 1;
    }

    pub(crate) fn version(&self, rows: usize) -> DataVersion {
        DataVersion {
            rows,
            replacements: self.replacements,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(rows: usize) -> DataVersion {
        DataVersion {
            rows,
            replacements: 0,
        }
    }

    fn fitted_at(rows: usize) -> FitSchedule {
        let mut schedule = FitSchedule::default();
        schedule.record_fit(at(rows));
        schedule
    }

    #[test]
    fn a_fit_is_due_after_any_change_up_to_100_rows_and_after_30_percent_growth_beyond() {
        for rows in [0, 1, 100, 101, 1_000_000] {
            assert!(FitSchedule::default().is_due(at(rows)), "never fitted, {rows} rows");
            assert!(!fitted_at(rows).is_due(at(rows)), "nothing new at {rows} rows");
        }
        for (fitted, now, due) in [
            (1, 2, true),
            (98, 99, true),
            (99, 100, true),
            (100, 101, false),
            (100, 129, false),
            (100, 130, true),
            (90, 101, false),
            (90, 116, false),
            (90, 117, true),
            (10, 101, true),
            (1_000, 1_299, false),
            (1_000, 1_300, true),
            (1_001, 1_301, false),
            (1_001, 1_302, true),
            (500, 50, true),
            (500, 200, true),
        ] {
            assert_eq!(fitted_at(fitted).is_due(at(now)), due, "fitted at {fitted}, now {now}");
        }
    }

    #[test]
    fn one_row_at_a_time_gives_a_fit_per_row_and_then_geometric_spacing() {
        let mut schedule = FitSchedule::default();
        let mut fits = Vec::new();
        for rows in 1..=1_000 {
            if schedule.is_due(at(rows)) {
                schedule.record_fit(at(rows));
                fits.push(rows);
            }
        }
        assert_eq!(fits[..100], (1..=100).collect::<Vec<_>>()[..]);
        assert_eq!(fits[100..], [130, 169, 220, 286, 372, 484, 630, 819]);
    }

    #[test]
    fn replaced_values_count_as_a_change_only_up_to_100_rows() {
        for (rows, due) in [(100, true), (101, false)] {
            let mut changes = StoreChanges::of_new_store();
            let mut schedule = FitSchedule::default();
            schedule.record_fit(changes.version(rows));
            changes.note_replacement();
            assert_eq!(schedule.is_due(changes.version(rows)), due, "{rows} rows");
        }
    }

    #[test]
    fn two_stores_are_told_apart() {
        assert_ne!(StoreChanges::of_new_store().store(), StoreChanges::of_new_store().store());
    }
}
