use std::sync::{Mutex, OnceLock};
use std::thread;

const MIN_THREAD_WORK_NS: usize = 100_000;
const THREADS_ENV: &str = "RAYON_NUM_THREADS";

#[derive(Clone, Copy)]
pub(crate) enum ThreadLimit {
    IdleCpus,
    #[cfg(test)]
    AtMost(usize),
}

impl ThreadLimit {
    fn count(self) -> usize {
        match self {
            Self::IdleCpus => idle_cpus(available_threads(), running_tasks()),
            #[cfg(test)]
            Self::AtMost(n) => n,
        }
    }
}

pub(crate) fn worthwhile_threads(num_queries: usize, query_ns: usize, limit: ThreadLimit) -> usize {
    let by_work = (num_queries.saturating_mul(query_ns) / MIN_THREAD_WORK_NS).min(num_queries);
    if by_work < 2 {
        return 1;
    }
    by_work.min(limit.count()).max(1)
}
fn idle_cpus(available: usize, running: Option<usize>) -> usize {
    available.saturating_sub(running.unwrap_or(1).saturating_sub(1))
}

fn running_tasks() -> Option<usize> {
    parse_running(&std::fs::read_to_string("/proc/loadavg").ok()?)
}

fn parse_running(loadavg: &str) -> Option<usize> {
    loadavg.split_whitespace().nth(3)?.split_once('/')?.0.parse().ok()
}

fn requested_threads(setting: Option<&str>) -> Option<usize> {
    setting?.trim().parse().ok().filter(|&n| n > 0)
}

pub(crate) fn available_threads() -> usize {
    static AVAILABLE: OnceLock<usize> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        requested_threads(std::env::var(THREADS_ENV).ok().as_deref())
            .unwrap_or_else(|| thread::available_parallelism().map_or(1, usize::from))
    })
}
pub(crate) fn map_chunks<T: Send, R: Send>(
    items: &mut [T],
    threads: usize,
    run: impl Fn(usize, &mut [T]) -> R + Sync,
) -> Vec<R> {
    if threads <= 1 || items.len() <= 1 {
        return vec![run(0, items)];
    }
    let chunk_len = items.len().div_ceil(threads);
    let queue = Mutex::new(items.chunks_mut(chunk_len).enumerate());
    let take = || queue.lock().expect("taking a chunk cannot panic").next();
    let work = || {
        let mut done = Vec::new();
        while let Some((i, chunk)) = take() {
            done.push((i, run(i * chunk_len, chunk)));
        }
        done
    };
    let mut done = thread::scope(|scope| {
        let spawned: Vec<_> =
            (1..threads).map_while(|_| thread::Builder::new().spawn_scoped(scope, work).ok()).collect();
        let mut done = work();
        for handle in spawned {
            done.extend(handle.join().unwrap_or_else(|panic| std::panic::resume_unwind(panic)));
        }
        done
    });
    done.sort_unstable_by_key(|&(i, _)| i);
    done.into_iter().map(|(_, result)| result).collect()
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;
    use std::sync::Barrier;

    use super::*;

    #[test]
    fn threads_are_limited_by_the_machine_the_work_and_the_number_of_queries() {
        let threads = |queries, ns, limit| worthwhile_threads(queries, ns, ThreadLimit::AtMost(limit));
        assert_eq!(threads(0, 10_000, 8), 1);
        assert_eq!(threads(19, 10_000, 8), 1);
        assert_eq!(threads(20, 10_000, 8), 2);
        assert_eq!(threads(10_000, 10_000, 8), 8);
        assert_eq!(threads(3, 1_000_000, 8), 3);
        assert_eq!(threads(1_000, 1, 8), 1);
        assert_eq!(threads(1_000, 10_000, 1), 1);
        assert_eq!(threads(1_000, 10_000, 0), 1);
    }

    #[test]
    fn tasks_running_elsewhere_reduce_the_idle_cpus() {
        assert_eq!(parse_running("2.75 3.47 3.76 5/1043 2331153\n"), Some(5));
        for unreadable in ["", "2.75 3.47 3.76", "1 1 1 x/3 7"] {
            assert_eq!(parse_running(unreadable), None, "{unreadable:?}");
        }
        assert_eq!(idle_cpus(4, Some(1)), 4);
        assert_eq!(idle_cpus(4, Some(3)), 2);
        assert_eq!(idle_cpus(4, Some(9)), 0);
        assert_eq!(idle_cpus(4, Some(0)), 4);
        assert_eq!(idle_cpus(4, None), 4);
    }

    #[test]
    fn the_thread_setting_must_be_a_positive_number() {
        assert_eq!(requested_threads(Some(" 3 ")), Some(3));
        for ignored in [None, Some("0"), Some(""), Some("many"), Some("-1")] {
            assert_eq!(requested_threads(ignored), None, "{ignored:?}");
        }
        assert!(available_threads() > 0);
    }

    #[test]
    fn chunks_cover_every_item_once_and_results_come_back_in_order() {
        for (total, threads) in [(0, 1), (0, 3), (1, 4), (10, 3), (12, 4), (2, 4)] {
            let mut items = vec![0; total];
            let firsts = map_chunks(&mut items, threads, |first, chunk| {
                for (i, v) in chunk.iter_mut().enumerate() {
                    *v += first + i + 1;
                }
                first
            });
            assert_eq!(items, (1..=total).collect::<Vec<_>>());
            assert!(firsts.len() <= threads && firsts.is_sorted(), "{total} items, {threads} threads: {firsts:?}");
        }
    }

    #[test]
    fn chunks_run_at_the_same_time_and_one_thread_means_the_caller() {
        let all_running = Barrier::new(3);
        let ids = map_chunks(&mut [(); 3], 3, |_, _| {
            all_running.wait();
            thread::current().id()
        });
        assert_eq!(ids.iter().collect::<HashSet<_>>().len(), 3);
        assert!(ids.contains(&thread::current().id()));
        assert_eq!(map_chunks(&mut [(); 3], 1, |_, _| thread::current().id()), [thread::current().id()]);
    }

    #[test]
    #[should_panic(expected = "a chunk failed")]
    fn a_panic_in_a_chunk_reaches_the_caller() {
        map_chunks(&mut [(); 2], 2, |first, _| assert!(first == 0, "a chunk failed"));
    }
}
