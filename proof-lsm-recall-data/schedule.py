L0_CAP, FAN_IN, DISK_MERGE, MEM_MERGE = 64, 8, 2, 4


def memory_run_rows(d, m=1):
    return min(16_384, (4 << 20) // ((4 + 2 * d + 8 * m) + 8 * d))


def level_for_rows(rows):
    units = rows // L0_CAP
    if units <= 1:
        return 0
    lvl = 0
    while units >= FAN_IN:
        units //= FAN_IN
        lvl += 1
    return lvl


def merge_once(levels, mem):
    for lvl in sorted(levels):
        runs = levels[lvl]
        merged = sum(runs)
        need = DISK_MERGE if (max(runs, default=0) > mem or merged > mem) else MEM_MERGE
        if len(runs) >= need:
            levels[lvl] = []
            out = max(level_for_rows(merged), lvl)
            levels.setdefault(out, []).append(merged)
            return True
    return False


def runs_at(n, d, m=1, work_rate=32, sync=False):
    if not sync:
        return _runs_async(n, d, m, work_rate)
    mem = memory_run_rows(d, m)
    levels = {}
    flushes, l0 = divmod(n, L0_CAP)
    for _ in range(flushes):
        levels.setdefault(0, []).append(L0_CAP)
        while merge_once(levels, mem):
            pass
    runs = sorted((r for v in levels.values() for r in v), reverse=True)
    return runs, l0


def _runs_async(n, d, m, work_rate):
    mem = memory_run_rows(d, m)
    levels, jobs = {}, []

    def start_ready(now):
        for lvl in sorted(levels):
            runs = levels[lvl]
            if not runs or any(j[1] == lvl for j in jobs):
                continue
            merged = sum(runs)
            need = DISK_MERGE if (max(runs) > mem or merged > mem) else MEM_MERGE
            if len(runs) >= need:
                levels[lvl] = []
                jobs.append(
                    [
                        now + -(-merged // work_rate),
                        lvl,
                        runs,
                        max(level_for_rows(merged), lvl),
                    ]
                )

    def finish(now):
        done = sorted((j for j in jobs if j[0] <= now), key=lambda j: j[0])
        for j in done:
            jobs.remove(j)
            levels.setdefault(j[3], []).append(sum(j[2]))
        return bool(done)

    flushes, l0 = divmod(n, L0_CAP)
    for f in range(1, flushes + 1):
        now = f * L0_CAP
        finish(now)
        levels.setdefault(0, []).append(L0_CAP)
        start_ready(now)
        while finish(now):
            start_ready(now)
    finish(n)
    runs = [r for v in levels.values() for r in v] + [r for j in jobs for r in j[2]]
    return sorted(runs, reverse=True), l0


if __name__ == "__main__":
    for d in (10, 100):
        for n in (1e4, 3e4, 1e5, 3e5, 1e6, 3e6, 1e7):
            runs, l0 = runs_at(int(n), d)
            mem = memory_run_rows(d)
            print(d, f"{n:.0e}", len(runs), sum(r > mem for r in runs), runs[:6], l0)


EXACT_MAX = 200_000_000


def runs_scaled(n, d, m=1):
    if n <= EXACT_MAX:
        return runs_at(n, d, m)
    s = 0
    while n // 8**s > EXACT_MAX:
        s += 1
    base, l0 = runs_at(n // 8**s, d, m)
    mem = memory_run_rows(d, m)
    return sorted(
        [r * 8**s for r in base if r > mem] + [r for r in base if r <= mem],
        reverse=True,
    ), l0
