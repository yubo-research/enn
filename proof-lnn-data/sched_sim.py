import math
import sys

F, L0CAP, RATE, STEP, SUB = 8, 64, 8, 2048, 131072


def depth(n):
    d = 4
    while d < 13:
        if (1 << d) * (SUB // 2) >= n:
            return d
        d += 1
    return 13


class Job:
    def __init__(s, lvl, n):
        s.lvl, s.n, s.credit = lvl, n, 0
        if n <= SUB:
            s.steps = [n]
        else:
            p = depth(n)
            b = n / (1 << p)
            s.steps = [STEP] * math.ceil(n / STEP) + [max(512, b)] * (1 << p) + [512]
        s.i = 0


def start_jobs(levels, jobs):
    for l in range(len(levels)):
        if len(levels[l]) >= F and not any(j.lvl == l for j in jobs):
            ins = levels[l][:F]
            del levels[l][:F]
            jobs.append(Job(l, sum(ins)))


def finish(levels, jobs, j):
    jobs.remove(j)
    while len(levels) <= j.lvl + 1:
        levels.append([])
    levels[j.lvl + 1].append(j.n)


def step_once(levels, jobs):
    start_jobs(levels, jobs)
    elig = [j for j in jobs if j.credit >= STEP]
    if not elig:
        return 0
    j = max(elig, key=lambda j: j.credit)
    w = j.steps[j.i]
    j.i += 1
    j.credit = max(0, j.credit - w)
    if j.i == len(j.steps):
        finish(levels, jobs, j)
    return 1


def runs_per_level(levels, jobs):
    return [len(l) + sum(F for j in jobs if j.lvl == i) for i, l in enumerate(levels)]


def report_line(row, per, max_per_level, max_runs, jobs):
    L = sum(1 for l in per if l)
    print(
        f"N={row:>10} levels_nonempty={L} runs={sum(per)} max_runs_per_level_so_far={max_per_level} max_runs_so_far={max_runs} active_jobs={len(jobs)}",
        flush=True,
    )


def next_mark(nxt):
    return nxt * 3 if str(nxt)[0] == "1" else nxt * 10 // 3


def run(N, report):
    levels, jobs, l0 = [[]], [], 0
    max_per_level, max_runs, nxt = 0, 0, 1
    for row in range(1, N + 1):
        l0 += 1
        if l0 >= L0CAP:
            levels[0].append(l0)
            l0 = 0
        start_jobs(levels, jobs)
        for j in jobs:
            j.credit += RATE
        step_once(levels, jobs)
        per = runs_per_level(levels, jobs)
        max_per_level = max(max_per_level, max(per))
        max_runs = max(max_runs, sum(per))
        if row == nxt:
            report_line(row, per, max_per_level, max_runs, jobs)
            nxt = next_mark(nxt)
    return max_per_level, max_runs


if __name__ == "__main__":
    run(int(float(sys.argv[1])), True)
