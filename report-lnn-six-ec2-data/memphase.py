import json
import sys
import tempfile
import threading
import time

sys.path[:0] = ["/home/dsweet/projects/enn", "/home/dsweet/projects/enn/src"]
from evals.harness import lnn_scaling as L


def anon_kib():
    with open("/proc/self/status") as fh:
        lines = fh.readlines()
    for line in lines:
        if line.startswith("RssAnon:"):
            return int(line.split()[1])
    return 0


peak = [0]


def sampler():
    while True:
        v = anon_kib()
        peak[0] = max(peak[0], v)
        time.sleep(0.005)


threading.Thread(target=sampler, daemon=True).start()


def wrap(cls, name):
    f = getattr(cls, name)

    def g(self, *a, **k):
        base = anon_kib()
        peak[0] = base
        t0 = time.time()
        out = f(self, *a, **k)
        print(
            json.dumps(
                {
                    "n": self.num_rows(),
                    "phase": name,
                    "start_mib": round(base / 1024, 1),
                    "peak_mib": round(peak[0] / 1024, 1),
                    "end_mib": round(anon_kib() / 1024, 1),
                    "s": round(time.time() - t0, 1),
                }
            ),
            flush=True,
        )
        return out

    setattr(cls, name, g)


for nm in ("add_to", "fit", "query"):
    wrap(L.LnNRun, nm)
orig_refit = None
pattern, d, n = sys.argv[1], int(sys.argv[2]), int(float(sys.argv[3]))
cfg = L.LnNConfig(pattern=pattern, max_n=n, num_dim=d, io_pace=0)
with tempfile.TemporaryDirectory(dir=sys.argv[4]) as wd:
    run = L.LnNRun(cfg, wd)
    for m in cfg.n_grid:
        run.checkpoint(m)
