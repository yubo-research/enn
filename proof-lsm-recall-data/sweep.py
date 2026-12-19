import json
import sys
import time

from sim import recall

out, mode, d, nq = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
for n in map(float, sys.argv[5:]):
    t = time.time()
    r3 = recall(int(n), d, nq=nq, interior=(mode == "interior"))
    r0 = recall(int(n), d, nq=nq, extra=0, interior=(mode == "interior"))
    row = {
        "mode": mode,
        "d": d,
        "n": n,
        "nq": nq,
        "recall": r3[0],
        "se": r3[1],
        "home": r0[0],
        "home_se": r0[1],
        "s": time.time() - t,
    }
    with open(out, "a") as f:
        f.write(json.dumps(row) + "\n")
