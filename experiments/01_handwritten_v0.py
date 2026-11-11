"""Experiment 1: score the two hand-written adders exactly as first written.

The designs (frequencies, phase counts) were fixed in gbh/handwritten.py before
this script was run for the first time. The first run's output is kept in
results/01_v0_first_run.json and is never overwritten.
"""
import os
import time

import numpy as np

from common import RESULTS, WEIGHTS, save_json, stamp
from gbh import evaluate
from gbh.handwritten import V0_FREQS, V0_P, adder_clock, adder_pizza, worst_alignment

p = V0_P
x, y = np.divmod(np.arange(p * p), p)
table = ((x + y) % p).reshape(p, p)

out = {"when": stamp(), "p": p, "freqs": list(V0_FREQS), "ideal_runner_up_ratio": worst_alignment(p, V0_FREQS), "nets": {}}
for name, build in [("pizza", adder_pizza), ("clock", adder_clock)]:
    t0 = time.perf_counter()
    net = build()
    build_ms = 1e3 * (time.perf_counter() - t0)
    r = evaluate(net, table)
    r.update(
        note=net.note,
        hidden_neurons=net.n_hidden_neurons,
        params_total=net.n_params,
        params_nonzero=net.n_nonzero,
        build_ms=build_ms,
        labels_used=0,
        gradient_steps=0,
    )
    out["nets"][name] = r
    net.save(os.path.join(WEIGHTS, f"handwritten_v0_{name}_p{p}.npz"))
    print(f"{name:6s} acc={r['acc']:.6f} wrong={r['n_wrong']}/{r['n']} min_margin={r['min_margin']:.4f} "
          f"neurons={r['hidden_neurons']} nonzero={r['params_nonzero']} build={build_ms:.1f}ms")

first = os.path.join(RESULTS, "01_v0_first_run.json")
if not os.path.exists(first):
    save_json("01_v0_first_run.json", out)
save_json("01_v0.json", out)
