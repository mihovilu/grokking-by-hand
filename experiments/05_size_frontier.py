"""Experiment 5: how small can the hand-written adder be, and does the theory predict where it breaks?

The derivation says the number of phases M decides which unwanted harmonics of
the ReLU leak into the read-out:
  diagonal ("pizza") phases: M = 1, 2, 4 must fail, M = 3 leaks the first harmonic,
                             M = 6 leaks more than M = 5, odd M >= 5 are clean.
Those predictions were written down before this script was run.

For each layout, M and number of frequencies we score (a) 20 random frequency
sets and (b) the greedy set. All 12,769 pairs, p = 113.
"""
import numpy as np

from common import save_json, stamp
from gbh import evaluate
from gbh.handwritten import V0_P, adder, diag_phases, greedy_freqs, grid_phases

p = V0_P
x, y = np.divmod(np.arange(p * p), p)
table = ((x + y) % p).reshape(p, p)
rng = np.random.default_rng(0)
N_RANDOM = 20
cells = []
for layout, phase_fn, Ms in (("pizza", diag_phases, range(1, 10)), ("clock", grid_phases, range(2, 8))):
    for M in Ms:
        for nK in range(1, 9):
            accs = []
            for _ in range(N_RANDOM):
                K = rng.choice(np.arange(1, (p - 1) // 2 + 1), size=nK, replace=False)
                accs.append(evaluate(adder(p, K, phase_fn(M)), table, chunk=16384)["acc"])
            Kg = greedy_freqs(p, nK)
            net = adder(p, Kg, phase_fn(M))
            rg = evaluate(net, table, chunk=16384)
            cells.append({
                "layout": layout, "M": M, "n_freqs": nK, "neurons": net.n_hidden_neurons, "params_nonzero": net.n_nonzero,
                "random_mean_acc": float(np.mean(accs)), "random_min_acc": float(np.min(accs)),
                "random_frac_perfect": float(np.mean(np.array(accs) == 1.0)),
                "greedy_freqs": list(Kg), "greedy_acc": rg["acc"], "greedy_min_margin": rg["min_margin"], "greedy_min_rel_margin": rg["min_rel_margin"],
            })
        print(layout, "M =", M, " greedy acc by #freqs:", [round(c["greedy_acc"], 3) for c in cells[-8:]],
              " random perfect:", [c["random_frac_perfect"] for c in cells[-8:]], flush=True)

perfect = [c for c in cells if c["greedy_acc"] == 1.0]
smallest = min(perfect, key=lambda c: (c["neurons"], c["params_nonzero"]))
robust = [c for c in cells if c["random_frac_perfect"] == 1.0]
smallest_any = min(robust, key=lambda c: c["neurons"]) if robust else None
# smallest perfect net that also keeps a usable margin (worst case >= 5% of the correct logit)
usable = [c for c in perfect if c["greedy_min_rel_margin"] >= 0.05]
smallest_usable = min(usable, key=lambda c: (c["neurons"], -c["greedy_min_rel_margin"]))
print("smallest perfect with >= 5% relative margin:", smallest_usable)
print("smallest perfect (greedy frequencies):", smallest)
print("smallest where all 20 random frequency sets are perfect:", smallest_any)
save_json("05_size_frontier.json", {"when": stamp(), "p": p, "n_random": N_RANDOM, "cells": cells,
                                    "smallest_perfect": smallest, "smallest_perfect_any_freqs": smallest_any,
                                    "smallest_perfect_usable_margin": smallest_usable})
