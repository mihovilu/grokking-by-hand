"""Experiment 7: scaling with the modulus p.

Hand-written: one rule for every prime, fixed in advance:
    frequencies = greedy_freqs(p, ceil(log2 p)), 7 diagonal phases.
Scored on every pair at every p, reading weight columns instead of building one-hot
inputs. (The first version scored 200,000 random pairs at p = 1601 and 3203.)

Trained (run with the argument `train`): steps and labels the MLP needs to
reach 100% test accuracy at 50% of the table, three seeds per p.
"""
import math
import sys
import time

import numpy as np

from common import save_json, stamp
from gbh import evaluate
from gbh.handwritten import adder, diag_phases, greedy_freqs

PRIMES = (11, 23, 47, 97, 113, 199, 401, 809, 1601, 3203)

if len(sys.argv) > 1 and sys.argv[1] == "train":
    from gbh.train import train

    runs = []
    for p in (23, 47, 97, 199):
        x, y = np.divmod(np.arange(p * p), p)
        table = ((x + y) % p).reshape(p, p)
        for seed in range(3):
            h, _ = train(table, frac=0.5, seed=seed, hidden=(512,), steps=40000, log_every=100, stop_after_solved=0)
            runs.append({"p": p, "seed": seed, "labels": h["n_train"], "solved_at": h["solved_at"],
                         "best_test_acc": h["best_test_acc"], "seconds": h["seconds"], "steps_run": h["steps_run"]})
            print(runs[-1], flush=True)
    save_json("07_scaling_trained.json", {"when": stamp(), "frac": 0.5, "runs": runs})
else:
    rows = []
    for p in PRIMES:
        nK = math.ceil(math.log2(p))
        t0 = time.perf_counter()
        K = greedy_freqs(p, nK)
        net = adder(p, K, diag_phases(7))
        build_s = time.perf_counter() - t0
        xs, ys = np.divmod(np.arange(p * p), p)
        table = ((xs + ys) % p).reshape(p, p)
        t0 = time.perf_counter()
        r = evaluate(net, table, columns=True, chunk=2048)
        score_s = time.perf_counter() - t0
        rows.append({"p": p, "n_freqs": nK, "freqs": list(K), "neurons": net.n_hidden_neurons, "params_nonzero": net.n_nonzero,
                     "acc": r["acc"], "n_wrong": r["n_wrong"], "n_scored": r["n"], "exhaustive": r["n"] == p * p,
                     "min_margin": r["min_margin"], "min_rel_margin": r["min_rel_margin"],
                     "build_seconds": build_s, "score_seconds": score_s, "lookup_neurons": p * p, "lookup_params_nonzero": 4 * p * p})
        print(rows[-1], flush=True)
    save_json("07_scaling_handwritten.json", {"when": stamp(), "rule": "greedy_freqs(p, ceil(log2 p)), 7 diagonal phases", "rows": rows})
