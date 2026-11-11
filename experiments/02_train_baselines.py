"""Experiment 2: what does training need to match the hand-written adder?

  headline : 5 seeds at 30% of the table (the classic grokking setting), full curves
  fractions: test accuracy vs number of labels, 3 seeds each
  wd       : weight-decay sweep at 30%, so the baseline is not a strawman
  hybrid   : (a) hand-written hidden layer frozen, only the read-out trained
             (b) start from the hand-written weights and keep training

Usage: python experiments/02_train_baselines.py [headline|fractions|wd|hybrid|all]
"""
import os
import sys

import numpy as np

from common import WEIGHTS, save_json, stamp
from gbh.handwritten import V0_P, adder_clock, adder_pizza
from gbh.train import DEVICE, train

p = V0_P
x, y = np.divmod(np.arange(p * p), p)
table = ((x + y) % p).reshape(p, p)
STEPS = 40000
HIDDEN = (512,)
what = sys.argv[1] if len(sys.argv) > 1 else "all"


def slim(h, keep_every=1):
    out = {k: v for k, v in h.items() if not isinstance(v, list) or k == "hidden"}
    for k in ("step", "train_acc", "test_acc", "train_loss", "test_loss"):
        out[k] = h[k][::keep_every]
    return out


if what in ("headline", "all"):
    runs = []
    for seed in range(5):
        h, net = train(table, frac=0.3, seed=seed, hidden=HIDDEN, steps=STEPS, log_every=50)
        net.save(os.path.join(WEIGHTS, f"trained_mlp512_p{p}_frac0.3_seed{seed}.npz"))
        runs.append(slim(h))
        print(f"headline seed {seed}: memorised {h['memorised_at']} solved {h['solved_at']} final test {h['final_test_acc']:.4f} ({h['seconds']:.0f}s)", flush=True)
    save_json("02_headline.json", {"when": stamp(), "p": p, "device": DEVICE, "runs": runs})

if what in ("fractions", "all"):
    runs = []
    for frac in (0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        for seed in range(3):
            h, _ = train(table, frac=frac, seed=seed, hidden=HIDDEN, steps=STEPS, log_every=100, stop_after_solved=2000)
            runs.append(slim(h, keep_every=4))
            print(f"frac {frac:.2f} seed {seed}: labels {h['n_train']} solved {h['solved_at']} final {h['final_test_acc']:.4f} best {h['best_test_acc']:.4f}", flush=True)
    save_json("02_fractions.json", {"when": stamp(), "p": p, "steps_budget": STEPS, "runs": runs})

if what in ("wd", "all"):
    runs = []
    for wd in (0.0, 0.1, 0.3, 1.0, 3.0, 10.0):
        for seed in range(2):
            h, _ = train(table, frac=0.3, seed=seed, hidden=HIDDEN, steps=STEPS, wd=wd, log_every=100)
            runs.append(slim(h, keep_every=4))
            print(f"wd {wd}: seed {seed} solved {h['solved_at']} final {h['final_test_acc']:.4f} best {h['best_test_acc']:.4f}", flush=True)
    save_json("02_weight_decay.json", {"when": stamp(), "p": p, "frac": 0.3, "runs": runs})

if what in ("hybrid", "all"):
    out = {"when": stamp(), "p": p, "frozen_features": [], "hand_init": []}
    for name, build in (("pizza", adder_pizza), ("clock", adder_clock)):
        hand = build()
        H = hand.layers[0][0].shape[0]
        # (a) keep the hand-written hidden layer, learn only the read-out from labels
        for frac in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3):
            for seed in range(3):
                init = hand.copy()
                rng = np.random.default_rng(seed)
                init.layers[1] = (rng.normal(0, 1 / np.sqrt(H), init.layers[1][0].shape), np.zeros(p))
                h, _ = train(table, frac=frac, seed=seed, hidden=(H,), steps=20000, wd=0.0, lr=1e-2, log_every=200,
                             init_net=init, freeze_first=True, stop_after_solved=1000)
                r = slim(h, keep_every=1000)
                r["features"] = name
                out["frozen_features"].append(r)
                print(f"frozen {name} frac {frac}: labels {h['n_train']} final {h['final_test_acc']:.4f} best {h['best_test_acc']:.4f}", flush=True)
        # (b) start at the hand-written solution and train with the grokking recipe
        for seed in range(3):
            h, net = train(table, frac=0.3, seed=seed, hidden=(H,), steps=20000, log_every=100, init_net=hand)
            r = slim(h, keep_every=2)
            r["init"] = name
            r["min_test_acc"] = float(np.min(h["test_acc"]))
            out["hand_init"].append(r)
            if seed == 0:
                net.save(os.path.join(WEIGHTS, f"handinit_{name}_then_trained_p{p}_seed0.npz"))
            print(f"hand-init {name} seed {seed}: min test acc during training {r['min_test_acc']:.4f} final {h['final_test_acc']:.4f}", flush=True)
    save_json("02_hybrid.json", out)
