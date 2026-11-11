"""Experiment 6: which weights survive damage better, hand-written or trained?

  noise        : add Gaussian noise to every weight, sigma relative to that layer's RMS weight
  quantisation : round every weight tensor to L evenly spaced levels (L = 2 means sign only)

Hand-written nets: pizza (49 neurons), clock (175) and a width-matched one (504 neurons).
Trained nets: the five grokked MLPs from experiment 2 (512 neurons).
"""
import os

import numpy as np

from common import WEIGHTS, save_json, stamp
from gbh import Net, evaluate
from gbh.handwritten import V0_P, adder, adder_clock, adder_pizza, diag_phases

p = V0_P
x, y = np.divmod(np.arange(p * p), p)
table = ((x + y) % p).reshape(p, p)

hand = {
    "hand-written pizza (49)": adder_pizza(),
    "hand-written clock (175)": adder_clock(),
    "hand-written wide (504)": adder(p, np.arange(1, 57), diag_phases(9)),
}
trained = [Net.load(os.path.join(WEIGHTS, f"trained_mlp512_p{p}_frac0.3_seed{s}.npz")) for s in range(5)]


def noisy(net, sigma, rng):
    out = []
    for W, b in net.layers:
        rms = np.sqrt((W**2).mean())
        out.append((W + sigma * rms * rng.standard_normal(W.shape), b + (sigma * rms * rng.standard_normal(b.shape) if np.any(b) else 0.0)))
    return Net(out)


def quantise_tensor(W, levels):
    if not np.any(W):
        return W
    if levels == 2:  # sign only, one shared magnitude
        return np.sign(W) * np.abs(W).mean()
    m = np.abs(W).max()
    half = (levels - 1) / 2  # odd number of levels, zero included
    return np.round(W / m * half) / half * m


def quantised(net, levels):
    return Net([(quantise_tensor(W, levels), quantise_tensor(b, levels)) for W, b in net.layers])


def acc(net):
    return evaluate(net, table, chunk=16384)["acc"]


SIGMAS = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0)
LEVELS = (2, 3, 5, 7, 15, 31, 255)
out = {"when": stamp(), "p": p, "sigmas": SIGMAS, "levels": LEVELS, "noise": {}, "quant": {}}
rng = np.random.default_rng(0)
for name, net in hand.items():
    out["noise"][name] = [[acc(noisy(net, s, rng)) for _ in range(10)] for s in SIGMAS]
    out["quant"][name] = [[acc(quantised(net, L))] for L in LEVELS]
    print(name, "noise:", [round(float(np.mean(a)), 3) for a in out["noise"][name]], "quant:", [round(a[0], 3) for a in out["quant"][name]], flush=True)
out["noise"]["trained (512)"] = [[acc(noisy(net, s, rng)) for net in trained for _ in range(2)] for s in SIGMAS]
out["quant"]["trained (512)"] = [[acc(quantised(net, L)) for net in trained] for L in LEVELS]
print("trained noise:", [round(float(np.mean(a)), 3) for a in out["noise"]["trained (512)"]],
      "quant:", [round(float(np.mean(a)), 3) for a in out["quant"]["trained (512)"]])
save_json("06_robustness.json", out)
