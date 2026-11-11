"""Experiment 4: did training find the circuit that was written by hand?

For the five trained nets from experiment 2 (30% of the table, grokked):
  1. read each hidden neuron as (frequency, phase) on input a, input b and the output
  2. test the phase law predicted by the hand-written family: phase_out = phase_a + phase_b
  3. rebuild the net from nothing but those fitted waves and score it
The hand-written nets go through the same code as a check on the method.
"""
import os

import numpy as np

from common import WEIGHTS, save_json, stamp
from gbh import Net, evaluate
from gbh.analysis import idealise, read_circuit, squareness, summarise, wrap
from gbh.handwritten import V0_P, adder_clock, adder_pizza

p = V0_P
x, y = np.divmod(np.arange(p * p), p)
table = ((x + y) % p).reshape(p, p)

out = {"when": stamp(), "p": p, "nets": {}}
nets = {"hand-written pizza": adder_pizza(), "hand-written clock": adder_clock()}
for seed in range(5):
    nets[f"trained seed {seed}"] = Net.load(os.path.join(WEIGHTS, f"trained_mlp512_p{p}_frac0.3_seed{seed}.npz"))

for name, net in nets.items():
    c = read_circuit(net, p)
    s = summarise(c)
    s["acc_original"] = evaluate(net, table)["acc"]
    s["acc_rebuilt_from_cosines"] = evaluate(idealise(net, p, c, "cos"), table)["acc"]
    s["acc_rebuilt_cosines_phase_law_imposed"] = evaluate(idealise(net, p, c, "cos", impose_phase_law=True), table)["acc"]
    s["acc_rebuilt_square_wave_inputs"] = evaluate(idealise(net, p, c, "square"), table)["acc"]
    s["acc_rebuilt_cosines_no_offsets"] = evaluate(idealise(net, p, c, "cos", keep_means=False), table)["acc"]
    s["input_weight_correlation"] = squareness(net, p, c)
    out["nets"][name] = s
    if name in ("trained seed 0", "hand-written clock"):
        al = c["alive"] & (c["ka"] == c["kb"]) & (c["kb"] == c["kc"])
        s["neurons_for_plot"] = {
            "freq": c["ka"][al].tolist(),
            "phase_sum": wrap(c["pa"] + c["pb"])[al].tolist(),
            "phase_out": c["pc"][al].tolist(),
            "phase_a": c["pa"][al].tolist(),
            "phase_b": c["pb"][al].tolist(),
        }
        k = int(np.bincount(c["ka"][al]).argmax())
        i = int(np.nonzero(al & (c["ka"] == k))[0][0])
        s["example_neuron"] = {"freq": k, "w_a": net.layers[0][0][i, :p].tolist(), "w_b": net.layers[0][0][i, p:].tolist(),
                               "w_out": net.layers[1][0][:, i].tolist()}
    print(f"{name:20s} alive {s['alive']:3d}/{s['neurons']:3d}  same-freq {s['same_frequency_frac']:.3f}  "
          f"phase-law |resid| median {s['phase_law_abs_residual_median_rad']:.3f} rad  freqs {s['frequencies_used']}\n"
          f"{'':20s} acc: original {s['acc_original']:.4f}  cosines {s['acc_rebuilt_from_cosines']:.4f}  "
          f"+phase law {s['acc_rebuilt_cosines_phase_law_imposed']:.4f}  square inputs {s['acc_rebuilt_square_wave_inputs']:.4f}  "
          f"corr cos/square {s['input_weight_correlation']['a']}", flush=True)
save_json("04_circuit.json", out)
