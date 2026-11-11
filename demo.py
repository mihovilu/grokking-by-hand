"""Thirty-second demo. Needs only numpy.

    python demo.py
"""
import time

import numpy as np

from gbh import evaluate
from gbh.compiler import compile_program
from gbh.handwritten import adder_pizza
from gbh.ops import PROGRAMS, tables

t0 = time.perf_counter()
p = 113
net = adder_pizza()
x, y = np.divmod(np.arange(p * p), p)
r = evaluate(net, ((x + y) % p).reshape(p, p))
print(f"(x + y) mod {p}: {r['n'] - r['n_wrong']:,} / {r['n']:,} correct  "
      f"[{net.n_hidden_neurons} neurons, {net.n_nonzero:,} non-zero weights, 0 labels, 0 gradient steps]")

p = 97
T = tables(p)
for name, program in PROGRAMS.items():
    net, info = compile_program(p, program(p))
    table, mask = T[name]
    r = evaluate(net, table, mask)
    print(f"({name}) mod {p}: {r['n'] - r['n_wrong']:,} / {r['n']:,} correct  "
          f"[{info['hidden_layers']} hidden layer{'s' if info['hidden_layers'] > 1 else ''}, {net.n_hidden_neurons} neurons]")
print(f"built and checked ten networks in {time.perf_counter() - t0:.1f} s")
