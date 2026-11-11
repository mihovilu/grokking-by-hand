"""Experiment 8: hand-write all nine modular operations of Power et al. (2022), p = 97.

Operations that are "addition in disguise" need one hidden layer. The rest are
compiled from two or three modules chained through a restoration layer.
The first run's output is kept in results/08_operations_first_run.json.
"""
import os
import time

import numpy as np

from common import RESULTS, WEIGHTS, save_json, stamp
from gbh import encode, evaluate
from gbh.compiler import compile_program, register_trace
from gbh.handwritten import lookup_net
from gbh.ops import PROGRAMS, tables

p = 97
T = tables(p)
out = {"when": stamp(), "p": p, "n_freqs": 7, "grid_M": 5, "ops": {}}
for name, prog in PROGRAMS.items():
    table, mask = T[name]
    t0 = time.perf_counter()
    steps = prog(p)
    net, info = compile_program(p, steps, n_freqs=7, M=5, note=name)
    build_ms = 1e3 * (time.perf_counter() - t0)
    r = evaluate(net, table, mask)
    # are the intermediate registers exactly one-hot?
    xs, ys = np.nonzero(mask)
    reg_err = 0.0
    for reg in register_trace(net, p, len(steps), encode(xs, ys, p)):
        reg_err = max(reg_err, float(np.abs(reg - np.round(reg)).max()), float(np.abs(reg.sum(1) - 1).max()))
    r.update(
        modules=len(steps),
        hidden_layers=info["hidden_layers"],
        widths=info["widths"],
        hidden_neurons=net.n_hidden_neurons,
        params_total=net.n_params,
        params_nonzero=net.n_nonzero,
        build_ms=build_ms,
        register_error=reg_err,
        steps=info["steps"],
    )
    out["ops"][name] = r
    safe = name.replace(" ", "").replace("/", "div").replace("^", "").replace("+", "_plus_").replace("-", "_minus_")
    net.save(os.path.join(WEIGHTS, f"handwritten_p{p}_{safe}.npz"))
    print(f"{name:28s} modules={len(steps)} hidden_layers={info['hidden_layers']} neurons={net.n_hidden_neurons:5d} "
          f"nonzero={net.n_nonzero:7d} acc={r['acc']:.6f} wrong={r['n_wrong']:5d}/{r['n']} min_margin={r['min_margin']:.3f} reg_err={reg_err:.1e}")

# the lookup-table alternative, for scale
lk = lookup_net(T["x^3 + xy^2 + y"][0])
rl = evaluate(lk, T["x^3 + xy^2 + y"][0], chunk=1024)
out["lookup"] = {"acc": rl["acc"], "hidden_neurons": lk.n_hidden_neurons, "params_nonzero": lk.n_nonzero, "params_total": lk.n_params}
print(f"lookup table net: neurons={lk.n_hidden_neurons} nonzero={lk.n_nonzero} acc={rl['acc']:.4f}")

# same compiler, other primes: is anything tuned to 97?
out["other_primes"] = {}
for q in (23, 59, 113, 199):
    Tq = tables(q)
    accs = {}
    for name, prog in PROGRAMS.items():
        net, _ = compile_program(q, prog(q), n_freqs=7, M=5)
        accs[name] = evaluate(net, *Tq[name])["acc"]
    out["other_primes"][q] = accs
    print(f"p = {q}: accuracy on the nine operations: {[round(a, 4) for a in accs.values()]}", flush=True)

first = os.path.join(RESULTS, "08_operations_first_run.json")
if not os.path.exists(first):
    save_json("08_operations_first_run.json", out)
save_json("08_operations.json", out)
