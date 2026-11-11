"""Experiment 9: can training learn the nine operations that were hand-written in experiment 8?

Three trained baselines, p = 97, AdamW lr 1e-3, weight decay 1.0, full batch:
  mlp1        : one hidden layer of 512 (same family as the one-module hand-written nets)
  mlpdeep     : three hidden layers of 512
  transformer : 2 layers, width 128, 4 heads (the architecture family of Power et al.)
at 50% and 80% of the table. Budgets: 40,000 steps for the MLPs, 10,000 for the transformer.
`transformer_long` then repeats, with 40,000 steps, every transformer run at 80% that ended
unsolved and every run at 50% that ended unsolved but above 5% held-out accuracy.

Usage: python experiments/09_train_operations.py mlp1|mlpdeep|transformer|transformer_long [--fresh]
Results are written after every run. An interrupted sweep resumes where it stopped
unless --fresh is given.
"""
import os
import sys

from common import RESULTS, load_json, save_json, stamp
from gbh.ops import tables
from gbh.train import DEVICE, train

arch = sys.argv[1]
CFG = {
    "mlp1": dict(arch="mlp", hidden=(512,), steps=40000, seeds=(0, 1)),
    "mlpdeep": dict(arch="mlp", hidden=(512, 512, 512), steps=40000, seeds=(0,)),
    # 10,000 full-batch steps = 10,000 epochs, about the budget of Power et al. (1e5 steps of batch 512 at 50% data)
    "transformer": dict(arch="transformer", hidden=(), steps=10000, seeds=(0,)),
    # second pass with the MLPs' budget of 40,000 steps: every transformer run at 80% of the table
    # that ended unsolved, and every run at 50% that ended unsolved but above 5% held-out accuracy
    "transformer_long": dict(arch="transformer", hidden=(), steps=40000, seeds=(0,)),
}[arch]
p = 97
T = tables(p)
only = None
if arch == "transformer_long":
    only = {(r["op"], r["frac"]) for r in load_json("09_trained_ops_transformer.json")["runs"]
            if r["solved_at"] is None and (r["frac"] == 0.8 or r["best_test_acc"] > 0.05)}
    print("long runs for:", sorted(only), flush=True)
out_name = f"09_trained_ops_{arch}.json"
runs = []
if os.path.exists(os.path.join(RESULTS, out_name)) and "--fresh" not in sys.argv:  # resume an interrupted sweep
    prev = load_json(out_name)
    if prev.get("steps_budget") == CFG["steps"] and prev.get("hidden") == list(CFG["hidden"]):
        runs = prev["runs"]
        print(f"resuming: {len(runs)} runs already in results/{out_name}", flush=True)
done = {(r["op"], r["frac"], r["seed"]) for r in runs}
for frac in (0.5, 0.8):
    for name, (table, mask) in T.items():
        for seed in CFG["seeds"]:
            if (name, frac, seed) in done or (only is not None and (name, frac) not in only):
                continue
            h, _ = train(table, mask, frac=frac, seed=seed, arch=CFG["arch"], hidden=CFG["hidden"], steps=CFG["steps"],
                         log_every=100, stop_after_solved=500)
            runs.append({"op": name, "frac": frac, "seed": seed, "labels": h["n_train"], "solved_at": h["solved_at"],
                         "final_test_acc": h["final_test_acc"], "best_test_acc": h["best_test_acc"],
                         "final_train_acc": h["final_train_acc"], "steps_run": h["steps_run"], "seconds": h["seconds"],
                         "n_params": h["n_params"], "test_acc_curve": h["test_acc"][::5], "steps_curve": h["step"][::5]})
            print(f"{arch:11s} frac {frac} {name:28s} seed {seed}: solved {h['solved_at']} best test {h['best_test_acc']:.4f} "
                  f"train {h['final_train_acc']:.3f} steps {h['steps_run']} ({h['seconds']:.0f}s)", flush=True)
            save_json(out_name, {"when": stamp(), "p": p, "device": DEVICE, "lr": 1e-3, "wd": 1.0,
                                                      "steps_budget": CFG["steps"], "hidden": list(CFG["hidden"]), "runs": runs})
