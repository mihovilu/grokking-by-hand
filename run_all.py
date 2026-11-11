"""Reproduce everything.

    python run_all.py            hand-written experiments only (numpy, about two minutes on a laptop)
    python run_all.py --train    also the trained baselines (PyTorch; two to three hours on one RTX 3090 Ti)

The numpy-only pass needs the trained weights in weights/ for experiments 4 and 6;
they are included in the repository and are rewritten by `--train`.
"""
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
EXP = os.path.join(HERE, "experiments")
train = "--train" in sys.argv


def run(script, *args):
    print(f"\n=== {script} {' '.join(args)}", flush=True)
    subprocess.run([sys.executable, os.path.join(EXP, script), *args], check=True, cwd=HERE)


run("01_handwritten_v0.py")
if train:
    run("02_train_baselines.py", "all")
run("04_circuit_comparison.py")
run("05_size_frontier.py")
run("06_robustness.py")
run("07_scaling.py")
if train:
    run("07_scaling.py", "train")
run("08_operations_handwritten.py")
if train:
    for arch in ("mlp1", "mlpdeep", "transformer", "transformer_long"):
        run("09_train_operations.py", arch)
run("make_tables.py")
run("make_figures.py")
