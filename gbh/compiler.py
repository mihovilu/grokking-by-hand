"""Compose hand-written modules into one deep ReLU MLP.

A program is a list of Steps. Each Step computes a new register (a one-hot
vector over Z_p) from existing registers, using Fourier modules ("addition in
disguise") and Indicator terms (for special cases such as multiplying by zero).

Between steps the result is *restored* to an exact one-hot vector:

    onehot_c = min(1, relu((logit_c - t1) / (t2 - t1)))        (two ReLUs per class)

This is the same trick digital logic uses: as long as every wrong logit is below
t1 and every right logit above t2, the small analogue errors of one module are
erased before the next one runs, so errors do not compound with depth.

The output is an ordinary `Net`: a stack of (W, b) with ReLU in between.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .handwritten import fourier_block, greedy_freqs, grid_phases, worst_alignment
from .nets import Net

TOP_PER_NEURON = 4.0 / (3.0 * np.pi**2)  # ideal top logit = TOP_PER_NEURON * (number of neurons in the module)


@dataclass
class Fourier:
    """out sits at address f1(in1) + f2(in2) (mod n). Entries of -1 mean 'absent'."""

    in1: str
    in2: str
    n: int
    f1: np.ndarray
    f2: np.ndarray
    addr: np.ndarray


@dataclass
class Indicator:
    """logit[value] += relu(m1 . in1 + m2 . in2 + bias), clipped at 1 if saturate."""

    in1: str
    in2: str
    m1: np.ndarray
    m2: np.ndarray
    bias: float
    value: int
    saturate: bool = False


@dataclass
class Step:
    out: str
    terms: list = field(default_factory=list)


def compile_program(p: int, steps: list[Step], n_freqs: int = 7, M: int = 5, note: str = "") -> tuple[Net, dict]:
    D = 2 * p
    eye = np.eye(p)
    reps = {"x": np.hstack([eye, np.zeros((p, p))]), "y": np.hstack([np.zeros((p, p)), eye])}
    layers, info = [], {"steps": []}
    phases = grid_phases(M)

    for s, step in enumerate(steps):
        last = s == len(steps) - 1
        needed = {r for later in steps[s + 1 :] for t in later.terms for r in (t.in1, t.in2)}
        live = sorted((needed & set(reps)) - {step.out})  # registers that exist now and are read later

        rows, biases, out_cols = [], [], []  # out_cols: (class index array, column index array, weight array)
        col = 0
        rho = 0.0
        for t in step.terms:
            R1, R2 = reps[t.in1], reps[t.in2]
            if isinstance(t, Fourier):
                freqs = greedy_freqs(t.n, n_freqs)
                rho = max(rho, worst_alignment(t.n, freqs))
                Wa, Wb, Wo = fourier_block(t.n, t.f1, t.f2, t.addr, freqs, phases)
                H = Wa.shape[0]
                rows.append(Wa @ R1 + Wb @ R2)
                biases.append(np.zeros(H))
                out_cols.append((col, Wo / (TOP_PER_NEURON * H)))
                col += H
            else:
                r = (np.asarray(t.m1, float) @ R1 + np.asarray(t.m2, float) @ R2)[None, :]
                Wo = np.zeros((p, 2 if t.saturate else 1))
                Wo[t.value, 0] = 1.0
                rows.append(r)
                biases.append(np.array([t.bias]))
                if t.saturate:
                    Wo[t.value, 1] = -1.0
                    rows.append(r)
                    biases.append(np.array([t.bias - 1.0]))
                out_cols.append((col, Wo))
                col += Wo.shape[1]
        n_compute = col
        new_reps = {}
        for r in live:  # carry registers that later steps still need (identity through ReLU)
            rows.append(reps[r])
            biases.append(np.zeros(p))
            new_reps[r] = col
            col += p
        WF, bF = np.vstack(rows), np.concatenate(biases)
        Dn = WF.shape[0]
        L = np.zeros((p, Dn))
        for c0, Wo in out_cols:
            L[:, c0 : c0 + Wo.shape[1]] = Wo
        layers.append((WF, bF))
        rec = {"out": step.out, "compute_neurons": int(n_compute), "carried_registers": live, "runner_up_ratio": rho}

        if last:
            layers.append((L, np.zeros(p)))
            info["steps"].append(rec)
            break

        # restoration layer: exact one-hot of the new register, plus carried registers
        t1, t2 = rho + 0.25 * (1 - rho), rho + 0.60 * (1 - rho)
        scale = 1.0 / (t2 - t1)
        rows = [scale * L, scale * L]
        biases = [np.full(p, -scale * t1), np.full(p, -scale * t1 - 1.0)]
        col = 2 * p
        next_reps = {}
        for r in live:
            sel = np.zeros((p, Dn))
            sel[np.arange(p), new_reps[r] + np.arange(p)] = 1.0
            rows.append(sel)
            biases.append(np.zeros(p))
            next_reps[r] = col
            col += p
        WS, bS = np.vstack(rows), np.concatenate(biases)
        layers.append((WS, bS))
        D = WS.shape[0]
        reps = {}
        R = np.zeros((p, D))
        R[np.arange(p), np.arange(p)] = 1.0
        R[np.arange(p), p + np.arange(p)] = -1.0
        reps[step.out] = R
        for r, c0 in next_reps.items():
            R = np.zeros((p, D))
            R[np.arange(p), c0 + np.arange(p)] = 1.0
            reps[r] = R
        rec.update(thresholds=[t1, t2])
        info["steps"].append(rec)

    net = Net(layers, note)
    info.update(hidden_layers=len(layers) - 1, widths=net.widths)
    return net, info


def register_trace(net: Net, p: int, n_steps: int, X: np.ndarray):
    """For checking: the restored registers after each intermediate step (should be exactly 0/1)."""
    out = []
    for s in range(n_steps - 1):
        h = net.hidden(X, 2 * s + 1)
        out.append(h[:, :p] - h[:, p : 2 * p])
    return out
