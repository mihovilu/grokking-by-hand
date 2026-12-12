"""Hand-written weights for modular arithmetic. No data, no optimiser.

Every weight below is a closed-form expression. The derivation is in
DERIVATION.md; the short version:

    hidden neuron (k, phi_a, phi_b):
        weight from "x = i"   = cos(2 pi k f1(i) / n + phi_a)
        weight from "y = j"   = cos(2 pi k f2(j) / n + phi_b)
        weight to  "out = c"  = cos(2 pi k addr(c) / n + phi_a + phi_b)

ReLU(cos u + cos v) contains the harmonic cos(u + v). Summing over a small set
of phases with the read-out above keeps that harmonic and cancels the rest up to
small leaks, so the logit of class c is close to a multiple of
sum_k cos(2 pi k (f1(x) + f2(y) - addr(c)) / n), which peaks where
addr(c) = f1(x) + f2(y) (mod n).
"""
from __future__ import annotations

import numpy as np

from .nets import Net

TWO_PI = 2.0 * np.pi

# ----------------------------------------------------------------------------
# v0: fixed BEFORE anything was run (see README, "Protocol").
# p = 113 as in Nanda et al. The seven frequencies are {+-4^i mod 113}: 4 has
# multiplicative order 14 mod 113, so they form a subgroup of (Z/113)* / {+-1}.
# Chosen by hand so that no error d can be "close to zero" at every frequency.
# ----------------------------------------------------------------------------
V0_P = 113
V0_FREQS = (1, 4, 7, 16, 28, 30, 49)
V0_PIZZA_M = 7  # phases on the diagonal: phi_a = phi_b = 2 pi m / 7      ->  49 neurons
V0_CLOCK_M = 5  # full 5 x 5 grid of (phi_a, phi_b)                        -> 175 neurons


def diag_phases(M: int):
    return [(TWO_PI * m / M, TWO_PI * m / M) for m in range(M)]


def grid_phases(M: int):
    return [(TWO_PI * i / M, TWO_PI * j / M) for i in range(M) for j in range(M)]


def fourier_block(n, f1, f2, addr, freqs, phases):
    """Weights of one 'addition in disguise' module.

    f1[i]   : element of Z_n that value i of the first input stands for (-1 = absent, zero weights)
    f2[j]   : same for the second input
    addr[c] : element of Z_n that output class c sits at (-1 = never produced here)

    Returns Wa (H, len(f1)), Wb (H, len(f2)), Wo (len(addr), H) with H = len(freqs) * len(phases).
    """
    f1, f2, addr = (np.asarray(v, dtype=np.int64) for v in (f1, f2, addr))
    k = np.repeat(np.asarray(freqs, dtype=np.float64), len(phases))
    pa = np.tile(np.array([ph[0] for ph in phases]), len(freqs))
    pb = np.tile(np.array([ph[1] for ph in phases]), len(freqs))
    w = TWO_PI * k / n
    Wa = np.where(f1[None, :] >= 0, np.cos(w[:, None] * f1[None, :] + pa[:, None]), 0.0)
    Wb = np.where(f2[None, :] >= 0, np.cos(w[:, None] * f2[None, :] + pb[:, None]), 0.0)
    Wo = np.where(addr[:, None] >= 0, np.cos(w[None, :] * addr[:, None] + (pa + pb)[None, :]), 0.0)
    return Wa, Wb, Wo


def adder(p: int, freqs, phases, note: str = "") -> Net:
    """One hidden layer, no biases: (x + y) mod p."""
    ident = np.arange(p)
    Wa, Wb, Wo = fourier_block(p, ident, ident, ident, freqs, phases)
    return Net([(np.hstack([Wa, Wb]), 0.0), (Wo, 0.0)], note)


def adder_pizza(p: int = V0_P, freqs=V0_FREQS, M: int = V0_PIZZA_M) -> Net:
    return adder(p, freqs, diag_phases(M), f"pizza p={p} K={tuple(freqs)} M={M}")


def adder_clock(p: int = V0_P, freqs=V0_FREQS, M: int = V0_CLOCK_M) -> Net:
    return adder(p, freqs, grid_phases(M), f"clock p={p} K={tuple(freqs)} M={M}x{M}")


# ----------------------------------------------------------------------------
# Frequency choice for general moduli (pure number theory, never looks at a net)
# ----------------------------------------------------------------------------
def worst_alignment(n: int, freqs) -> float:
    """max over d != 0 of (1/|K|) sum_k cos(2 pi k d / n): the ideal runner-up / top logit ratio."""
    d = np.arange(1, n)
    S = np.zeros(n - 1)
    for k in freqs:
        S += np.cos(TWO_PI * k * d / n)
    return float(S.max() / len(freqs))


def greedy_freqs(n: int, n_freqs: int):
    """Pick frequencies one at a time, each minimising the worst alignment so far."""
    cand = np.arange(1, (n - 1) // 2 + 1)
    d = np.arange(1, n)
    C = np.cos(TWO_PI * np.outer(cand, d) / n).astype(np.float32)
    S = np.zeros(n - 1, dtype=np.float32)
    used = np.zeros(len(cand), dtype=bool)
    chosen = []
    for _ in range(min(n_freqs, len(cand))):
        worst = (C + S[None, :]).max(axis=1)
        worst[used] = np.inf
        j = int(np.argmin(worst))
        used[j] = True
        chosen.append(int(cand[j]))
        S += C[j]
    return tuple(sorted(chosen))


# ----------------------------------------------------------------------------
# Two nets that do not use waves.
# ----------------------------------------------------------------------------
def adder_three(p: int) -> Net:
    """(x + y) mod p with three hidden neurons and biases. Added in December 2026.

    With s = x + y the neurons are relu(s), relu(s - p + 1) and relu(s - p). The last two
    differ by 1 when s >= p and by 0 otherwise, so r = relu(s) - p relu(s - p + 1) + p relu(s - p)
    is the answer. The logit 2 c r - c^2 = r^2 - (c - r)^2 is largest at c = r, by at least 1.
    """
    v = np.arange(p, dtype=np.float64)
    W1 = np.tile(v, (3, 2))
    W2 = 2.0 * v[:, None] * np.array([[1.0, -p, p]])
    return Net([(W1, np.array([0.0, 1.0 - p, -p])), (W2, -(v**2))], f"three neurons p={p}")


def lookup_net(table: np.ndarray) -> Net:
    """One neuron per (x, y) pair: relu(x_i + y_j - 1) fires only for that pair."""
    p = table.shape[0]
    H = p * p
    idx = np.arange(H)
    i, j = np.divmod(idx, p)
    W1 = np.zeros((H, 2 * p))
    W1[idx, i] = 1.0
    W1[idx, p + j] = 1.0
    W2 = np.zeros((p, H))
    W2[table[i, j], idx] = 1.0
    return Net([(W1, -1.0), (W2, 0.0)], f"lookup table p={p}")
