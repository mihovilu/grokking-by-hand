"""Read a one-hidden-layer adder as a set of (frequency, phase) neurons.

Used on trained nets to ask: did gradient descent find the same circuit that
was written by hand?  The hand-written family predicts, for every neuron,
    same frequency on both inputs and on the output, and
    output phase = input phase a + input phase b          (the "phase law").
"""
from __future__ import annotations

import numpy as np

from .nets import Net

TWO_PI = 2 * np.pi


def wrap(a):
    return (a + np.pi) % TWO_PI - np.pi


def fit_wave(W):
    """Rows of W are functions on Z_p. Returns dominant frequency, its phase, amplitude and share of power."""
    p = W.shape[1]
    F = np.fft.rfft(W - W.mean(1, keepdims=True), axis=1)[:, 1:]  # frequencies 1 .. (p-1)/2
    power = np.abs(F) ** 2
    k = power.argmax(1)
    r = np.arange(len(W))
    share = power[r, k] / np.maximum(power.sum(1), 1e-30)
    return k + 1, np.angle(F[r, k]), 2 * np.abs(F[r, k]) / p, share


def read_circuit(net: Net, p: int, alive_frac: float = 0.05):
    W1, b1 = net.layers[0]
    W2, b2 = net.layers[1]
    Wa, Wb, Wc = W1[:, :p], W1[:, p:], W2.T
    ka, pa, Aa, sa = fit_wave(Wa)
    kb, pb, Ab, sb = fit_wave(Wb)
    kc, pc, Ac, sc = fit_wave(Wc)
    strength = np.linalg.norm(W1, axis=1) * np.linalg.norm(W2, axis=0)
    alive = strength > alive_frac * strength.max()
    return dict(ka=ka, kb=kb, kc=kc, pa=pa, pb=pb, pc=pc, Aa=Aa, Ab=Ab, Ac=Ac, sa=sa, sb=sb, sc=sc,
                alive=alive, mean_a=Wa.mean(1), mean_b=Wb.mean(1), mean_c=Wc.mean(1))


def summarise(c):
    al = c["alive"]
    same = (c["ka"] == c["kb"]) & (c["kb"] == c["kc"])
    resid = wrap(c["pc"] - c["pa"] - c["pb"])[al & same]
    freqs, counts = np.unique(c["ka"][al & same], return_counts=True)
    return {
        "neurons": int(len(al)),
        "alive": int(al.sum()),
        "same_frequency_frac": float(same[al].mean()),
        "power_share_median": {k: float(np.median(c[s][al])) for k, s in (("in_a", "sa"), ("in_b", "sb"), ("out", "sc"))},
        "phase_law_abs_residual_median_rad": float(np.median(np.abs(resid))),
        "phase_law_within_0.3rad_frac": float((np.abs(resid) < 0.3).mean()),
        "phase_law_resultant_length": float(np.abs(np.exp(1j * resid).mean())),
        "input_phase_difference_resultant_length": float(np.abs(np.exp(1j * wrap(c["pa"] - c["pb"])[al & same]).mean())),
        "frequencies_used": [int(f) for f in freqs],
        "neurons_per_frequency": [int(n) for n in counts],
    }


def idealise(net: Net, p: int, c, wave: str = "cos", impose_phase_law: bool = False, keep_means: bool = True) -> Net:
    """Replace every live neuron by a pure wave with the fitted frequency, phase and amplitude. Dead neurons are removed."""
    v = np.arange(p)
    al = c["alive"]

    def waves(k, ph, A, mean, shape):
        arg = TWO_PI * k[:, None] * v[None, :] / p + ph[:, None]
        w = np.cos(arg)
        if shape == "square":  # same fundamental amplitude as the cosine it replaces
            w = np.sign(w) * (np.pi / 4)
        out = A[:, None] * w
        return out + mean[:, None] if keep_means else out

    pc = c["pa"] + c["pb"] if impose_phase_law else c["pc"]
    Wa = waves(c["ka"], c["pa"], c["Aa"], c["mean_a"], wave)
    Wb = waves(c["kb"], c["pb"], c["Ab"], c["mean_b"], wave)
    Wc = waves(c["kc"], pc, c["Ac"], c["mean_c"], "cos")
    W1 = np.hstack([Wa, Wb]) * al[:, None]
    W2 = (Wc * al[:, None]).T
    return Net([(W1, net.layers[0][1] * al), (W2, net.layers[1][1])], f"idealised ({wave})")


def squareness(net: Net, p: int, c):
    """Correlation of each live input-weight row with its fitted cosine and with the matching square wave."""
    W1 = net.layers[0][0]
    v = np.arange(p)
    out = {}
    for name, W, k, ph in (("a", W1[:, :p], c["ka"], c["pa"]), ("b", W1[:, p:], c["kb"], c["pb"])):
        W = W - W.mean(1, keepdims=True)
        cosw = np.cos(TWO_PI * k[:, None] * v[None, :] / p + ph[:, None])
        sq = np.sign(cosw)

        def corr(A, B):
            A = A - A.mean(1, keepdims=True)
            B = B - B.mean(1, keepdims=True)
            return (A * B).sum(1) / np.maximum(np.linalg.norm(A, axis=1) * np.linalg.norm(B, axis=1), 1e-30)

        out[name] = {"cos": float(np.median(corr(W, cosw)[c["alive"]])), "square": float(np.median(corr(W, sq)[c["alive"]]))}
    return out
