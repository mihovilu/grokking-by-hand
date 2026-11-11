"""Plain ReLU MLPs in numpy.

Every network in this repo, hand-written or trained, is a list of (W, b) pairs
and is scored by the same `Net.forward` below. There is no other inference code.
"""
from __future__ import annotations

import numpy as np


class Net:
    """ReLU MLP. Hidden layers apply ReLU, the last layer is linear (logits)."""

    def __init__(self, layers, note: str = ""):
        self.layers = [
            (np.ascontiguousarray(W, dtype=np.float64), np.ascontiguousarray(np.broadcast_to(b, (np.shape(W)[0],)), dtype=np.float64))
            for W, b in layers
        ]
        self.note = note

    def forward(self, X: np.ndarray) -> np.ndarray:
        h = X
        last = len(self.layers) - 1
        for i, (W, b) in enumerate(self.layers):
            h = h @ W.T + b
            if i < last:
                np.maximum(h, 0.0, out=h)
        return h

    def hidden(self, X: np.ndarray, upto: int) -> np.ndarray:
        """Activations after hidden layer `upto` (0-based)."""
        h = X
        for W, b in self.layers[: upto + 1]:
            h = np.maximum(h @ W.T + b, 0.0)
        return h

    @property
    def widths(self):
        return [self.layers[0][0].shape[1]] + [W.shape[0] for W, _ in self.layers]

    @property
    def n_hidden_neurons(self):
        return int(sum(W.shape[0] for W, _ in self.layers[:-1]))

    @property
    def n_params(self):
        return int(sum(W.size + b.size for W, b in self.layers))

    @property
    def n_nonzero(self):
        return int(sum((np.abs(W) > 1e-12).sum() + (np.abs(b) > 1e-12).sum() for W, b in self.layers))

    def copy(self):
        return Net([(W.copy(), b.copy()) for W, b in self.layers], self.note)

    def save(self, path):
        arrs = {}
        for i, (W, b) in enumerate(self.layers):
            arrs[f"W{i}"] = W
            arrs[f"b{i}"] = b
        np.savez_compressed(path, **arrs)

    @staticmethod
    def load(path, note=""):
        z = np.load(path)
        n = len([k for k in z.files if k.startswith("W")])
        return Net([(z[f"W{i}"], z[f"b{i}"]) for i in range(n)], note)


def encode(x: np.ndarray, y: np.ndarray, p: int) -> np.ndarray:
    """Two one-hot vectors, concatenated: the only featurisation used anywhere."""
    X = np.zeros((len(x), 2 * p))
    r = np.arange(len(x))
    X[r, x] = 1.0
    X[r, p + y] = 1.0
    return X


def evaluate(net: Net, table: np.ndarray, mask: np.ndarray | None = None, chunk: int = 4096, pairs=None) -> dict:
    """Score a net against a full operation table (or a subset of pairs).

    Returns accuracy plus the worst-case logit margin
    (correct logit minus best wrong logit; negative means a mistake).
    """
    p = table.shape[0]
    if pairs is not None:
        xs, ys = pairs
    elif mask is not None:
        xs, ys = np.nonzero(mask)
    else:
        xs, ys = np.divmod(np.arange(p * p), p)
    n = len(xs)
    wrong = 0
    min_margin, min_top, max_top, max_runner, min_rel = np.inf, np.inf, -np.inf, -np.inf, np.inf
    for s in range(0, n, chunk):
        x, y = xs[s : s + chunk], ys[s : s + chunk]
        Z = net.forward(encode(x, y, p))
        t = table[x, y]
        r = np.arange(len(x))
        wrong += int((Z.argmax(1) != t).sum())
        top = Z[r, t].copy()
        Z[r, t] = -np.inf
        runner = Z.max(1)
        min_margin = min(min_margin, float((top - runner).min()))
        min_rel = min(min_rel, float(((top - runner) / np.maximum(np.abs(top), 1e-30)).min()))
        min_top, max_top = min(min_top, float(top.min())), max(max_top, float(top.max()))
        max_runner = max(max_runner, float(runner.max()))
    return {
        "n": int(n),
        "n_wrong": wrong,
        "acc": 1.0 - wrong / n,
        "min_margin": min_margin,
        "min_rel_margin": min_rel,  # worst case of (correct - best wrong) / |correct|
        "correct_logit_range": [min_top, max_top],
        "max_wrong_logit": max_runner,
    }
