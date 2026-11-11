"""The nine modular operations of Power et al. (2022), as truth tables and as hand-written programs.

Each operation has
  table(p)   -> (table, mask): ground truth for every valid (x, y)
  program(p) -> list of Steps for gbh.compiler (how the net computes it)

A one-step program is a single hidden layer ("addition in disguise", the class
Doshi et al. conjecture is learnable by a two-layer MLP). The others need
composition: a second or third module reading the restored output of the first.
"""
from __future__ import annotations

import numpy as np

from .compiler import Fourier, Indicator, Step


def primitive_root(p: int) -> int:
    factors, m, f = set(), p - 1, 2
    while f * f <= m:
        while m % f == 0:
            factors.add(f)
            m //= f
        f += 1
    if m > 1:
        factors.add(m)
    for g in range(2, p):
        if all(pow(g, (p - 1) // q, p) != 1 for q in factors):
            return g
    raise ValueError(p)


def dlog_table(p: int) -> np.ndarray:
    """dlog[v] = e with g^e = v (mod p); dlog[0] = -1 (absent)."""
    g = primitive_root(p)
    d = np.full(p, -1, dtype=np.int64)
    v = 1
    for e in range(p - 1):
        d[v] = e
        v = v * g % p
    return d


def _inv(a: int, p: int) -> int:
    return pow(int(a) % p, p - 2, p)


def _grid(p):
    x, y = np.divmod(np.arange(p * p), p)
    return x.astype(object), y.astype(object)  # python ints: no overflow for cubes


def _tab(vals, p, mask=None):
    t = np.array([int(v) % p for v in vals], dtype=np.int64).reshape(p, p)
    return t, (np.ones((p, p), bool) if mask is None else mask)


# ---- building blocks ---------------------------------------------------------
def _add(out, in1, in2, p, f1, f2):
    v = np.arange(p)
    return Step(out, [Fourier(in1, in2, p, np.array([f1(int(i)) % p for i in v]), np.array([f2(int(i)) % p for i in v]), v)])


def _mul(out, in1, in2, p):
    """out = in1 * in2: add discrete logs mod p-1; a separate neuron handles zero."""
    d = dlog_table(p)
    e0 = np.zeros(p)
    e0[0] = 1.0
    return Step(out, [Fourier(in1, in2, p - 1, d, d, d), Indicator(in1, in2, e0, e0, 0.0, 0, saturate=True)])


# ---- the nine operations -----------------------------------------------------
def op_add(p):
    return [_add("out", "x", "y", p, lambda i: i, lambda j: j)]


def op_sub(p):
    return [_add("out", "x", "y", p, lambda i: i, lambda j: -j)]


def op_div(p):
    d = dlog_table(p)
    f2 = np.where(d >= 0, (-d) % (p - 1), -1)
    e0 = np.zeros(p)
    e0[0] = 1.0
    return [Step("out", [Fourier("x", "y", p - 1, d, f2, d), Indicator("x", "y", e0, np.zeros(p), 0.0, 0)])]


def op_div_or_sub(p):
    """x / y if y is odd, else x - y: two gated modules side by side in one hidden layer."""
    d = dlog_table(p)
    v = np.arange(p)
    odd = v % 2 == 1
    e0 = np.zeros(p)
    e0[0] = 1.0
    div = Fourier("x", "y", p - 1, d, np.where(odd, (-d) % (p - 1), -1), d)
    div_zero = Indicator("x", "y", e0, odd.astype(float), -1.0, 0)  # x = 0 and y odd  ->  0
    sub = Fourier("x", "y", p, v, np.where(~odd, (-v) % p, -1), v)
    return [Step("out", [div, div_zero, sub])]


def op_sq_sum(p):
    return [_add("out", "x", "y", p, lambda i: i * i, lambda j: j * j)]


def op_x2_xy_y2(p):
    """x^2 + xy + y^2 = (x + y/2)^2 + (3/4) y^2."""
    i2, i4 = _inv(2, p), _inv(4, p)
    return [
        _add("t", "x", "y", p, lambda i: i, lambda j: j * i2),
        _add("out", "t", "y", p, lambda t: t * t, lambda j: 3 * i4 * j * j),
    ]


def op_x2_xy_y2_x(p):
    """x^2 + xy + y^2 + x = (x + (y+1)/2)^2 + y^2 - (y+1)^2 / 4."""
    i2, i4 = _inv(2, p), _inv(4, p)
    return [
        _add("t", "x", "y", p, lambda i: i, lambda j: (j + 1) * i2),
        _add("out", "t", "y", p, lambda t: t * t, lambda j: j * j - (j + 1) * (j + 1) * i4),
    ]


def op_x3_xy(p):
    """x^3 + xy = x * (x^2 + y)."""
    return [_add("u", "x", "y", p, lambda i: i * i, lambda j: j), _mul("out", "x", "u", p)]


def op_x3_xy2_y(p):
    """x^3 + x y^2 + y = x * (x^2 + y^2) + y. The one Power et al. could not get to generalise."""
    return [
        _add("u", "x", "y", p, lambda i: i * i, lambda j: j * j),
        _mul("v", "x", "u", p),
        _add("out", "v", "y", p, lambda i: i, lambda j: j),
    ]


def tables(p):
    x, y = _grid(p)
    ynz = (np.arange(p * p) % p != 0).reshape(p, p)
    inv = np.array([_inv(int(v), p) if v % p else 0 for v in y], dtype=object)
    odd = np.array([int(v) % 2 == 1 for v in y])
    return {
        "x + y": _tab(x + y, p),
        "x - y": _tab(x - y, p),
        "x / y": _tab(x * inv, p, ynz),
        "x / y if y odd else x - y": _tab(np.where(odd, x * inv, x - y), p),
        "x^2 + y^2": _tab(x * x + y * y, p),
        "x^2 + xy + y^2": _tab(x * x + x * y + y * y, p),
        "x^2 + xy + y^2 + x": _tab(x * x + x * y + y * y + x, p),
        "x^3 + xy": _tab(x * x * x + x * y, p),
        "x^3 + xy^2 + y": _tab(x * x * x + x * y * y + y, p),
    }


PROGRAMS = {
    "x + y": op_add,
    "x - y": op_sub,
    "x / y": op_div,
    "x / y if y odd else x - y": op_div_or_sub,
    "x^2 + y^2": op_sq_sum,
    "x^2 + xy + y^2": op_x2_xy_y2,
    "x^2 + xy + y^2 + x": op_x2_xy_y2_x,
    "x^3 + xy": op_x3_xy,
    "x^3 + xy^2 + y": op_x3_xy2_y,
}
