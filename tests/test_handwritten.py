"""Unit tests: hand-written nets must reproduce their full truth tables.

Covered here: the two v0 adders (p = 113), the three-neuron adder (p = 11, 97, 113), the
nine operations (p = 23 and 59) and one lookup table (p = 23). The p = 97 nets for the nine
operations and the scaling nets up to p = 3203 are scored on every pair by experiments 8 and 7.

    python -m pytest -q        (or: python tests/test_handwritten.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gbh import encode, evaluate  # noqa: E402
from gbh.compiler import compile_program  # noqa: E402
from gbh.handwritten import adder_clock, adder_pizza, adder_three, lookup_net  # noqa: E402
from gbh.ops import PROGRAMS, tables  # noqa: E402


def _add_table(p):
    x, y = np.divmod(np.arange(p * p), p)
    return ((x + y) % p).reshape(p, p)


def test_v0_adders():
    for build in (adder_pizza, adder_clock):
        assert evaluate(build(), _add_table(113))["n_wrong"] == 0


def test_three_neuron_adder():
    for p in (11, 97, 113):
        net = adder_three(p)
        assert net.n_hidden_neurons == 3
        assert evaluate(net, _add_table(p))["n_wrong"] == 0, p


def test_all_operations_small_primes():
    for p in (23, 59):
        T = tables(p)
        for name, program in PROGRAMS.items():
            net, _ = compile_program(p, program(p))
            assert evaluate(net, *T[name])["n_wrong"] == 0, (p, name)


def test_lookup_table():
    table = tables(23)["x^3 + xy^2 + y"][0]
    assert evaluate(lookup_net(table), table)["n_wrong"] == 0


def test_column_scoring_matches_one_hot():
    """Experiment 7 scores with forward_pairs; it must be the same function as forward."""
    x, y = np.divmod(np.arange(113 * 113), 113)
    for net in (adder_pizza(), adder_clock()):
        assert np.allclose(net.forward_pairs(x, y), net.forward(encode(x, y, 113)), rtol=0, atol=1e-10)
    net, _ = compile_program(23, PROGRAMS["x^3 + xy^2 + y"](23))  # deep, with biases
    x, y = np.divmod(np.arange(23 * 23), 23)
    assert np.allclose(net.forward_pairs(x, y), net.forward(encode(x, y, 23)), rtol=0, atol=1e-9)


if __name__ == "__main__":
    test_v0_adders()
    test_three_neuron_adder()
    test_all_operations_small_primes()
    test_lookup_table()
    test_column_scoring_matches_one_hot()
    print("all tested nets reproduce their truth tables")
