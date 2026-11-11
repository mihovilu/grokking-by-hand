"""Unit tests: every hand-written net must reproduce its full truth table.

    python -m pytest -q        (or: python tests/test_handwritten.py)
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from gbh import evaluate  # noqa: E402
from gbh.compiler import compile_program  # noqa: E402
from gbh.handwritten import adder_clock, adder_pizza, lookup_net  # noqa: E402
from gbh.ops import PROGRAMS, tables  # noqa: E402


def _add_table(p):
    x, y = np.divmod(np.arange(p * p), p)
    return ((x + y) % p).reshape(p, p)


def test_v0_adders():
    for build in (adder_pizza, adder_clock):
        assert evaluate(build(), _add_table(113))["n_wrong"] == 0


def test_all_operations_small_primes():
    for p in (23, 59):
        T = tables(p)
        for name, program in PROGRAMS.items():
            net, _ = compile_program(p, program(p))
            assert evaluate(net, *T[name])["n_wrong"] == 0, (p, name)


def test_lookup_table():
    table = tables(23)["x^3 + xy^2 + y"][0]
    assert evaluate(lookup_net(table), table)["n_wrong"] == 0


if __name__ == "__main__":
    test_v0_adders()
    test_all_operations_small_primes()
    test_lookup_table()
    print("all hand-written nets reproduce their truth tables")
