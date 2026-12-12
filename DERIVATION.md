# Derivation of the hand-written weights

Everything in `gbh/handwritten.py` and `gbh/compiler.py` follows from the six steps below, except
two nets that do not use waves: `lookup_net` and `adder_three`, explained in the code.
Notation: inputs `a, b ∈ Z_p` arrive as two one-hot vectors, the output is a vector of `p` logits,
`w_k = 2πk/p`, and a hidden neuron computes `ReLU(weights · input)`.

## 1. One neuron

Give a neuron the input weights `cos(w_k a + φ_a)` and `cos(w_k b + φ_b)`. Because the inputs are
one-hot, its activation is

    h = ReLU( cos(w_k a + φ_a) + cos(w_k b + φ_b) ).

A ReLU is not a multiplier, but `ReLU(cos u + cos v)` *contains* the product term we want.
Expanded as a double Fourier series in `u` and `v`, its `cos(u + v)` coefficient is

    8 / (3π²) ≈ 0.270,

and `cos(u + v) = cos(w_k (a + b) + φ_a + φ_b)` is exactly "the sum, at frequency k".
(Derivation: `ReLU(z) = (z + |z|)/2`, `|cos u + cos v| = 2 |cos((u+v)/2)| |cos((u−v)/2)|`,
and `|cos t| = 2/π + (4/3π) cos 2t − (4/15π) cos 4t + …`.)

## 2. Cancelling everything else with phases

The neuron also contains harmonics we do not want. Use several copies of the neuron with different
phases, and read neuron `(k, φ_a, φ_b)` out to class `c` with weight `cos(w_k c + φ_a + φ_b)`.
Summing over a regular set of phases keeps only the harmonics whose phase dependence matches the
read-out, in the same way a discrete Fourier transform picks one frequency.

A squaring neuron has finitely many harmonics, so a suitable set of phases cancels the unwanted ones
exactly (Lince 2026). A ReLU has infinitely many, so any finite set of phases lets some through.
Below these are called leaks, and the aim is to choose `M` so that they are small.

**Phase grid ("clock")**: all `M × M` pairs `(φ_a, φ_b) = (2πi/M, 2πj/M)`. Then

    logit_k(c) = M² · (4 / 3π²) · cos(w_k (a + b − c)) + leaks,

where the leaks are harmonics `(i, j)` of `ReLU(cos u + cos v)` with `(i, j) ≡ ±(1, 1) mod M`.
For `M = 5` the largest leak is about 5% of the signal. The signal amplitude does not depend on
the inputs, which matters for step 6.

**Diagonal phases ("pizza")**: only the `M` pairs with `φ_a = φ_b = 2πm/M`. Now
`cos(w a + φ) + cos(w b + φ) = 2 cos(w (a − b)/2) · cos(w (a + b)/2 + φ)`, and with the one-variable
series `ReLU(cos x) = 1/π + ½ cos x + (2/π) Σ_{m≥1} (−1)^{m+1} cos(2mx) / (4m² − 1)`:

    logit_k(c) = |2 cos(w_k (a − b)/2)| · (M/2) · [ (2/3π) · cos(w_k (a + b − c)) + leaks ].

Harmonic `n` of the ReLU leaks when `M` divides `n + 2` or `n − 2`. This gives a table of
predictions, written down before experiment 5 was run:

| M | what leaks | prediction |
|---|---|---|
| 1, 2 | the constant term (n = 0), larger than the signal | fails |
| 3 | the first harmonic (n = 1), coefficient 0.5 vs. signal 0.21 | fails |
| 4 | the mirror image `cos(w(a + b + c))` at full strength | fails |
| 5 | n = 8, 5% of the signal | clean |
| 6 | n = 4, 20% of the signal | worse than 5 |
| 7 | n = 12, 2% | clean |
| 9 | n = 16, 1% | clean |

The factor `|2 cos(w_k (a − b)/2)|` is the signature of the "pizza" algorithm of Zhong et al.: the
strength of each frequency depends on `a − b`. It never vanishes for odd `p`, but it varies, so
the pizza net is cheap (M neurons per frequency) and the clock net is uniform (M² per frequency).

If one of the two inputs is *absent* (all its weights are zero), a clock module outputs exactly 0
for every class: the neuron no longer depends on one of the phases, and the read-out sums to zero
over that phase. Steps 5 and 6 use this to switch modules off.

## 3. Several frequencies

One frequency already gives the right answer in exact arithmetic (`cos(w_k (a + b − c))` is
largest only at `c = a + b`, because `p` is prime), but the gap to the runner-up is about
`2π²/p²` of the signal. With a set `K` of frequencies the logit is

    logit(c) ∝ Σ_{k ∈ K} cos(2πk d / p),      d = a + b − c,

and the runner-up-to-winner ratio is `ρ(K) = max_{d≠0} (1/|K|) Σ_k cos(2πkd/p)`.

* v0 uses `K = {1, 4, 7, 16, 28, 30, 49}`, the set `{±4^i mod 113}`. 4 has multiplicative order 14
  modulo 113, so `K` is a subgroup of `(Z/113)* / ±1`: multiplying an error `d` by 4 permutes the
  frequencies, so no `d` can be near zero at all of them. `ρ = 0.36`.
* For any other modulus, `greedy_freqs(n, m)` adds one frequency at a time, each minimising `ρ`.
  This is number theory on the task definition. It never evaluates a network.
* A union bound gives `|K| = O(log p)` frequencies for a constant margin. Experiment 7 uses
  `⌈log₂ p⌉`. The bound was derived here separately. McCracken et al. (2025, Theorem 4.7) reach the
  same order for randomly drawn frequencies in this sum. Their further result, that trained networks
  learn only that many, is for a different setting: a trainable embedding or more than one hidden
  layer, not one hidden layer on one-hot inputs.

## 4. Other operations are addition after relabelling

A module takes three index maps: `f1`, `f2` (what element of `Z_n` each input value stands for) and
`addr` (which element each output class sits at). The weights become

    cos(2πk f1(x)/n + φ_a),   cos(2πk f2(y)/n + φ_b),   cos(2πk addr(c)/n + φ_a + φ_b).

| operation | n | f1(x) | f2(y) | addr(c) |
|---|---|---|---|---|
| x + y | p | x | y | c |
| x − y | p | x | −y | c |
| x² + y² | p | x² | y² | c |
| x · y (x, y ≠ 0) | p − 1 | dlog x | dlog y | dlog c |
| x / y (x, y ≠ 0) | p − 1 | dlog x | −dlog y | dlog c |

`dlog` is the discrete logarithm to a primitive root: multiplication of non-zero residues is
addition of exponents modulo `p − 1`. Zero has no logarithm, so it is marked absent and one extra
neuron, `ReLU(x_0 + y_0)`, raises the logit of class 0 when either factor is zero.

This is the class Doshi et al. (2024) conjecture to be learnable by a two-layer MLP:
`h(g₁(x) + g₂(y))`.

## 5. Piecewise operations

"`x / y` if `y` is odd, else `x − y`" is two modules side by side in the same hidden layer. The
division module marks every even `y` as absent, the subtraction module marks every odd `y` as
absent, and their logits are added. For any input exactly one module is switched on.

## 6. Composition, with restoration

`x³ + xy² + y` is not addition in disguise, but it is three additions in sequence:

    u = x² + y²        v = x · u        out = v + y

A module's output is a vector of logits, not a one-hot vector, so it cannot be fed straight into
the next module. Between modules, each class gets two ReLUs:

    onehot_c = ReLU(s) − ReLU(s − 1),      s = (logit_c − t₁) / (t₂ − t₁)

which is 0 below `t₁`, 1 above `t₂`. With logits normalised so the ideal winner is 1, the thresholds
are set from theory, `t₁ = ρ + 0.25 (1 − ρ)` and `t₂ = ρ + 0.6 (1 − ρ)`. As long as every wrong logit
stays below `t₁` and every right logit above `t₂`, the register is *exactly* one-hot again and the
leaks of one module never reach the next. Registers still needed later (`x`, `y`) are carried
through each layer by identity neurons, which ReLU leaves untouched because one-hot values are
non-negative.

So a program of `m` modules compiles to a ReLU MLP with `2m − 1` hidden layers. Other identities
used in `gbh/ops.py`:

    x² + xy + y²       = (x + y/2)² + (3/4) y²
    x² + xy + y² + x   = (x + (y+1)/2)² + y² − (y+1)²/4
    x³ + xy            = x · (x² + y)

## What was fixed before running, and what happened

| fixed in advance | first result |
|---|---|
| v0 pizza: p = 113, K above, M = 7 | 12,769 / 12,769 |
| v0 clock: same K, 5 × 5 grid | 12,769 / 12,769 |
| the M table in step 2 | matches experiment 5 (see README) |
| compiler: 7 greedy frequencies, 5 × 5 grid, thresholds above | 8 of 9 operations at 100% on the first run; the ninth crashed in the compiler (a register that did not exist yet was marked "carry"). One line of bookkeeping was fixed, no design value changed, and it scored 100%. |
| scaling rule: ⌈log₂ p⌉ greedy frequencies, M = 7 | 100% of all pairs for each of the ten primes tried, 11 to 3203. The first run sampled 200,000 pairs at 1601 and 3203; every pair was scored later, with the same nets |

The order of events is documented only by the session transcript and by
`results/*_first_run.json`; treat it as a statement of procedure.
