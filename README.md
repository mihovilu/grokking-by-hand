# Grokking by hand

**A language model wrote the weights of neural networks for modular arithmetic directly, as
formulas, with no training data and no optimiser. The networks score 100% on tasks where
training needs thousands of labels and tens of thousands of steps, including the one operation
the original grokking paper could not get to generalise.**

![Hand-written weights are at 100% before training starts; the trained net memorises first and generalises thousands of steps later](figures/fig1_headline.png)

Modular addition is the textbook case of *grokking*: a network memorises its training pairs in a
few hundred steps and only much later starts getting unseen pairs right. Interpretability
research has since worked out what the trained network computes. This repo runs that result
backwards. Claude Fable 5.2 was asked to write the weights instead of training them, and the
result is compared with trained baselines. For addition, both sides have one hidden ReLU layer on
the same one-hot inputs; the trained nets are wider (512 neurons against 49) and have biases. For
the harder operations the baselines are MLPs with one and three hidden layers and a small
transformer.

**The comparison is unequal by design.** The hand-written side was given the exact rule and a known
algorithm for it; the trained side had to infer both from examples. The results show what can be
written down when a task is fully specified, not that writing weights beats learning.

```python
# one hidden neuron of the hand-written adder, in full (gbh/handwritten.py)
weight_from["x = i"]  = cos(2π k i / p + φa)
weight_from["y = j"]  = cos(2π k j / p + φb)
weight_to["out = c"]  = cos(2π k c / p + φa + φb)
```

```bash
python demo.py
```

builds and checks ten networks in under a second (numpy only).

## Results at a glance

| Question | Result |
|---|---|
| Can the grokked solution be written directly? | Yes. 49 neurons, 0 labels, 0 gradient steps, 12,769 of 12,769 pairs correct on the first run. |
| What does training need on the same task? | At least 30% of the table (3,831 labels) and about 20,000 steps to reach 100% on held-out pairs. With 20% of the table it stays at chance for 40,000 steps. |
| Did training find the same circuit? | The same family. Trained neurons follow the hand-written phase rule to within 0.02 rad, and a trained net rebuilt from fitted waves alone still scores 100%. |
| How small can it be? | With this wave construction, 5 neurons reach 100% with a hair-thin margin; 20 neurons with a comfortable one. Which phase counts fail was predicted before the sweep was run. |
| Does it scale with the modulus? | One fixed rule for any prime: 84 neurons at p = 3203, built in about 0.1 s and correct on all 10,259,209 pairs. A lookup table would need 10.3 million neurons. |
| Harder operations? | All nine modular operations of Power et al. (2022) at 100%, by chaining hand-written modules into deeper nets. Trained on 80% of the table for up to 40,000 steps, no MLP passes 13% on the four composed operations; a transformer peaks at 98 to 99% on two and 70% on a third, and stays at chance on `x³ + xy² + y`. |
| Are hand-written weights sturdier? | Not by nature. Tolerance to noise follows width; at equal width the hand-written net tolerates somewhat more. |

Full tables: [results/summary.md](results/summary.md). Derivation of every weight: [DERIVATION.md](DERIVATION.md).

## Why this experiment

In early November 2026 several posts reported that large language models can write
neural-network weights directly, among them the "weight-space programming" work on game-playing
policies ([Takehi, Teoh et al.](https://rikiyat.github.io/blog/weight-space-programming/)), a
classifier for real versus fake legal citations
([Lauritzen](https://x.com/jacsebl/status/2117606206764175543)), and a written transformer that
classifies the state of coding-agent sessions
([Gribben](https://matthewgribben.com/blog/building-ai-models-without-gradient-descent)).
One reply argued that this is a sparse lookup table in matrix form, and that it cannot scale
because writing N parameters by hand is a combinatorial search.

Those tasks are classifiers and policies, where it is hard to tell from outside how much of the
score comes from what the model already knew about the data. This repo takes a different corner:

* the task has an exact specification, so there is no question about what "0 labels" hides;
* training on it is famously slow, so there is something to beat;
* the algorithm that training converges to is known from the literature, so "written" and
  "learned" weights can be compared neuron by neuron;
* the same construction can be asked to scale, to shrink, and to compose.

## 1. Zero labels, zero steps

The set-up follows Gromov (2023): two one-hot inputs, one hidden layer, `p` logits. His written-out
solution uses squaring neurons; here they are ReLUs. For `p = 113` the hand-written version has
7 frequencies × 7 phases = 49 hidden neurons, no biases, and 16,611 non-zero weights that are all
generated from seven integers.

| | labels | gradient steps | hidden neurons | accuracy |
|---|---|---|---|---|
| hand-written, diagonal phases | 0 | 0 | 49 | 100% of all 12,769 pairs |
| hand-written, phase grid | 0 | 0 | 175 | 100% of all 12,769 pairs |
| trained MLP (5 seeds) | 3,831 | 99% held-out after 14,250 to 15,300; 100% after 20,850 to 24,750 | 512 | 100% of the 8,938 held-out pairs |

The trained nets fit their training labels by step 250 and need about 60 times longer to
generalise. That gap is grokking; the hand-written net never has it because it never sees
a training set.

## 2. What the written-down algorithm is worth in labels

![Held-out accuracy against number of labels](figures/fig2_labels.png)

Three ways to spend labels on addition mod 113 (the full table has 12,769 pairs):

| labels | everything trained | hand-written hidden layer, trained read-out | hand-written |
|---|---|---|---|
| 0 | | | 100% |
| 638 (5%) | 0.0% | 90.8% | |
| 1,277 (10%) | 0.0% | 99.9% | |
| 2,554 (20%) | 1.3% | 100% | |
| 3,192 (25%) | 98.9% | | |
| 3,831 (30%) | 100% | 100% | |

* Training everything is all-or-nothing. Below about a quarter of the table the net memorises
  and its held-out accuracy is at or below chance (0.9%).
* If the hidden layer is the hand-written one and only the read-out is learned, a tenth of the
  table is enough. Almost all of what training has to discover sits in the hidden layer.
* The baseline is not a strawman within this recipe. In a weight-decay sweep at 30% of the
  table, 1.0 (the value used) is the only setting that reaches 100% within 40,000 steps; 0.3
  ends at 99.4%, 3.0 at about 96%, and 0, 0.1 and 10 fail.
* Training does not treat the smaller hand-written net as a resting point. Starting from the
  hand-written weights and continuing with the same recipe on 30% of the table, the 175-neuron
  net stays at 100% throughout, while the 49-neuron net drifts down to 98.9%.

## 3. Training finds the same kind of circuit

![Phase law scatter and one trained neuron](figures/fig3_circuit.png)

The hand-written family makes a prediction about any network that solves the task this way:
each neuron uses one frequency on both inputs and on the output, and its output phase equals the
sum of its two input phases. Reading the five trained nets with a Fourier fit per neuron:

| | trained (5 seeds) | hand-written |
|---|---|---|
| neurons with one shared frequency | 89 to 92% of 512 | 100% |
| median error of the phase rule | 0.021 to 0.024 rad | 0 |
| frequencies in use | all 56 | 7 |
| accuracy after replacing every neuron by its fitted wave | 100% | 100% |
| the same, with the phase rule imposed | 100% | 100% |

So the trained network is a larger, noisier member of the family that was written by hand: it
spreads over every available frequency with random phases instead of seven chosen ones. One
difference is visible in the right panel. Trained input weights are clipped at the peaks,
between a cosine and a square wave (correlation 0.93 with the cosine, 0.91 with the square
wave), which matches Swaroop (2026). The phase-grid net keeps 100% when its input weights are
replaced by pure square waves; the 49-neuron net drops to 90%.

The phase rule itself is not new. It is part of Gromov's analytic solution and is reported for
trained ReLU nets by Swaroop. What is added here is that the weights were produced from the rule
first and the trained nets were checked against it afterwards.

## 4. How small can it be?

![Accuracy by number of phases and frequencies](figures/fig4_size.png)

The derivation says which numbers of phases `M` let unwanted harmonics of the ReLU leak into the
answer. Those predictions were written into `experiments/05_size_frontier.py` before it was run:
`M = 1, 2, 4` must fail, `M = 3` leaks the first harmonic, `M = 6` is worse than `M = 5`, odd
`M ≥ 5` is clean, meaning that the leaks are small: about 5% of the signal at `M = 5` and less
above. The sweep agrees with every one of these predictions. `M = 8` had no
prediction; it scores 31% with one frequency and 100% from three.

* **5 neurons** (one frequency, five phases) already give 12,769 of 12,769, but the worst-case
  gap between the right answer and the runner-up is 0.007% of the logit. It is correct in
  float64 and would not survive any perturbation.
* **20 neurons** (four frequencies) give a worst-case gap of 8%.
* **5 is the smallest in this sweep, not the smallest possible.** Three ReLUs are enough if the net
  does plain arithmetic instead of using waves: form `s = x + y`, use two biased ReLUs to subtract
  `p` once `s` reaches it, and score class `c` by `2cr − c²`, where `r` is the result.
  `adder_three` in `gbh/handwritten.py` builds it and a unit test checks every pair at
  `p = 11, 97` and `113`. Its gap is as thin as that of the 5-neuron net. It was added in December
  2026 and is not part of the sweep.
* For comparison, the trained nets use 512 neurons, and training with fewer was not explored.

## 5. Nine operations, by composition

![Accuracy per operation for hand-written and trained nets](figures/fig5_operations.png)

Power et al. (2022) studied nine operations modulo 97. Five are "addition in disguise": relabel
the inputs and outputs and they become `a + b` (for multiplication and division the relabelling is
the discrete logarithm). Those take one hidden layer. The other four are not, and Doshi et al.
(2024) hypothesise that two-layer MLPs trained on that kind fail to generalise.

They can still be written, by chaining modules:

    x³ + xy² + y   =   x · (x² + y²) + y        three modules, five hidden layers

Between modules the intermediate result is restored to an exact one-hot vector with two ReLUs
per class, the way digital logic restores a signal, so the small analogue errors of one module
never reach the next. `gbh/compiler.py` is about 160 lines.

Accuracy at `p = 97`. Hand-written nets are scored on every pair. Trained nets get the most
generous setting that was run: 80% of the table (7,527 labels) and up to 40,000 steps, scored on the
held-out 20%. Each trained number is the best score at any point of any run, which flatters
training slightly. There were two seeds per cell for the one-layer MLP and one for the other two.

| operation | hand-written, 0 labels | MLP, 1 hidden layer of 512 | MLP, 3 hidden layers of 512 | transformer, 2 layers, width 128 |
|---|---|---|---|---|
| `x + y` | 100% | 100% | 100% | 100% |
| `x − y` | 100% | 100% | 100% | 100% |
| `x / y` | 100% | 100% | 100% | 100% |
| `x / y` if `y` odd, else `x − y` | 100% | 100% | 4.5% | 100% |
| `x² + y²` | 100% | 100% | 100% | 100% |
| `x² + xy + y²` | 100% | 12.8% | 1.8% | 99.2% |
| `x² + xy + y² + x` | 100% | 9.8% | 1.6% | 98.4% |
| `x³ + xy` | 100% | 1.5% | 4.0% | 69.8% |
| `x³ + xy² + y` | 100% | 1.2% | 1.2% | 1.5% |

With half the table every trained number is the same or lower
([results/summary.md](results/summary.md) has both budgets and both transformer passes).

* **Single-module rows.** Everything learns them, except the deep MLP on the piecewise one.
* **Composed rows, one-layer MLP.** It does not generalise, in line with the hypothesis of Doshi et
  al., but it is not always at chance (1%). At 80% of the table the two seeds reach 12.8% and 8.6% on
  `x² + xy + y²`, and 9.8% and 8.6% on `x² + xy + y² + x`, still rising slowly when the budget ended.
  On the other two operations, and on all four at half the table, it stays near chance.
* **Composed rows, three-layer MLP.** Between 1% and 4%. It has the same depth as the hand-written
  nets for the first three composed rows, and every layer is wider than theirs, so a solution fits
  inside it; one training run per cell did not find it. The hand-written net for `x³ + xy² + y` has
  five hidden layers. No five-layer MLP was trained, so that row does not test training at the
  hand-written depth.
* **Composed rows, transformer.** It gets much further, as Power et al. report. It peaks at 98 to
  99% on the two quadratic rows (`x² + xy + y²` reached 99.2% and ended at 95.3%). On `x³ + xy` it
  sat near 5% for 35,000 steps and then jumped to 70% in the last 5,000, so it was mid-transition
  when the budget ended. It needed 80% of the table for this and reached exactly 100% on none of
  the four.
* **`x³ + xy² + y`.** No trained network in this repo leaves chance. It is also the one
  operation Power et al. report as not generalising at any training fraction. By hand it is
  three modules and scores 9,409 of 9,409.

The composed hand-written nets are not small (738 to 1,497 hidden neurons) because every
register is carried forward as a one-hot vector. That is the cost of exact restoration between
modules, and no attempt was made to shrink it.

## 6. Damage tolerance

![Accuracy under weight noise and quantisation](figures/fig6_robustness.png)

A natural guess is that hand-written weights are brittle and trained ones robust. On this task
the difference is mostly width. The 175-neuron hand-written net and the 512-neuron trained net
degrade at about the same noise level; a hand-written net of matching width (504 neurons)
tolerates about 1.3 times more noise than the trained ones. With weights reduced to their sign
alone, the wide hand-written net keeps 99.1% and the trained nets 96.0%; three levels per tensor
are enough for 100% in both.

## 7. Scaling with the modulus

![Neurons and training steps against the modulus](figures/fig7_scaling.png)

One rule, fixed before running: `⌈log₂ p⌉` greedy frequencies and seven phases.

| p | hidden neurons | non-zero weights | accuracy | build time | lookup-table neurons |
|---|---|---|---|---|---|
| 11 | 28 | 924 | 100% | under 1 ms | 121 |
| 113 | 49 | 16,611 | 100% | under 1 ms | 12,769 |
| 809 | 70 | 169,890 | 100% (all 654,481 pairs) | about 9 ms | 654,481 |
| 1601 | 77 | 369,831 | 100% (all 2,563,201 pairs) | about 33 ms | 2,563,201 |
| 3203 | 84 | 807,156 | 100% (all 10,259,209 pairs) | about 0.1 s | 10,259,209 |

The weight count grows because one-hot inputs and outputs of size `p` force `3p` weights per
neuron. The amount of *design* does not grow: the net for `p = 3203` is twelve integers.

Training pays in labels instead. With half of the table as training data (3 seeds, 40,000-step
budget):

| p | labels | steps to 100% on held-out pairs |
|---|---|---|
| 23 | 264 | not reached (best 39% to 48%) |
| 47 | 1,104 | 6,100 to 8,400 |
| 97 | 4,704 | 3,000 to 3,500 |
| 199 | 19,800 | 2,300 to 2,700 |

Steps fall as `p` grows because half of a larger table is more examples, but the label count
grows with `p²`, and at `p = 23` half the table is too little to learn from at all.

## What this shows, and what it does not

**The "lookup table" objection is half right.** A lookup table is always available
(`gbh/handwritten.py: lookup_net`, one neuron per input pair), and it is very sparse: 37,636
non-zero weights at `p = 97`, between the 14,259 of a 49-neuron adder and the 50,925 of a
175-neuron module. But it needs 9,409 neurons instead of 49 to 175, grows as `p²` instead of
`log p`, and has no structure to compose. The hand-written nets here are algorithms, and
section 3 shows they are the algorithm training finds.

**The "combinatorial search" objection does not hold where an algorithm is known.** No weights were
searched: each module is a formula, and size and depth grow by composing modules. The frequencies do
come from a search, but a small one. `greedy_freqs` picks them one at a time by a number-theoretic
score and never evaluates a network (the seven for the first `p = 113` nets were picked by hand). The
exception is section 4, which scores many small nets in order to find the smallest that works.

**The real boundary is specification.** Everything in this repo works because the task can be
stated exactly and an algorithm for it is known. That is also why the comparison with training
is lopsided: the hand-written side was given the rule, the trained side had to infer it from
examples. "0 labels" does not mean "no information"; it means the information arrived as
mathematics instead of as data.

Other limits, stated plainly:

* The model did not discover the algorithm. Fourier-feature solutions to modular addition are
  known from Nanda et al., Zhong et al. and Gromov, and analytic weights for modular polynomials
  from Doshi et al. The ReLU version here was derived in the session, before any wider literature
  search. A search in December 2026 found that its main idea, fixed phases that cancel the unwanted
  waves, had already been published for squaring neurons. [What was already
  known](#what-was-already-known) lists the overlaps.
* The same model wrote the weights and the evaluation harness. Every hand-written result quoted here
  comes from scoring all valid input pairs, so there is little room for a harness to flatter it, but
  it is not an independent replication.
* The trained baselines use one standard recipe (full-batch AdamW, learning rate 1e-3, weight
  decay 1.0) with a small weight-decay sweep. A better-tuned trainer would grok sooner and with
  fewer labels. The step and label counts are what this recipe needs, not lower bounds.
* Hand-written nets were checked against their truth tables during development, as any program
  would be.
  Where a design was fixed before its first run, the first result is kept
  (`results/*_first_run.json`) and reported in the protocol below.
* Nothing here says hand-written weights work for tasks that cannot be written as rules. The
  three permutation-group operations in Power et al. were not attempted; they would need the
  representation-theoretic circuits described by Chughtai et al.

## Protocol

1. The two v0 adders (frequencies, phase counts) were written into `gbh/handwritten.py` before
   any code was run. First run: 12,769 of 12,769 for both.
2. The predictions about phase counts were written into the docstring of experiment 5 before
   the sweep was run.
3. The compiler's settings (seven greedy frequencies, a 5 × 5 phase grid, thresholds from theory)
   were fixed before its first run. Eight of nine operations scored 100% on that run. The ninth
   crashed inside the compiler on a bookkeeping bug (a register that did not exist yet was
   marked to be carried forward). One line was fixed, no design value was changed, and it scored
   100%.
4. The scaling rule was fixed before experiment 7 was run.
5. Trained baselines were run once per configuration with the code in this repo. Seeds are
   fixed, but GPU runs are not bit-reproducible (a repeated sweep moved one cell from 98.6% to
   98.9%).
6. One evaluation bug was found and fixed during the session. Accuracy was first computed as a
   float32 mean, which for two test-set sizes (3,831 and 19,801) returns 0.99999994 for a
   perfect score, so six runs that had reached 100% were logged as unsolved. Accuracy is now an
   exact integer count, and the two affected sweeps were run again.
7. The transformer baseline first got 10,000 steps. Several runs were still improving when
   that budget ended, so every unsolved run at 80% of the table, and every unsolved run at 50%
   that had passed 5%, was repeated with the MLPs' budget of 40,000 steps. Both passes are
   reported.
8. In December 2026 a Gemini model reviewed the README and derivation from outside. After that
   review, in a separate session with Claude Opus 5.5, experiment 7 was changed to score every pair
   at `p = 1601` and `3203` (it had sampled 200,000), and the descriptions of the baselines, the
   tests and the frequency search were corrected. A literature search in the same session led to
   the section on what was already known and to one extra net, `adder_three` (section 4). None of the
   other networks was changed and nothing was retrained.

The order of events is documented by the session transcript and the `first_run` files only.

## Reproduce

```bash
pip install -r requirements.txt
```

```bash
python run_all.py
```

runs every hand-written experiment and redraws the figures (numpy only, about four minutes).

```bash
python run_all.py --train
```

also reruns the trained baselines (PyTorch; two to three hours on one RTX 3090 Ti).

```bash
python tests/test_handwritten.py
```

checks the two first adders (`p = 113`), the three-neuron adder (`p = 11`, `97` and `113`), the nine
operations (`p = 23` and `59`) and one lookup table against their full truth tables (also runs under
pytest). The `p = 97` nets for the nine operations and the scaling nets are scored on every pair by
experiments 8 and 7.

## Layout

    gbh/handwritten.py     the hand-written weights: Fourier adder, frequency choice, lookup table
    gbh/compiler.py        chains modules into one deep ReLU MLP
    gbh/ops.py             the nine operations as truth tables and as module programs
    gbh/nets.py            numpy forward pass and exhaustive scoring for MLPs, hand-written or trained
    gbh/analysis.py        reads a network as (frequency, phase) neurons
    gbh/train.py           trained baselines (the only file that imports torch)
    experiments/           one script per experiment; each writes a JSON file to results/
    results/               raw results, first-run records, summary.md
    figures/               drawn from results/ by experiments/make_figures.py
    weights/               the five trained nets used in experiments 4 and 6, and the v0 hand-written nets

## Related work

* Power, Burda, Edwards, Babuschkin, Misra (2022). *Grokking: Generalization Beyond Overfitting on Small Algorithmic Datasets.* [arXiv:2201.02177](https://arxiv.org/abs/2201.02177)
* Nanda, Chan, Lieberum, Smith, Steinhardt (2023). *Progress measures for grokking via mechanistic interpretability.* [arXiv:2301.05217](https://arxiv.org/abs/2301.05217)
* Gromov (2023). *Grokking modular arithmetic.* [arXiv:2301.02679](https://arxiv.org/abs/2301.02679)
* Zhong, Liu, Tegmark, Andreas (2023). *The Clock and the Pizza: Two Stories in Mechanistic Explanation of Neural Networks.* [arXiv:2306.17844](https://arxiv.org/abs/2306.17844)
* Chughtai, Chan, Nanda (2023). *A Toy Model of Universality: Reverse Engineering How Networks Learn Group Operations.* [arXiv:2302.03025](https://arxiv.org/abs/2302.03025)
* Doshi, He, Das, Gromov (2024). *Grokking Modular Polynomials.* [arXiv:2406.03495](https://arxiv.org/abs/2406.03495)
* Yip, Agrawal, Chan, Gross (2024). *Modular addition without black-boxes: Compressing explanations of MLPs that compute numerical integration.* [arXiv:2412.03773](https://arxiv.org/abs/2412.03773)
* McCracken, Moisescu-Pareja, Letourneau, Precup, Love (2025). *Uncovering a Universal Abstract Algorithm for Modular Addition in Neural Networks.* [arXiv:2505.18266](https://arxiv.org/abs/2505.18266)
* He, Wang, Chen, Yang (2026). *On the Mechanism and Dynamics of Modular Addition: Fourier Features, Lottery Ticket, and Grokking.* [arXiv:2602.16849](https://arxiv.org/abs/2602.16849)
* Lince (2026). *A trained network, checked by Lean.* [lean-checked-network](https://github.com/teal-sea/lean-checked-network); the fixed-phase construction and proof are in `phasegrid/README.md`, the 12-neuron net in `phasegrid/smallest-networks.md`, both dated 16 October 2026.
* Swaroop (2026). *Latent Algorithmic Structure Precedes Grokking: A Mechanistic Study of ReLU MLPs on Modular Arithmetic.* [arXiv:2603.23784](https://arxiv.org/abs/2603.23784)
* Weiss, Goldberg, Yahav (2021). *Thinking Like Transformers.* [arXiv:2106.06981](https://arxiv.org/abs/2106.06981); Lindner et al. (2023). *Tracr: Compiled Transformers as a Laboratory for Interpretability.* [arXiv:2301.05062](https://arxiv.org/abs/2301.05062)
* Takehi, Teoh et al. (2026). *Sparks of Weight-Space Programming.* [blog post](https://rikiyat.github.io/blog/weight-space-programming/)
* Lauritzen (2026). Hand-written weights for a legal-citation classifier. [Post on X](https://x.com/jacsebl/status/2117606206764175543), 3 November 2026.
* Gribben (2026). *Building AI models without gradient descent.* [blog post](https://matthewgribben.com/blog/building-ai-models-without-gradient-descent), [HypaNet](https://github.com/Hypabolic/HypaNet)
* Moëll (2026). *handnet: neural networks with hand-written weights.* [handnet](https://github.com/BirgerMoell/handnet)

### What was already known

* **Weights for modular addition as a formula.** Gromov gives them for squaring neurons, with random
  phases in wide networks. Doshi et al. extend them to multiplication and to polynomials, and chain
  modules with a softmax in between.
* **Fixed phases that cancel the unwanted waves, with no training.** Lince has this for squaring
  neurons, dated nearly four weeks before this repo's first commit: a 12-neuron net checked on every
  pair at `p = 113`, and a machine-checked proof that the version using every frequency works for
  every modulus from 3 up. With squaring neurons the cancellation is exact. He et al. describe a
  similar phase symmetry in trained networks.
* **The same sum for ReLU.** Yip et al. read the hidden layer of trained transformers as a numerical
  integral over phases. Step 2 of the derivation is that sum with a few evenly spaced phases.
* **Few frequencies are enough.** For the same sum of waves, McCracken et al. (Theorem 4.7) find that
  of order `log p` randomly drawn frequencies give a good margin. That is about what suffices, not
  what training finds. Their trained nets settle on that few only with a trainable embedding or more
  than one hidden layer. With one hidden layer on one-hot inputs, the setting here, they learn about
  `p/2`, which is also what the trained nets in section 3 do (all 56).
* **Weights written by a language model.** The posts under [Why this
  experiment](#why-this-experiment) reported this first. handnet's README also says that Claude wrote
  some of its networks.

### What differs here

* With ReLU the cancellation is not exact for any finite number of phases. The derivation gives a
  table of what leaks for each number, and the table was used to predict which small nets fail.
* Modules are chained in a plain deeper ReLU MLP. Two ReLUs per class clean the signal up between
  modules, with no softmax.
* All nine operations are covered, and the written circuit is compared with the learned one.

The December 2026 search found no earlier source for the leak table or for the ReLU-only clean-up.
It was not exhaustive, so this is not a claim that they are new.

## Licence

MIT. See [LICENSE](LICENSE).

---

Background research, framing of the experiment and editorial direction: mihovilu.
Weights, code, experiments and write-up: Claude Fable 5.2 (Anthropic), in one Claude Code session.
