"""Draw every figure in the README from the JSON files in results/. No experiment is re-run here."""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager  # noqa: F401
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter, PercentFormatter

from common import RESULTS, ROOT, load_json

FIG = os.path.join(ROOT, "figures")
os.makedirs(FIG, exist_ok=True)

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#fcfcfb"
BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
BLUE_LIGHT, BLUE_DARK, ORANGE_LIGHT = "#86b6ef", "#104281", "#f5b79e"
SEQ = LinearSegmentedColormap.from_list("blue", ["#f0efec", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

plt.rcParams.update({
    "font.family": [f for f in ("Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans")
                    if f in {x.name for x in matplotlib.font_manager.fontManager.ttflist}], "font.size": 10,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "axes.labelcolor": INK2, "text.color": INK, "legend.frameon": False, "lines.linewidth": 1.8,
    "xtick.major.size": 0, "ytick.major.size": 0, "savefig.dpi": 200, "figure.dpi": 100,
})
pct = PercentFormatter(1.0, decimals=0)
thousands = FuncFormatter(lambda v, _: f"{v:,.0f}")


def title(fig, main, sub, y=0.98, x=0.012):
    fig.text(x, y, main, fontsize=13, fontweight="bold", color=INK, va="top", ha="left")
    fig.text(x, y - 0.062 * 4.6 / fig.get_figheight(), sub, fontsize=9.5, color=INK2, va="top", ha="left")


def save(fig, name):
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)
    print("wrote figures/" + name)


def have(*names):
    return all(os.path.exists(os.path.join(RESULTS, n)) for n in names)


def first_reach(steps, acc, thr=0.99):
    i = np.nonzero(np.asarray(acc) >= thr)[0]
    return int(steps[i[0]]) if len(i) else None


# ---------------------------------------------------------------- 1. headline
def fig_headline():
    d, v0 = load_json("02_headline.json"), load_json("01_v0.json")
    runs = d["runs"]
    fig, (a0, a1) = plt.subplots(2, 1, figsize=(8.2, 5.4), sharex=True, gridspec_kw={"height_ratios": [1, 2.3], "hspace": 0.32})
    fig.subplots_adjust(left=0.085, right=0.965, top=0.825, bottom=0.10)
    xmax = runs[0]["step"][-1]
    a0.plot([0, xmax], [1, 1], color=BLUE, lw=2.2, solid_capstyle="round")
    a0.plot([0], [1], "o", color=BLUE, ms=7, mec=SURFACE, mew=1.5, clip_on=False, zorder=5)
    hw = v0["nets"]["pizza"]
    a0.set_title(f"Hand-written weights: {hw['hidden_neurons']} neurons, 0 labels, 0 gradient steps", loc="left", fontsize=10, color=INK, pad=6)
    a0.annotate("100% of all 12,769 pairs, before any training step exists", (xmax * 0.012, 1), (xmax * 0.03, 0.52),
                fontsize=9, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    for r in runs:
        a1.plot(r["step"], r["train_acc"], color=ORANGE_LIGHT, lw=1.1)
    for r in runs:
        a1.plot(r["step"], r["test_acc"], color=ORANGE, lw=1.5, alpha=0.9)
    mem = [first_reach(r["step"], r["train_acc"]) for r in runs]
    gen = [first_reach(r["step"], r["test_acc"]) for r in runs]
    a1.set_title(f"Trained from scratch: 512 neurons, {runs[0]['n_train']:,} labels (30% of the table), 5 seeds", loc="left", fontsize=10, color=INK, pad=6)
    a1.annotate(f"fits its training\nlabels by step {int(np.median(mem)):,}", (np.median(mem) + 250, 0.95), (xmax * 0.022, 0.55),
                fontsize=9, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    a1.annotate(f"held-out accuracy reaches 99%\nat step {min(gen):,} to {max(gen):,}", (np.median(gen), 0.5), (xmax * 0.66, 0.30),
                fontsize=9, color=INK2, arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.7))
    a1.plot([], [], color=ORANGE_LIGHT, lw=1.4, label="train accuracy")
    a1.plot([], [], color=ORANGE, lw=1.8, label="test accuracy (held-out pairs)")
    a1.legend(loc="lower right", fontsize=9, bbox_to_anchor=(1.0, 0.02))
    for a in (a0, a1):
        a.set_ylim(-0.04, 1.08)
        a.set_yticks([0, 0.5, 1])
        a.yaxis.set_major_formatter(pct)
        a.set_xlim(0, xmax)
        a.set_ylabel("accuracy")
    a1.set_xlabel("gradient steps (full-batch AdamW)")
    a1.xaxis.set_major_formatter(thousands)
    title(fig, "Addition mod 113: written by hand vs. grokked by training",
          "Both have one hidden ReLU layer on two one-hot inputs. The trained net is wider and has biases.", y=0.975)
    save(fig, "fig1_headline.png")


# ------------------------------------------------------------ 2. label budget
def fig_labels():
    d, hy = load_json("02_fractions.json"), load_json("02_hybrid.json")
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    fig.subplots_adjust(left=0.085, right=0.80, top=0.80, bottom=0.13)
    labels = sorted({r["n_train"] for r in d["runs"]})
    by = {n: [r["final_test_acc"] for r in d["runs"] if r["n_train"] == n] for n in labels}
    ax.axhline(1.0, color=BLUE, lw=2.0)
    for n in labels:
        ax.plot([n] * len(by[n]), by[n], "o", color=ORANGE, ms=4.5, alpha=0.55, mec="none")
    ax.plot(labels, [np.mean(by[n]) for n in labels], color=ORANGE, lw=1.8)
    fz = [r for r in hy["frozen_features"] if r["features"] == "clock"]
    fl = sorted({r["n_train"] for r in fz})
    fby = {n: [r["final_test_acc"] for r in fz if r["n_train"] == n] for n in fl}
    for n in fl:
        ax.plot([n] * len(fby[n]), fby[n], "s", color=AQUA, ms=4.5, alpha=0.55, mec="none")
    ax.plot(fl, [np.mean(fby[n]) for n in fl], color=AQUA, lw=1.8)
    ax.set_xscale("log")
    ax.set_xlim(45, 14000)
    ax.set_ylim(-0.04, 1.08)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
    ax.yaxis.set_major_formatter(pct)
    ax.xaxis.set_major_formatter(thousands)
    ax.set_xlabel("labels used (log scale)")
    ax.set_ylabel("accuracy on held-out pairs")
    tx = 1.015
    ax.text(tx, 1.0, "hand-written\n0 labels", color=INK, fontsize=9, va="center", transform=ax.get_yaxis_transform())
    ax.text(tx, 0.70, "hand-written hidden\nlayer, read-out\ntrained on labels", color=INK, fontsize=9, va="center", transform=ax.get_yaxis_transform())
    ax.text(tx, 0.30, "everything trained\n(40,000 steps,\n3 seeds per point)", color=INK, fontsize=9, va="center", transform=ax.get_yaxis_transform())
    for yy, c, m in ((1.0, BLUE, None), (0.70, AQUA, "s"), (0.30, ORANGE, "o")):
        ax.plot([1.003], [yy], marker=m or "_", color=c, ms=6 if m else 10, mew=2, transform=ax.get_yaxis_transform(), clip_on=False)
    title(fig, "What the written-down algorithm is worth in labels",
          "Addition mod 113. Each point is one run; lines are means. The full table has 12,769 pairs.")
    save(fig, "fig2_labels.png")


# ----------------------------------------------------------------- 3. circuit
def fig_circuit():
    d = load_json("04_circuit.json")
    tr, hw = d["nets"]["trained seed 0"], d["nets"]["hand-written clock"]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(8.6, 4.5), gridspec_kw={"width_ratios": [1, 1.25], "wspace": 0.28})
    fig.subplots_adjust(left=0.075, right=0.975, top=0.78, bottom=0.13)
    a0.plot([-np.pi, np.pi], [-np.pi, np.pi], color=AXIS, lw=0.8)
    a0.plot(tr["neurons_for_plot"]["phase_sum"], tr["neurons_for_plot"]["phase_out"], "o", color=ORANGE, ms=3.2, alpha=0.6, mec="none",
            label=f"trained ({len(tr['neurons_for_plot']['freq'])} neurons)")
    a0.plot(hw["neurons_for_plot"]["phase_sum"], hw["neurons_for_plot"]["phase_out"], "o", color=BLUE, ms=5, mec=SURFACE, mew=0.8,
            label="hand-written (175 neurons)")
    a0.set_xlabel("input phase a + input phase b")
    a0.set_ylabel("output phase")
    ticks = [-np.pi, 0, np.pi]
    a0.set_xticks(ticks, ["-π", "0", "π"])
    a0.set_yticks(ticks, ["-π", "0", "π"])
    a0.set_aspect("equal")
    a0.legend(loc="upper left", fontsize=8.5, handletextpad=0.2, borderaxespad=0.2)
    a0.set_title("Phase law: every neuron sits on the diagonal", loc="left", fontsize=10, pad=6)
    ex = tr["example_neuron"]
    v = np.arange(len(ex["w_a"]))
    w = np.array(ex["w_a"])
    F = np.fft.rfft(w - w.mean())
    k = ex["freq"]
    fit = w.mean() + 2 * np.abs(F[k]) / len(w) * np.cos(2 * np.pi * k * v / len(w) + np.angle(F[k]))
    a1.plot(v, fit, color=BLUE, lw=1.6, label=f"cosine of frequency {k}: what would be written by hand")
    a1.plot(v, w, "o", color=ORANGE, ms=3.2, label="one trained neuron's 113 weights from input a")
    a1.set_xlabel("value of a")
    a1.set_ylabel("weight")
    a1.set_ylim(w.min() - 0.15 * np.ptp(w), w.max() + 0.42 * np.ptp(w))
    a1.legend(loc="upper left", fontsize=8.5, borderaxespad=0.2)
    a1.set_title("Each trained neuron is one frequency (clipped at the peaks)", loc="left", fontsize=10, pad=6)
    title(fig, "Training finds the same kind of circuit that was written by hand",
          f"Trained net rebuilt from fitted waves alone: {tr['acc_rebuilt_from_cosines']:.0%} accuracy; "
          f"median phase-law error {tr['phase_law_abs_residual_median_rad']:.3f} rad.")
    save(fig, "fig3_circuit.png")


# -------------------------------------------------------------- 4. size sweep
def fig_size():
    d = load_json("05_size_frontier.json")
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.7), gridspec_kw={"width_ratios": [1, 1], "wspace": 0.30})
    fig.subplots_adjust(left=0.105, right=0.985, top=0.76, bottom=0.12)
    predicted = {1: "fails", 2: "fails", 3: "leaks", 4: "fails", 5: "clean", 6: "leaks", 7: "clean", 8: "", 9: "clean"}
    for ax, layout, name in zip(axes, ("pizza", "clock"), ("Diagonal phases: M neurons per frequency", "Phase grid: M × M neurons per frequency")):
        cells = [c for c in d["cells"] if c["layout"] == layout]
        Ms, Ks = sorted({c["M"] for c in cells}), sorted({c["n_freqs"] for c in cells})
        Z = np.array([[next(c["random_mean_acc"] for c in cells if c["M"] == M and c["n_freqs"] == K) for K in Ks] for M in Ms])
        ax.imshow(Z, cmap=SEQ, vmin=0, vmax=1, aspect="auto", origin="lower")
        for i, M in enumerate(Ms):
            for j, K in enumerate(Ks):
                z = Z[i, j]
                ax.text(j, i, "100" if z == 1 else f"{100 * z:.0f}", ha="center", va="center", fontsize=8, color="#ffffff" if z > 0.55 else INK)
        ax.set_xticks(range(len(Ks)), Ks)
        lab = [f"{M}  {predicted[M]}" if layout == "pizza" and predicted[M] else str(M) for M in Ms]
        ax.set_yticks(range(len(Ms)), lab)
        ax.set_xlabel("number of frequencies")
        ax.set_ylabel("phases M" + ("  (prediction made before the run)" if layout == "pizza" else ""))
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks(np.arange(-0.5, len(Ks)), minor=True)
        ax.set_yticks(np.arange(-0.5, len(Ms)), minor=True)
        ax.grid(which="minor", color=SURFACE, lw=2)
        ax.tick_params(which="minor", length=0)
        ax.set_title(name, loc="left", fontsize=10, pad=6)
    s = d["smallest_perfect_usable_margin"]
    title(fig, "How small can the hand-written adder be?",
          f"Accuracy (%) on all 12,769 pairs, mean over 20 random frequency sets. Smallest net with a usable margin: "
          f"{s['neurons']} neurons.", y=0.975)
    save(fig, "fig4_size.png")


# -------------------------------------------------------------- 5. operations
def fig_operations():
    hw = load_json("08_operations.json")
    archs = [("mlp1", "trained MLP, 1 hidden layer", ORANGE, "s"), ("mlpdeep", "trained MLP, 3 hidden layers", AQUA, "^"),
             ("transformer", "trained transformer", YELLOW, "D")]
    data = {a: load_json(f"09_trained_ops_{a}.json")["runs"] for a, *_ in archs if have(f"09_trained_ops_{a}.json")}
    if "transformer" in data and have("09_trained_ops_transformer_long.json"):  # long repeats count for the transformer
        data["transformer"] = data["transformer"] + load_json("09_trained_ops_transformer_long.json")["runs"]
    ops = list(hw["ops"].keys())
    fig, ax = plt.subplots(figsize=(8.6, 7.2))
    fig.subplots_adjust(left=0.27, right=0.975, top=0.825, bottom=0.075)
    ys = np.arange(len(ops))[::-1].astype(float)
    off = {"hand": 0.30, "mlp1": 0.10, "mlpdeep": -0.10, "transformer": -0.30}  # dodge so equal values stay visible
    for i, y in enumerate(ys):
        if i % 2 == 0:
            ax.axhspan(y - 0.5, y + 0.5, color="#f3f2ee", lw=0, zorder=0)
    ax.plot([hw["ops"][o]["acc"] for o in ops], ys + off["hand"], "o", color=BLUE, ms=6, mec=SURFACE, mew=0.8, label="hand-written (0 labels)", zorder=4, clip_on=False)
    for a, lab, col, mk in archs:
        if a not in data:
            continue
        best = [max([r["best_test_acc"] for r in data[a] if r["op"] == o] or [np.nan]) for o in ops]
        ax.plot(best, ys + off[a], mk, color=col, ms=5.5, mec=SURFACE, mew=0.8, label=lab, zorder=3, clip_on=False)
    lab = [f"{o}\n{hw['ops'][o]['modules']} module{'s' if hw['ops'][o]['modules'] > 1 else ''}, {hw['ops'][o]['hidden_layers']} hidden layer{'s' if hw['ops'][o]['hidden_layers'] > 1 else ''}" for o in ops]
    ax.set_yticks(ys, lab, fontsize=8.5)
    ax.set_xlim(-0.02, 1.03)
    ax.set_ylim(-0.6, len(ops) - 0.4)
    ax.xaxis.set_major_formatter(pct)
    ax.set_xlabel("accuracy on held-out pairs (hand-written: on every pair)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower left", bbox_to_anchor=(-0.01, 1.005), ncol=2, fontsize=9, handletextpad=0.3, columnspacing=1.4)
    title(fig, "All nine modular operations of the original grokking paper, p = 97",
          "Trained: best score at any step of any run (1 or 2 seeds, 50% or 80% of the table, up to 40,000 steps). Hand-written: no data.", y=0.985)
    save(fig, "fig5_operations.png")


# -------------------------------------------------------------- 6. robustness
def fig_robust():
    d = load_json("06_robustness.json")
    series = [("hand-written pizza (49)", "hand-written, 49 neurons", BLUE_LIGHT), ("hand-written clock (175)", "hand-written, 175", BLUE),
              ("hand-written wide (504)", "hand-written, 504", BLUE_DARK), ("trained (512)", "trained, 512", ORANGE)]
    fig, (a0, a1) = plt.subplots(1, 2, figsize=(9.0, 4.5), gridspec_kw={"wspace": 0.22})
    fig.subplots_adjust(left=0.07, right=0.985, top=0.78, bottom=0.13)
    for key, lab, col in series:
        a0.plot(d["sigmas"], [np.mean(v) for v in d["noise"][key]], "-o", color=col, ms=4, label=lab)
        a1.plot(range(len(d["levels"])), [np.mean(v) for v in d["quant"][key]], "-o", color=col, ms=4, label=lab)
    a0.set_xscale("log")
    a0.set_xlabel("noise added to every weight (multiples of the layer's RMS weight)")
    a0.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    a0.set_title("Gaussian weight noise", loc="left", fontsize=10, pad=6)
    a1.set_xticks(range(len(d["levels"])), [{2: "2\n(sign)", 3: "3\n(ternary)"}.get(L, str(L)) for L in d["levels"]])
    a1.set_xlabel("distinct values allowed per weight tensor")
    a1.set_title("Quantised weights", loc="left", fontsize=10, pad=6)
    a1.legend(loc="lower right", fontsize=9)
    for a in (a0, a1):
        a.set_ylim(-0.04, 1.08)
        a.set_yticks([0, 0.25, 0.5, 0.75, 1])
        a.yaxis.set_major_formatter(pct)
    a0.set_ylabel("accuracy on all 12,769 pairs")
    title(fig, "Damage tolerance follows width, not origin", "Addition mod 113. At equal width the hand-written weights tolerate somewhat more noise than the trained ones.")
    save(fig, "fig6_robustness.png")


# ----------------------------------------------------------------- 7. scaling
def fig_scaling():
    d = load_json("07_scaling_handwritten.json")
    rows = d["rows"]
    ps = [r["p"] for r in rows]
    two = have("07_scaling_trained.json")
    fig, axes = plt.subplots(1, 2 if two else 1, figsize=(9.0 if two else 5.6, 4.5), gridspec_kw={"wspace": 0.28} if two else None)
    a0 = axes[0] if two else axes
    fig.subplots_adjust(left=0.085 if two else 0.13, right=0.975, top=0.78, bottom=0.13)
    a0.plot(ps, [r["lookup_neurons"] for r in rows], "-o", color=MUTED, ms=4, label="hand-written lookup table: p² neurons")
    a0.plot(ps, [r["neurons"] for r in rows], "-o", color=BLUE, ms=4, label="hand-written algorithm: 7 · ⌈log₂ p⌉ neurons")
    a0.set_xscale("log")
    a0.set_yscale("log")
    a0.set_xticks(ps[::2], [str(p) for p in ps[::2]])
    a0.minorticks_off()
    a0.set_xlabel("modulus p")
    a0.set_ylabel("hidden neurons")
    a0.yaxis.set_major_formatter(thousands)
    a0.legend(loc="upper left", fontsize=8.5, borderaxespad=0.2)
    a0.set_title("Size: every net here scores 100%", loc="left", fontsize=10, pad=6)
    if two:
        t = load_json("07_scaling_trained.json")["runs"]
        a1 = axes[1]
        tp = sorted({r["p"] for r in t})
        solved = [r for r in t if r["solved_at"] is not None]
        failed = [r for r in t if r["solved_at"] is None]
        a1.plot([r["p"] for r in solved], [r["solved_at"] for r in solved], "o", color=ORANGE, ms=5, alpha=0.75, mec="none",
                label="trained: steps until 100% on held-out pairs")
        if failed:
            a1.plot([r["p"] for r in failed], [r["steps_run"] for r in failed], "o", mfc=SURFACE, mec=ORANGE, mew=1.3, ms=5,
                    label="trained: not reached within the budget")
        a1.plot([tp[0] * 0.8, tp[-1] * 1.2], [0, 0], color=BLUE, lw=2.0, label="hand-written: 0 steps")
        a1.set_xscale("log")
        a1.set_xticks(tp, [str(p) for p in tp])
        a1.minorticks_off()
        a1.set_xlim(tp[0] * 0.8, tp[-1] * 1.2)
        a1.set_xlabel("modulus p")
        a1.set_ylabel("gradient steps")
        a1.yaxis.set_major_formatter(thousands)
        top = max(r["steps_run"] for r in t)
        a1.legend(loc="center", fontsize=8.5, bbox_to_anchor=(0.5, 0.62))
        a1.set_ylim(-0.04 * top, 1.08 * top)
        a1.set_title("Effort: training on half the table, 3 seeds", loc="left", fontsize=10, pad=6)
    title(fig, "Scaling with the modulus", "One fixed rule builds the adder for any prime. " + ("Every net was checked on every pair." if all(r["exhaustive"] for r in rows) else "Some nets were checked on a sample of pairs."))
    save(fig, "fig7_scaling.png")


for fn, need in ((fig_headline, ("02_headline.json", "01_v0.json")), (fig_labels, ("02_fractions.json", "02_hybrid.json")),
                 (fig_circuit, ("04_circuit.json",)), (fig_size, ("05_size_frontier.json",)), (fig_operations, ("08_operations.json",)),
                 (fig_robust, ("06_robustness.json",)), (fig_scaling, ("07_scaling_handwritten.json",))):
    if have(*need):
        fn()
    else:
        print("skipping", fn.__name__, "(missing", need, ")")
