"""Trained baselines (PyTorch). Full-batch AdamW with weight decay: the standard grokking recipe.

Only this file needs torch. The hand-written side is numpy only.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .nets import Net

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def split(table, mask, frac, seed):
    """Random train/test split of the valid (x, y) pairs."""
    p = table.shape[0]
    xs, ys = np.nonzero(mask) if mask is not None else np.divmod(np.arange(p * p), p)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(xs))
    n_train = int(round(frac * len(xs)))
    tr, te = perm[:n_train], perm[n_train:]
    return (xs[tr], ys[tr]), (xs[te], ys[te])


def _onehot(x, y, p):
    X = torch.zeros(len(x), 2 * p)
    r = torch.arange(len(x))
    X[r, torch.as_tensor(x)] = 1.0
    X[r, p + torch.as_tensor(y)] = 1.0
    return X


class MLP(nn.Module):
    def __init__(self, p, hidden):
        super().__init__()
        dims = [2 * p] + list(hidden) + [p]
        self.lin = nn.ModuleList([nn.Linear(dims[i], dims[i + 1]) for i in range(len(dims) - 1)])

    def forward(self, X):
        h = X
        for i, l in enumerate(self.lin):
            h = l(h)
            if i < len(self.lin) - 1:
                h = F.relu(h)
        return h

    def to_net(self, note=""):
        return Net([(l.weight.detach().cpu().numpy(), l.bias.detach().cpu().numpy()) for l in self.lin], note)


class Transformer(nn.Module):
    """Small decoder-style transformer on tokens [x, y, =], read out at '='. Baseline only."""

    def __init__(self, p, d=128, heads=4, layers=2):
        super().__init__()
        self.emb = nn.Embedding(p + 1, d)
        self.pos = nn.Parameter(torch.randn(3, d) * 0.02)
        block = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.0, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.ln = nn.LayerNorm(d)
        self.out = nn.Linear(d, p)
        self.p = p

    def forward(self, tok):
        h = self.emb(tok) + self.pos
        return self.out(self.ln(self.enc(h)[:, -1]))


def train(
    table,
    mask=None,
    frac=0.5,
    seed=0,
    arch="mlp",
    hidden=(512,),
    steps=30000,
    lr=1e-3,
    wd=1.0,
    log_every=50,
    stop_after_solved=None,
    init_net: Net | None = None,
    freeze_first=False,
    verbose=False,
):
    """Train on a fraction of the table. Returns (history dict, trained Net or None).

    stop_after_solved: stop this many steps after test accuracy first reaches 100%.
    init_net / freeze_first: start from given weights (used for the hybrid experiments).
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    p = table.shape[0]
    (xtr, ytr), (xte, yte) = split(table, mask, frac, seed)
    ttr = torch.as_tensor(table[xtr, ytr]).to(DEVICE)
    tte = torch.as_tensor(table[xte, yte]).to(DEVICE)

    if arch == "mlp":
        model = MLP(p, hidden).to(DEVICE)
        if init_net is not None:
            with torch.no_grad():
                for l, (W, b) in zip(model.lin, init_net.layers):
                    l.weight.copy_(torch.as_tensor(W, dtype=torch.float32))
                    l.bias.copy_(torch.as_tensor(b, dtype=torch.float32))
        if freeze_first:
            for prm in model.lin[0].parameters():
                prm.requires_grad_(False)
        Xtr, Xte = _onehot(xtr, ytr, p).to(DEVICE), _onehot(xte, yte, p).to(DEVICE)
    elif arch == "transformer":
        model = Transformer(p).to(DEVICE)
        eq = np.full(len(xtr), p)
        Xtr = torch.as_tensor(np.stack([xtr, ytr, eq], 1)).to(DEVICE)
        Xte = torch.as_tensor(np.stack([xte, yte, np.full(len(xte), p)], 1)).to(DEVICE)
    else:
        raise ValueError(arch)

    params = [q for q in model.parameters() if q.requires_grad]
    # fused AdamW only cuts per-step overhead for the transformer's many small tensors; same update rule
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd, betas=(0.9, 0.98), fused=(arch == "transformer" and DEVICE == "cuda"))
    hist = {"step": [], "train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    solved_at = memorised_at = None
    t0 = time.perf_counter()
    for step in range(steps + 1):
        if step % log_every == 0:
            model.eval()
            with torch.no_grad():
                ztr, zte = model(Xtr), model(Xte)
                # exact integer counts: a float32 mean of N ones is not always 1.0 (e.g. N = 3831)
                rec = (
                    F.cross_entropy(ztr, ttr).item(),
                    int((ztr.argmax(1) == ttr).sum().item()) / len(ttr),
                    F.cross_entropy(zte, tte).item() if len(tte) else float("nan"),
                    int((zte.argmax(1) == tte).sum().item()) / len(tte) if len(tte) else float("nan"),
                )
            model.train()
            hist["step"].append(step)
            for k, v in zip(("train_loss", "train_acc", "test_loss", "test_acc"), rec):
                hist[k].append(v)
            if memorised_at is None and rec[1] >= 1.0:
                memorised_at = step
            if solved_at is None and rec[3] >= 1.0:
                solved_at = step
            if verbose and step % (log_every * 20) == 0:
                print(f"  step {step:6d} train {rec[1]:.3f} test {rec[3]:.3f} loss {rec[0]:.2e}/{rec[2]:.2e}", flush=True)
            if stop_after_solved is not None and solved_at is not None and step >= solved_at + stop_after_solved:
                break
        if step == steps:
            break
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(model(Xtr), ttr).backward()
        opt.step()
    hist.update(
        n_train=int(len(xtr)),
        n_test=int(len(xte)),
        frac=frac,
        seed=seed,
        arch=arch,
        hidden=list(hidden) if arch == "mlp" else None,
        lr=lr,
        wd=wd,
        steps_run=hist["step"][-1],
        memorised_at=memorised_at,
        solved_at=solved_at,
        final_test_acc=hist["test_acc"][-1],
        final_train_acc=hist["train_acc"][-1],
        best_test_acc=float(np.nanmax(hist["test_acc"])),
        seconds=time.perf_counter() - t0,
        n_params=int(sum(q.numel() for q in model.parameters())),
        device=DEVICE,
    )
    return hist, (model.to_net(f"trained {arch} frac={frac} seed={seed}") if arch == "mlp" else None)
