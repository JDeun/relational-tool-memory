"""R5145. Project each archived loss onto a phase and signed read basis."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_archive as archive
import torch
from rtm_phase_trust import PhaseTrustGate

REG = "8621fb575dd2547c7ede1d34cdd87010d6e3bf06"
LOCK = "a9805c1d31a92953cd9b96f6aa96f662b692d97a9617422ba24ec7a83021147d"
t = archive.t
MODES = (*archive.data.METHODS, "off", "initial", "current")
ARMS = t.ARMS


def load():
    p = t.path("5144-gate-archive.json")
    assert t.sha(p) == LOCK
    ref = json.loads(p.read_text())
    assert tuple(ref["methods"]) == MODES[:6] and tuple(ref["arms"]) == ARMS
    return ref


def digest(x):
    return hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()


def read(n, ref):
    src = archive.path(n)
    assert t.sha(src) == ref["files"][n]
    with np.load(src) as z:
        assert tuple(z["methods"]) == MODES[:6] and tuple(z["arms"]) == ARMS
        assert tuple(z["actions"])[1:] == PhaseTrustGate.actions[1:]
        assert z["keys"].tolist() == ref["keys"]
        return [
            torch.from_numpy(z[k])
            for k in ("common", "indices", "read", "group", "b", "c")
        ]


def score(b, c, prob):
    # Last dimensions: state, interpolation weight, action.
    u = prob[..., 1:].reshape(12, 25)
    return ((b - (c @ u[..., None]).squeeze(-1)) * u).sum((-2, -1))


def compress(state, basis, group, b, c):
    r, k = group.T
    index = k * 12 + state[r]
    u = basis.mean(1)[r]
    gram = (basis.transpose(1, 2) @ basis / 5)[r]
    linear = b.new_zeros((24 * 12, 5, 5))
    quad = c.new_zeros((24 * 12, 5, 5, 5, 5))
    linear.index_add_(0, index, u[:, :, None] * b[:, None, :])
    for start in range(0, len(r), 1024):
        sl = slice(start, start + 1024)
        quad.index_add_(
            0, index[sl], gram[sl, :, None, :, None] * c[sl, None, :, None, :]
        )
    return linear.reshape(24, 12, 25), quad.reshape(24, 12, 25, 25)


def features(common, idx, reads, a, mode):
    m = (
        MODES.index("relationOff" if mode == "off" else mode)
        if mode not in ("initial", "current")
        else 0
    )
    first, now = [reads[a, :, m, j].transpose(0, 1) for j in idx.T]
    fresh = common[:, 3:4, None].bool()
    assert torch.equal(first[~fresh[:, 0, 0]], now[~fresh[:, 0, 0]])
    if mode == "initial":
        signal = first
    elif mode == "current":
        signal = now
    else:
        signal = torch.where(fresh, now - first, first)
    state = PhaseTrustGate.state(common)
    basis = PhaseTrustGate.basis(signal)
    assert basis.min() >= 0 and (basis.sum(-1) - 1).abs().max() < 1e-14
    if mode in ("relationOff", "off"):
        assert (basis[:, :, 0] == 1).all()
    return state, basis, first, now


def check(gate, common, signals, group, b, c, terms, mode):
    state, basis, first, now = signals
    if mode in ("initial", "current"):
        q = (gate.logits.softmax(-1)[state][:, None] * basis[..., None]).sum(-2)
    else:
        q = gate.probabilities(common[:, None].expand(-1, 5, -1), first, now)
    r, k = group.T
    contrib = -archive.fit.losses(q[r, :, 1:], b, c)
    direct = b.new_zeros(24).index_add_(0, k, contrib)
    approx = score(*terms, gate.logits.softmax(-1))
    w = torch.linspace(-1, 1, 24, dtype=b.dtype)
    grads = [torch.autograd.grad(v @ w, gate.logits)[0] for v in (direct, approx)]
    one = torch.zeros_like(gate.logits)
    one[..., -1] = 1.0
    odds = b.new_zeros(24).index_add_(0, k, b[:, -1] - c[:, -1, -1])
    err = [
        (direct - approx).abs().max(),
        (grads[0] - grads[1]).abs().max(),
        (score(*terms, one) - odds).abs().max(),
    ]
    peak = [float(x.detach()) for x in err]
    assert max(peak) < 1e-12
    return peak


def panel(n, ref, folder=None):
    common, idx, reads, group, b, c = read(n, ref)
    b, c = b[:, 1:], c[:, 1:, 1:]
    gate = PhaseTrustGate()
    with torch.no_grad():
        gate.logits.copy_(
            torch.sin(torch.arange(360, dtype=b.dtype) * 0.317).reshape_as(gate.logits)
        )
    checks = []
    digests = {}
    cache = {}
    for a, arm in enumerate(ARMS):
        for mode in MODES:
            signals = features(common, idx, reads, a, mode)
            pair = compress(*signals[:2], group, b, c)
            checks.append(check(gate, common, signals, group, b, c, pair, mode))
            label = f"{arm}_{mode}"
            digests[label] = [digest(x) for x in pair]
            if folder is not None:
                for j, x in enumerate(pair):
                    cache[f"{label}_{j}"] = x.numpy()
        assert digests[f"{arm}_off"] == digests[f"{arm}_relationOff"]
    if folder is not None:
        with (folder / f"panel{n}.npz").open("xb") as f:
            np.savez_compressed(f, **cache)
    return {"panel": n, "checks": np.max(checks, axis=0).tolist(), "digests": digests}


def report(folder):
    ref = load()
    panels = []
    for n in range(12):
        x = panel(n, ref, folder)
        print(n, x["checks"], file=sys.stderr, flush=True)
        panels.append(x)
    return {
        "run": 5145,
        "registration": REG,
        "source": LOCK,
        "methods": MODES,
        "arms": ARMS,
        "panels": panels,
        "keys": ref["keys"],
        "series": ref["series"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(args.cache), sort_keys=True, indent=2, allow_nan=False))
