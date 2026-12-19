"""R5148. Preserve cross terms between direct and secondary trust distributions."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_gate_phasefit as single
import torch

from research.runtime.rtm_paired_phase_trust import PairedPhaseTrust

REG = "45e2f0317dcf61ecf59f2ff7e8fe4b6002cbe2ba"
basis = single.basis
MODES = basis.MODES[:6]


def compress(state, x, group, b, c):
    # Each basis contains half of the probability mass. The outer product
    # retains both off-diagonal blocks for the same reader seed.
    r, k = group.T
    key = 12 * k + state[r]
    assert x.shape[1:] == (5, 10) and (x.sum(-1) - 1).abs().max() < 1e-14
    linear = b.new_zeros(24 * 12, 10, 5)
    linear.index_add_(0, key, x.mean(1)[r, :, None] * b[:, None, :])
    second = c.new_zeros(24 * 12, 10, 5, 10, 5)
    gram = x.transpose(1, 2) @ x / 5
    for start in range(0, len(key), 256):
        sl = slice(start, start + 256)
        second.index_add_(
            0, key[sl], gram[r[sl], :, None, :, None] * c[sl, None, :, None, :]
        )
    return linear.reshape(24, 12, 50), second.reshape(24, 12, 50, 50)


def score(b, c, gate):
    prob = torch.cat([x.logits.softmax(-1) for x in (gate.direct, gate.second)], 1)
    w = prob[..., 1:].reshape(12, 50)
    return ((b - (c @ w[..., None]).squeeze(-1)) * w).sum((-2, -1))


def check(common, left, right, group, b, c, terms, duplicate):
    gate = PairedPhaseTrust()
    with torch.no_grad():
        for j, p in enumerate(gate.parameters()):
            p.copy_(
                torch.sin(
                    torch.arange(p.numel(), dtype=b.dtype) * 0.317
                    + (0 if duplicate else j)
                ).reshape_as(p)
            )
    both = common[:, None].expand(-1, 5, -1)
    dist = gate.probabilities(both, left[2:], right[2:])
    assert (dist.sum(-1) - 1).abs().max() < 1e-14 and dist.min() >= 0
    r, k = group.T
    actual = -basis.archive.fit.losses(dist[r, :, 1:], b, c)
    raw = b.new_zeros(24).index_add_(0, k, actual)
    q = score(*terms, gate)
    scale = torch.linspace(-1, 1, 24, dtype=b.dtype)
    grads = [torch.autograd.grad(y @ scale, tuple(gate.parameters())) for y in (q, raw)]
    errors = [
        abs(q - raw).max(),
        max(abs(a - bb).max() for a, bb in zip(*grads, strict=True)),
    ]
    if duplicate:
        single_terms = basis.compress(*left[:2], group, b, c)
        back = basis.score(*single_terms, gate.direct.logits.softmax(-1))
        errors.append((back - q).abs().max())
    result = [float(x.detach()) for x in errors]
    assert max(result) < 1e-12
    return result


def filename(n, arm, mode):
    return f"{n}-{arm}-{mode}.npz"


def panel(n, ref, folder):
    common, idx, reads, group, b, c = basis.read(n, ref)
    b, c = b[:, 1:], c[:, 1:, 1:]
    records = {}
    for a, arm in enumerate(basis.ARMS):
        left = basis.features(common, idx, reads, a, "direct")
        for mode in MODES:
            right = basis.features(common, idx, reads, a, mode)
            assert torch.equal(left[0], right[0])
            x = torch.cat((left[1], right[1]), -1) * 0.5
            pair = compress(left[0], x, group, b, c)
            errors = check(common, left, right, group, b, c, pair, mode == "direct")
            name = filename(n, arm, mode)
            records[name] = {
                "digests": [basis.digest(y) for y in pair],
                "errors": errors,
            }
            if folder is not None:
                with (folder / name).open("xb") as f:
                    np.savez_compressed(f, b=pair[0].numpy(), c=pair[1].numpy())
    return records


def report(folder):
    ref = basis.load()
    items = {}
    for n in range(12):
        records = panel(n, ref, folder)
        items.update(records)
        print(
            n,
            max(max(r["errors"]) for r in records.values()),
            file=sys.stderr,
            flush=True,
        )
    assert len(items) == 216
    return {
        "run": 5148,
        "registration": REG,
        "source": basis.LOCK,
        "files": items,
        "modes": MODES,
        "keys": ref["keys"],
        "series": ref["series"],
        "arms": basis.ARMS,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--cache", type=Path)
    args = p.parse_args()
    if not __debug__:
        p.error("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(args.cache), sort_keys=True, indent=2, allow_nan=False))
