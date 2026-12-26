"""R5463–5466. Freeze paired choices before the check and duration evidence on arrival."""

import argparse
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_duration as duration
import rtm_carry_online_budget_stream_check_value_readout as readout
import rtm_carry_online_budget_stream_request as request
import torch

from research.runtime.rtm_check_value import CheckValue

source = request.evidence
factor = request.factor
pred = duration.value.pred
ROOT = pred.ROOT
SEEDS = tuple(range(540001, 540005))
GROUPS = ("bothLow", "remaining", "gap", "full")


def path(i):
    if i not in range(4):
        raise ValueError("Unknown panel")
    return ROOT / f"rtm-autoresearch-{5463 + i}-confirmation-evidence.npz"


def before(raw, steps, received, which, reply):
    counts = 1 << np.searchsorted(steps, np.arange(64), side="right")
    assert counts[steps[5]] == 64
    start = counts[: steps[5]].sum()
    log = raw[:, 0, start : start + 64]
    packed = request.marginal(log, received, which, reply)
    for future in (64, 128, 192):
        np.testing.assert_array_equal(
            request.marginal(log, received ^ future, which, reply), packed
        )
    return packed[0].reshape(2, 2, 9)


def row(args, slots, bits, steps, flips, first):
    np.testing.assert_array_equal(steps, args[3])
    which = first.ravel()
    assert which.shape == (18,) and ((which >= 0) & (which < 4)).all()
    received = int(bits @ (1 << np.arange(8))) ^ flips
    replies = np.stack([(np.tile(flips, 2) >> j) & 1 for j in (which, 5)])
    long = factor.tree(args, slots)[:2]
    with patch.object(source.base.age, "baseline", source.base.fast):
        short = factor.tree(args, slots)[:2]
    raw = np.stack([long, short])
    chance = before(raw, steps, np.tile(received, 2), which, replies[0])
    packed, err = source.observe(raw, steps, received, which, replies)
    assert not packed[..., : steps[5] + 2].any() and np.isfinite(packed).all()
    for j in (6, 7):
        alt, _ = source.observe(raw, steps, received ^ (1 << j), which, replies)
        err = max(err, float(abs(alt[..., : steps[j]] - packed[..., : steps[j]]).max()))
    assert err < 1e-10
    return chance, packed, err


def allocate(chance, sixth, seed):
    if (
        chance.shape != (2, 2, 256, 9)
        or sixth.shape != (256,)
        or not ((sixth >= 0) & (sixth <= 61)).all()
    ):
        raise ValueError("Invalid verification inputs")
    assert pred.sha(readout.fit.DEST) == readout.PACK
    with np.load(readout.fit.DEST) as z:
        w = z["coefficients"]
    model = CheckValue(w)
    order, b = readout.fit.routes.fb.stream.paths(seed)
    h = order + np.arange(8)[:, None, None] * 32
    v = torch.from_numpy(chance[:, :, h, b])
    H = torch.from_numpy(62 - sixth[h].astype(float)).expand_as(v[0])
    scores = model(v[0], v[1], H).numpy()
    d = scores[..., 5]
    np.testing.assert_array_equal(d, abs(v[0].numpy() - v[1].numpy()))
    choose = request.gate.pairs.allocation
    split = readout.split(d, choose(scores[..., 4]), -w[4, 1] / w[4, 5])
    groups = np.concatenate(
        [split, choose(d)[:, None], choose(scores[..., 0])[:, None]], 1
    )
    actions = groups[:, [1, 2, 3]].copy()
    actions[:, 0] += groups[:, 0]
    np.testing.assert_array_equal(actions[..., ::2] + actions[..., 1::2], 1)
    ids = (9 * h + b).ravel()
    weights = np.array(
        [
            [
                np.bincount(ids, r.ravel(), minlength=256 * 9).reshape(256, 9) / 128
                for r in a
            ]
            for a in groups
        ]
    )
    expected = weights[:, [1, 2, 3]].copy()
    expected[:, 0] += weights[:, 0]
    np.testing.assert_array_equal(expected.reshape(2, 3, 8, -1).sum(-1), 16)
    return weights


def compute(i):
    expected = duration.verify(i)
    d, doc, _, _ = duration.value.archive.load(i)
    steps = d["steps"]
    assert (
        steps[np.arange(256)[None, :, None], doc["stop"]] + 2 <= steps[None, :, 5, None]
    ).all()
    rows = []
    with patch.object(factor.panel.ref, "panel", pred.inputs.panels.panel(i)):
        for h, args in enumerate(factor.panel.ref.rows()):
            rows.append(row(*args, steps[h], d["flips"][h], doc["first"][:, h]))
            if (h + 1) % 64 == 0:
                print(i, h + 1, flush=True)
    prob, rec, err = zip(*rows, strict=True)
    p = np.stack(prob, axis=2)
    data = np.stack(rec, axis=2)
    delta = float(abs(data[4:].reshape(expected.shape) - expected).max())
    gap = float(abs(p[0] - doc["grid"][..., 5, 0]).max())
    assert delta < 1e-10 and gap < 1e-10
    weights = allocate(p, steps[:, 5], SEEDS[i])
    return {
        "run": 5463 + i,
        "registration": duration.value.REG,
        "seed": SEEDS[i],
        "groups": GROUPS,
        "sources": [
            pred.sha(x)
            for x in (
                pred.inputs.path(i),
                pred.output(i),
                duration.path(i),
                readout.fit.DEST,
            )
        ],
        "probability": p,
        "logRatio": data[:2],
        "weights": weights,
        "errors": [max(err), delta, gap],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("panel", type=int, choices=range(4))
    idx = parser.parse_args().panel
    torch.set_num_threads(1)
    dest = path(idx)
    if dest.exists():
        raise FileExistsError(dest)
    data = compute(idx)
    with dest.open("xb") as out:
        np.savez_compressed(out, **data)
    print(dest.name, pred.sha(dest), data["errors"], flush=True)
