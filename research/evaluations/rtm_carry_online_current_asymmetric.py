"""R2220–2221. Calibrate separate positive and negative strengths on training only."""

import sys
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_online_current_direction as previous
import rtm_carry_online_current_scalar as scalar
import torch

age = previous.previous.trial
base = previous.base
model = base.model
NAMES = previous.NAMES[:6]
PATH = base.PATH.with_name("rtm-autoresearch-2221-asymmetric.npz")
LOCKS = (
    "e50b2f9a4184e1cafbe4812fb78ae990616e20a2f7dc54116ace06e4cbf31c67",
    "c3e6b25ff89e7b0059aa0c2e6ce7c72a6d889675c2858f6c0b7630fc844c01f3",
)


def optimum(z, side):
    assert side in (-1, 1)
    points = scalar.knots(z)
    points = points[points * side >= 0]
    options = set(points)
    for a, b in pairwise(points):
        A, B, _ = scalar.quadratic(z, (a + b) / 2)
        if A > 0 and a < -B / (2 * A) < b:
            options.add(-B / (2 * A))
    v, t = min((scalar.value(z, r), abs(r)) for r in options)
    return float(t), float(-v)


def fit(q, d, y, sign):
    stats = []
    for side in (1, -1):
        act = (sign == side) & (d != 0)
        z = scalar.terms(q, d * act, y, np.ones_like(y, bool))
        a, g = optimum(z, side)
        stats.append((a, g, act.any((1, 2)).sum(), act.sum()))
    return np.asarray(stats)


def apply(q, d, sign, strength):
    pos, neg = strength
    assert 0 <= pos <= 1 and 0 <= neg <= 1
    return np.clip(
        q + d * np.where(sign > 0, pos, np.where(sign < 0, -neg, 0.0)), 0.0, 1.0
    )


def calibrate(doc, raw):
    use = doc["use"]
    assert raw.shape == (6, int(use.sum()), 2) and np.isfinite(raw).all()
    scores = np.zeros((6, *use.shape))
    scores[:, use] = raw[..., 0] - raw[..., 1]
    same = use & (doc["x"][..., 1, 6] == 0)
    assert abs(scores[:, same]).max() < 1e-10
    scores[:, same] = 0.0
    q, d = scalar.inputs(doc, "")
    y = base.data.trial.inputs.pair.base.training_targets().numpy()
    stats = []
    for sign in np.sign(scores):
        out = fit(q, d, y, sign)
        pred = apply(q, d, sign, out[:, 0])
        diff = (q - y[:, None]) ** 2 - (pred - y[:, None]) ** 2
        gain = (diff.sum(-1) @ scalar.WEIGHT).sum() / y.size
        np.testing.assert_allclose(out[:, 1].sum(), gain, atol=1e-14, rtol=0)
        stats.append(out)
    return {
        "strength": np.array(stats)[:, :, 0],
        "gain": np.array(stats)[:, :, 1],
        "counts": np.array(stats)[:, :, 2:].astype(int),
    }


def prepare(path, lock):
    assert lock == scalar.LOCK
    doc = base.data.load(lock)
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    raw = []
    seconds = []
    checks = []
    with torch.no_grad():
        for i, arm in enumerate((base, age)):
            assert model.sha(arm.WEIGHTS) == LOCKS[i]
            rows = arm.pairs(doc["x"], doc["use"])
            assert len(rows) == 9403
            with np.load(arm.WEIGHTS) as w:
                assert str(w["source"]) == lock and tuple(w["names"]) == base.FIT
                np.testing.assert_array_equal(w["schedule"], model.order().numpy())
                np.testing.assert_array_equal(w["ids"], model.net.base.IDS)
                assert str(w["prompt"]) == model.net.base.PROMPT
                np.testing.assert_allclose(w["scale"], reader.scale[False], rtol=1e-12)
                sample = rows[torch.linspace(0, len(rows) - 1, 16).long()].flatten(0, 1)
                checks.append(
                    model.audit(reader, sample, torch.from_numpy(w["internal"]))
                )
                for k in base.FIT[:3]:
                    a = torch.from_numpy(w[k])
                    start = perf_counter()
                    raw.append(
                        torch.cat(
                            [
                                base.data.fit.scores(reader, b, k, a)
                                for b in rows.split(128)
                            ]
                        ).numpy()
                    )
                    seconds.append(perf_counter() - start)
                    print(i, k, seconds[-1], flush=True)
    assert before.shape == (6, 248320) and torch.equal(
        before, reader.base.net.ordinary()
    )
    raw = np.stack(raw)
    return {
        "source": np.array(lock),
        "weights": np.array(LOCKS),
        "names": np.array(NAMES),
        "raw": raw,
        "seconds": np.array(seconds),
        "ordinary": np.array([6, 0]),
        "checks": np.array(checks),
        **calibrate(doc, raw),
    }


if __name__ == "__main__":
    torch.set_num_threads(4)
    model.save(PATH, prepare(Path(sys.argv[1]), sys.argv[2]))
