"""R2044. Frozen stopping rule, first-use history and a new circular burst test."""

import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_fresh as fresh
import rtm_carry_delivery_reliability_drift as drift
import rtm_carry_delivery_reliability_reuse as reuse
import rtm_carry_delivery_surrogate_panel as panel
import torch

source = reuse.source
data = source.data
run = data.run
stop = data.data.study
sha = data.sha
PATH = panel.PATH.with_name("rtm-autoresearch-2044-surrogate-input.npz")


def paths(n):
    j = np.arange(8)
    circle = (1 << j) | (1 << ((j + 1) % 8))
    return np.column_stack((data.sample(n, 204401), np.broadcast_to(circle, (n, 8))))


def features(base, values, flips):
    p, impact = stop.conditional(values, base["steps"], base["predictions"][-1])
    den = data.old.evidence(values, base["steps"], p)
    choices = []
    for i, ts in enumerate(base["steps"]):
        pos = run.indices(ts, base["offsets"][i], 0)[:, ts]
        choices.append(np.stack(stop.choose(impact[:, pos].transpose(2, 1, 0))))
    choices = np.stack(choices)
    parts = []
    for i, words in enumerate(flips):
        pred = source.train.source.replay(base, p, den, choices, i)[:, words]
        parts.append(data.rows(base, values, den, choices, i, words, pred))
    x, slots, probs = map(np.stack, zip(*parts, strict=True))
    conditional = source.training(values, base, x, slots, flips)
    doc = source.select(x, probs, slots, conditional)
    doc.update(
        paths=flips,
        steps=base["steps"],
        decisions=choices[:, :, 0],
        original=base["original"],
    )
    return doc


def batch(doc):
    return tuple(torch.from_numpy(doc[k]) for k in ("x", "state", "keep")) + (
        torch.from_numpy(doc["slot"] != 0),
    )


def audit(doc):
    slot = doc["slot"]
    n, k, t = slot.shape
    assert (k, t) == (17, 64)
    steps = doc["steps"]
    assert steps.shape == (n, 8) and (np.diff(steps, axis=1) > 0).all()
    flips = doc["paths"]
    np.testing.assert_array_equal(flips, paths(n))
    decisions = doc["decisions"]
    assert reuse.audit_decisions(decisions) == 256 * n
    count = (steps[:, :, None] <= np.arange(64)).sum(1)
    i, j, r = np.where(slot != 0)
    word = doc["original"][i] ^ flips[i, j]
    where = decisions[i, 1, word]
    when = decisions[i, 0, word]
    loc = slot[i, j, r].astype(int) - 1
    assert (
        (loc < count[i, r]).all()
        and (when < count[i, r]).all()
        and (where != loc).all()
    )
    x = doc["x"]
    np.testing.assert_array_equal(x[i, j, r, 0, 0], (word >> loc) & 1)
    np.testing.assert_array_equal(x[i, j, r, 1, 4], (flips[i, j] >> where) & 1)
    np.testing.assert_array_equal(x[i, j, r, 1, 6], (r - steps[i, when]) / 64)
    z, a, b = np.moveaxis(doc["state"], -1, 0)
    np.testing.assert_allclose(a + z * (b - a), doc["keep"], rtol=0, atol=2e-12)
    idx = drift.study.first_index(slot)
    added = (count[:, None, :] > np.take_along_axis(count[:, None, :], idx, axis=2)) & (
        slot != 0
    )
    left, right, different = reuse.pairs(flips, count)
    assert different > 0
    drifted = drift.encode(batch(doc), slot)[0].numpy()
    for val in (slot, idx, doc["keep"], doc["state"], x, drifted):
        reuse.discrepancy(val, left, right, 1e-10)
    return added, left, right


def prepare(lock):
    assert sha(panel.PATH) == lock
    raw = panel.b.fresh.read(panel.PATH)
    assert raw["run"] == 2043 and raw["priorCount"] == 241920
    with patch.object(panel.prior, "fresh", panel.fresh):
        base, values = fresh.build(raw["entries"])
    doc = features(base, values, paths(256))
    doc["source"] = np.array(lock)
    added, _, _ = audit(doc)
    print("valid, updated", np.count_nonzero(doc["slot"]), added.sum(), flush=True)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    fresh.save(PATH, prepare(sys.argv[1]))
