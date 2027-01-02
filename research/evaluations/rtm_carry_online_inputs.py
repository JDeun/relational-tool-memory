"""R2110. Build prospective recovery cohorts and the exact delivery reference."""

import sys
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_fresh as fresh
import rtm_carry_online_panel as panel
import rtm_carry_online_timeline as timeline
import torch

sha = timeline.sha
PATH = panel.PATH.with_name("rtm-autoresearch-2110-online-input.npz")
SEED = 211001


def rows(items, base):
    weights = panel.b.decoder.RevisionWeights.load(panel.b.decoder.plan.WEIGHTS)
    h = panel.prior.training_hazard()
    i = 0
    for item in items:
        for j, _, args, _ in panel.prior.histories(item, weights, h):
            checks = item["checks"][j]
            slots = np.array([c["branch"] for c in checks])
            bits = np.array([c["bit"] for c in checks], int)
            np.testing.assert_array_equal(args[3], base["steps"][i])
            np.testing.assert_array_equal(slots, base["slots"][i])
            np.testing.assert_array_equal(bits, fresh.run.MASKS[base["original"][i]])
            yield args, slots, bits
            i += 1
    assert i == 256


def verify(doc):
    assert str(doc["source"]) == sha(panel.PATH)
    np.testing.assert_array_equal(doc["flips"], timeline.old.data.sample(256, SEED))
    x, m, h, p, t, bits, q = (
        doc[k] for k in ("x", "mass", "hit", "keep", "steps", "flips", "exact")
    )
    assert x.shape == (256, 9, 8, 2, 8) and m.shape == h.shape == (256, 9, 64, 8)
    assert p.shape == q.shape == (256, 9, 64) and t.shape == (256, 8)
    assert (np.diff(t) > 0).all() and 0 <= t.min() <= t.max() < 64
    assert np.max(abs(x)) <= 1 + 1e-9
    assert (h >= 0).all() and (m >= h - 1e-12).all()
    assert (h.sum(-1) <= p + 1e-12).all() and ((m - h).sum(-1) <= 1 - p + 1e-12).all()
    assert -1e-12 <= q.min() <= q.max() <= 1 + 1e-12
    for i in range(256):
        for j, end in enumerate([*t[i], 64]):
            start = t[i, j - 1] if j else 0
            _, ix, inv = np.unique(
                bits[i] % (1 << j), return_index=True, return_inverse=True
            )
            for a in (m, h, p, q):
                u = a[i, :, start:end]
                np.testing.assert_array_equal(u, u[ix][inv])
            if j:
                u = x[i, :, j - 1]
                np.testing.assert_array_equal(u, u[ix][inv])


def prepare(lock):
    assert sha(panel.PATH) == lock
    archive = panel.b.fresh.read(panel.PATH)
    assert archive["run"] == 2109 and archive["priorCount"] == 274688
    items = archive["entries"]
    flips = timeline.old.data.sample(256, SEED)
    with patch.object(panel.prior, "fresh", panel.fresh):
        base, _ = fresh.build(items)
        doc = timeline.pack(rows(items, base), flips)
    assert str(base["names"][-1]) == "mixture"
    ix = np.stack(
        [
            fresh.run.indices(t, base["offsets"][i], base["original"][i])[flips[i]]
            for i, t in enumerate(base["steps"])
        ]
    )
    doc.update(exact=base["predictions"][-1, ix], source=np.array(lock))
    verify(doc)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    fresh.save(PATH, prepare(sys.argv[1]))
