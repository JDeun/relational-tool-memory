"""R5006–5013. Condition the read on agreement between two live forecasts."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_shared_conflict as prior
import rtm_carry_online_budget_transfer_matrix as transfer

parent = transfer.later
origin = parent.origin
head = parent.head
old = parent.old
t = prior.t
REG = "f9fe9eca6073dcf860e596f1c74a682d0f0c830b"
LOCK = "432a4cebc40b6184efa6437a7d5123a7793d93c89f5d55a351889a49b4d05a82"
GROUPS = tuple(f"{s}/{g}" for s in ("agree", "disagree") for g in parent.GROUPS)


def path(n, folder=t.ROOT):
    return t.path(f"{5006 + n}-sign-conditioned.npz", folder)


def matrices(doc, y, masks, values, reply):
    keys = []
    linear = []
    quadratic = []
    counts = []
    peak = prefix = 0.0
    due = doc["steps"][:, 5] + 2
    seen = parent.later(doc["steps"])
    repeated = np.broadcast_to(seen[:, None, :, None], (256, 9, 64, 1)).astype(float)
    n, e = head.protocol.duration.factor.panel.prefix.audit(
        repeated, doc["steps"], doc["flips"]
    )
    assert n > 0 and e == 0
    for t, sched in enumerate(old.forecast.SCHEDULES):
        p = doc["one"][t]
        w = doc["prob"][t]
        live = np.arange(64) >= due[:, None, None]
        base, fast = values[:, :, t]
        np.testing.assert_allclose(base[0], np.where(live, p, 0), atol=1e-10, rtol=0)
        delta = np.stack(
            [
                np.where(live, doc["two"][t] - p, 0),
                np.clip(p + (fast[1] - fast[0]), 0, 1) - p,
            ]
        )
        assert not np.where(live, 0, delta).any()
        cases = []
        for j, env in enumerate(old.ENVS):
            for label, mask in masks.items():
                keys.append(f"{env}/{sched}/{label}")
                cases.append(mask & ((np.arange(256) // 128 == j)[:, None]))
        h, a, k = np.where((w[..., None] > 0) & (delta != 0).any(0))
        weights = np.stack([w[h, a] * mask[h, k] / mask.sum() for mask in cases])
        err = y[h, k] - p[h, a, k]
        flags = 2 * ((doc["flips"][h, a] & 32) != 0) + seen[h, k].astype(int)
        assert (k >= due[h]).all()
        d = delta[:, h, a, k]
        agree = ((d[0] > 0) & (d[1] > 0)) | ((d[0] < 0) & (d[1] < 0))
        assert np.array_equal(agree, np.sign(d[0]) == np.sign(d[1]))
        flags = flags + 4 * (~agree)
        counts.append(np.bincount(flags, minlength=8))
        b = np.zeros((2, 8, 12, 3, 8, 8))
        c = np.zeros((*b.shape, 8))
        for u, v, pe in origin.axes(doc, t, reply[t]):
            prefix = max(prefix, pe)
            for group in range(8):
                use = flags == group
                if not use.any():
                    continue
                x = u[:, :, h[use], a[use], k[use]]
                z = v[:, :, h[use], a[use], k[use]]
                for mode in range(2):
                    if mode:
                        x = z = (x + z) * 0.5
                    bb, cc, ce = origin.moments(
                        x,
                        z,
                        delta[:, h[use], a[use], k[use]],
                        err[use],
                        weights[:, use],
                    )
                    b[mode, group] += np.moveaxis(bb, 2, 0) / 5
                    c[mode, group] += np.moveaxis(cc, 2, 0) / 5
                    peak = max(peak, ce)
        linear.append(b)
        quadratic.append(c)
    order = np.argsort(keys)
    b = np.concatenate(linear, axis=2)[:, :, order]
    c = np.concatenate(quadratic, axis=2)[:, :, order]
    return sorted(keys), b, c, counts, peak, prefix


def collect(i, doc, y, masks, ref, folder, held=False):
    n = i + 4 * int(held)
    dest = path(n, folder)
    assert not dest.exists()
    source = transfer.duration.path(i) if held else head.protocol.duration.path(i)
    assert t.sha(source) == ref["hash"]
    with np.load(source) as z:
        values = z["values"]
    reply, _ = (transfer.trial.forecast if held else old).inputs(i, doc)
    keys, b, c, counts, peak, prefix = matrices(doc, y, masks, values, reply)
    assert b.shape == (2, 8, 24, 3, 8, 8) and c.shape == (*b.shape, 8)
    prev = json.loads(t.path("5004-joint-bound.json").read_text())
    p = transfer.path(i) if held else parent.path(t.ROOT, i)
    assert t.sha(p) == prev["inputs"][int(held)]["hashes"][i]
    projection = 0.0
    with np.load(p) as z:
        assert keys == z["keys"].tolist()
        for k, x in (("b", b), ("c", c)):
            projection = max(projection, float(abs(x[:, :4] + x[:, 4:] - z[k]).max()))
        counts = np.array(counts)
        np.testing.assert_array_equal(counts[:, :4] + counts[:, 4:], z["counts"])
    assert projection < 1e-14 and prefix < 1e-8 and peak < 1e-14
    full = transfer.check_all(doc, y, masks, values, b, c, keys)
    np.savez_compressed(
        dest,
        run=5006 + n,
        registration=REG,
        parent=t.sha(p),
        duration=ref["hash"],
        groups=GROUPS,
        keys=keys,
        modes=t.MODES,
        arms=t.ARMS,
        methods=t.METHODS,
        b=b,
        c=c,
        counts=counts,
        error=peak,
        prefix=prefix,
        projection=projection,
        full=full,
    )
    print(
        n,
        t.sha(dest),
        counts.sum(0).tolist(),
        projection,
        peak,
        prefix,
        full,
        flush=True,
    )


def build(folder):
    assert t.sha(t.path("5005-shared-conflict.json")) == LOCK
    assert t.sha(t.path("5004-joint-bound.json")) == prior.LOCK
    with patch.object(origin, "collect", collect):
        origin.build(folder)
    docs, labels = transfer.archive()
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        ref = transfer.duration.check(i, t.ROOT)
        collect(i, doc, y, masks, ref, folder, True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, required=True)
    if not __debug__:
        p.error("Assertions required")
    head.torch.set_num_threads(1)
    assert parent.test()
    build(p.parse_args().folder)
