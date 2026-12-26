"""R4986–4989. Distinguish the arrival of a new observation from passage of time."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_coordinate_corners as origin

head = origin.head
old = head.old
REG = "b0c7222b0b54ca45e7ee8b83e09349b02f3cec73"
LOCK = "cff2d47e07c58462e016561e409fa2caf072d3c0273890f31916fc2fd7b2acab"
GROUPS = tuple(f"{s}/{t}" for s in origin.split.GROUPS for t in ("initial", "later"))


def path(folder, i):
    return folder / f"rtm-autoresearch-{4986 + i}-later.npz"


def later(steps):
    due = steps[:, 5] + 2
    k = np.arange(64)
    seen = steps[:, 6:8]
    assert seen.shape == (len(due), 2) and (seen[:, 0] < seen[:, 1]).all()
    flags = ((seen[..., None] > due[:, None, None]) & (seen[..., None] <= k)).any(1)
    state = np.zeros(len(due), bool)
    for j in k:
        state |= (seen == j).any(1) & (j > due)
        np.testing.assert_array_equal(flags[:, j], state)
    assert not flags[k <= due[:, None]].any()
    return flags


def test():
    steps = np.array(
        [
            [0, 1, 2, 3, 4, 5, 6, 7],
            [0, 1, 2, 3, 4, 5, 6, 12],
            [0, 1, 2, 3, 4, 5, 7, 12],
            [0, 1, 2, 3, 4, 5, 8, 12],
        ]
    )
    expected = np.arange(64) >= np.array([64, 12, 12, 8])[:, None]
    np.testing.assert_array_equal(later(steps), expected)
    for j in range(64):
        alt = steps.copy()
        alt[:, 6:] += np.where(alt[:, 6:] > j, 8, 0)
        np.testing.assert_array_equal(later(alt)[:, : j + 1], expected[:, : j + 1])
    return True


def matrices(doc, y, masks, values, reply):
    keys = []
    linear = []
    quadratic = []
    counts = []
    peak = prefix = 0.0
    due = doc["steps"][:, 5] + 2
    seen = later(doc["steps"])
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
        counts.append(np.bincount(flags, minlength=4))
        b = np.zeros((2, 4, 12, 3, 8, 8))
        c = np.zeros((*b.shape, 8))
        for u, v, pe in origin.axes(doc, t, reply[t]):
            prefix = max(prefix, pe)
            for group in range(4):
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


def collect(i, doc, y, masks, ref, folder):
    source = head.protocol.duration.path(i)
    assert head.sha(source) == ref["hash"]
    with np.load(source) as z:
        values = z["values"]
    reply, _ = old.inputs(i, doc)
    keys, b, c, counts, peak, prefix = matrices(doc, y, masks, values, reply)
    prev = head.ROOT / "rtm-autoresearch-4985-coordinate-game.json"
    parent = origin.path(head.ROOT, i)
    assert (
        head.sha(prev) == LOCK
        and head.sha(parent) == json.loads(prev.read_text())["files"][i]
    )
    with np.load(parent) as z:
        assert z["keys"].tolist() == sorted(keys)
        projection = max(
            float(abs(x[:, ::2] + x[:, 1::2] - z[name]).max())
            for name, x in (("b", b), ("c", c))
        )
    assert projection < 1e-14 and b.shape == (2, 4, 24, 3, 8, 8)
    dest = path(folder, i)
    assert not dest.exists()
    np.savez_compressed(
        dest,
        run=4986 + i,
        registration=REG,
        parent=head.sha(parent),
        modes=origin.MODES,
        groups=GROUPS,
        keys=sorted(keys),
        arms=origin.bound.ARMS,
        methods=head.METHODS,
        b=b,
        c=c,
        counts=counts,
        error=peak,
        prefix=prefix,
        projection=projection,
    )
    print(i, head.sha(dest), peak, prefix, projection, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path)
    p.add_argument("--check", action="store_true")
    if not __debug__:
        p.error("Assertions required")
    args = p.parse_args()
    assert test()
    if args.check:
        print("true")
    elif args.folder:
        head.torch.set_num_threads(1)
        with patch.object(origin, "collect", collect):
            origin.build(args.folder)
    else:
        p.error("provide --folder or --check")
