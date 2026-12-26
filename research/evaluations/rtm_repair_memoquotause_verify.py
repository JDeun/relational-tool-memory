"""R8049. Rebuild counterfactual edges directly from southern observation records."""

from itertools import product

import numpy as np

GROUPS = tuple(product(("openapi", "mcp"), ("amber", "slate")))


def _rows(d):
    south = np.flatnonzero(d["site"] == "south")
    if d["site"].shape != (128,) or len(south) != 64:
        raise ValueError("Expected 64 southern records")
    rows = {}
    for row, i in enumerate(south):
        group = GROUPS.index((d["transport"][i], d["preferred"][i]))
        old, rel, mode = (d[k].item(i) for k in ("past", "reliability", "mode"))
        if (
            old not in (0, 1)
            or rel not in (0, 1)
            or mode not in range(4)
            or old != d["old"][i]
            or d["current"][i] != (mode != 0)
            or d["probe"][i] != (mode != 1)
        ):
            raise ValueError("Inconsistent public observations")
        rows[group, int(old), int(rel), mode] = row
    if len(rows) != 64:
        raise ValueError("Incomplete counterfactual grid")
    return rows


def _actions(a, shape):
    if (
        a.shape != shape
        or a.dtype.kind not in "iu"
        or not np.isin(a[..., 0], (0, 1)).all()
        or not np.isin(a[..., 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Expected a constrained lane and amount")
    # Codes 1..8 are amber, 9..16 are slate. Each edge counts at most once.
    return 8 * a[..., 0] + a[..., 1]


def verify(d, y, z):
    rows = _rows(d)
    neural = _actions(y["pred"], (2, 64, 10, 2))
    table = _actions(y["direct"], (64, 5, 2))
    action = np.concatenate((neural, np.broadcast_to(table[:, :1], (2, 64, 1))), axis=2)
    groups = np.ones((2, 11, 4, 3), dtype=bool)
    changes = np.zeros((2, 11, 3, 2), dtype=int)
    aliases = np.zeros((2, 11), dtype=int)
    flips = np.zeros(2, dtype=int)
    for (g, old, rel, mode), row in rows.items():
        preferred = int(GROUPS[g][1] == "slate")
        if mode < 2:
            expected = 8 * (preferred ^ mode) + 8
        else:
            expected = 8 * preferred + 6 + (old ^ rel)
        groups[:, :, g, int(mode >= 2)] &= action[:, row] == expected
        opposite = rows[g, 1 - old, rel, mode]
        flips += action[:, row, 7] != action[:, opposite, 0]
        if mode == 3:
            aliases += action[:, row] != action[:, rows[g, old, rel, 2]]
            continue
        if old == 0:
            changes[:, :, mode, 0] += action[:, row] != action[:, opposite]
        if rel == 0:
            changes[:, :, mode, 1] += action[:, row] != action[:, rows[g, old, 1, mode]]
    groups[..., 2] = groups[..., 0] & groups[..., 1]
    counts = groups.sum(axis=2)
    result = {
        "groups": groups,
        "counts": counts,
        "changes": changes,
        "aliases": aliases,
        "flips": flips,
        "pass": (counts[:, 0, 2] >= 3) & ~aliases.any(1) & (flips == 0),
    }
    for key, expected in result.items():
        if z[key].shape != expected.shape or z[key].dtype.kind != expected.dtype.kind:
            raise ValueError(f"Unexpected {key} shape or dtype")
        np.testing.assert_array_equal(z[key], expected, err_msg=key)
    return result


def report(*, save=False):
    import rtm_repair_memoquotause_policy as p

    d = p.io.load(p.base.DEST, p.PINS[8041])
    y = p.io.load(p.base.file(8044, "policy"), p.PINS[8044])
    z = p.io.load(p.file(8048, "score"), p.PINS[8048])
    result = verify(d, y, z)
    meta = {
        "run": 8049,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (8041, 8044, 8047, 8048)],
        "layout": "Rebuild southern groups by transport and preference. Recompute modal actions from history and reliability, enumerate unordered changes, test indistinguishable policies and match reversed histories to original slot actions.",
    }
    if save:
        p.io.save(p.file(8049, "verify"), meta, result)
    return meta, result


if __name__ == "__main__":
    report(save=True)
