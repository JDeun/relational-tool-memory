"""R5583. Cross two chronologically available records from the same history and path."""

import json

import numpy as np
import rtm_carry_online_budget_confirmation_cross_input as pair
import rtm_carry_online_budget_confirmation_cross_read as read
import torch

REG = "9138b14bca1d47ff672436d864f675af530b944c"
LOCK = read.LOCK
m, source = pair.m, pair.source
DEST = source.ROOT / "rtm-autoresearch-5583-confirmation-temporal-input.npz"


def mask(records):
    masked = records.copy()
    masked[..., 1, [1, 5, 6]] = 0
    cells = pair.cross(masked)
    if cells[..., 0, 1:4].any() or cells[..., 1, [1, 5, 6]].any():
        raise ValueError("Visible check or state marker")
    restored = cells[..., [0, 1], [0, 1], :, :].copy()
    restored[..., 0, 1:4] = records[..., 0, 1:4]
    restored[..., 1, [1, 5, 6]] = records[..., 1, [1, 5, 6]]
    np.testing.assert_array_equal(restored, records)
    return cells


def prefix_gap(records, flips, steps, at):
    n = (steps <= at[:, None]).sum(1)
    prefix = flips & ((1 << n[:, None]) - 1)
    gap = 0.0
    for b in range(1, flips.shape[1]):
        h, c = np.where(prefix[:, :b] == prefix[:, b : b + 1])
        if len(h):
            gap = max(gap, float(abs(records[:, h, c] - records[:, h, b]).max()))
    if gap >= 1e-10:
        raise ValueError("Different records before divergence")
    return gap


def panel(j, files):
    i = j % 4
    assert files["onset-hidden.npz"][j] == source.sha(m.memory.path(j))
    assert files["cause-mix.npz"][j] == source.sha(m.mix.path(j))
    load = m.r.pool.fixed.transfer.read if j >= 4 else source.read
    with load(f"{5233 + i}-replication-inputs") as f, m.mix.history(j) as z:
        steps, flips = f["steps"], f["flips"]
        np.testing.assert_array_equal(steps, z[f"steps{i}"])
    _, (index, _, data) = m.memory.load(j)
    with np.load(m.memory.path(j)) as f:
        np.testing.assert_array_equal(f["index"], index)
        np.testing.assert_array_equal(f["records"], data)
    times = m.mix.times(steps)
    writes = data[index]
    gaps = [prefix_gap(writes[a], flips, steps, times[a]) for a in (0, 1)]
    distinct = times[1] > times[0]
    np.testing.assert_array_equal(writes[0, :, ~distinct], writes[1, :, ~distinct])
    np.testing.assert_array_equal(writes[0, ..., 1, 1], writes[1, ..., 1, 1])
    observed = (flips >> 5) & 1
    np.testing.assert_array_equal(
        writes[0, ..., 1, 1] > 0, np.broadcast_to(observed, (2, *observed.shape))
    )
    active = np.broadcast_to(distinct[None, :, None], index.shape[1:])
    raw = np.moveaxis(writes, 0, -3)
    cells = mask(raw[active])
    print(
        j,
        int(distinct.sum()),
        int((distinct & (times[1] < 63)).sum()),
        len(cells),
        max(gaps),
        flush=True,
    )
    return cells, active, times, observed, gaps


def report():
    assert source.sha(pair.DEST) == LOCK and source.sha(pair.prev.DEST) == pair.LOCK
    files = json.loads(pair.prev.DEST.read_text())["files"]
    panels = [panel(j, files) for j in range(8)]
    parts, active, times, observed, errors = [
        np.concatenate(v) if k == 0 else np.stack(v)
        for k, v in enumerate(zip(*panels, strict=True))
    ]
    rows, idx = np.unique(parts.reshape(-1, 16), axis=0, return_inverse=True)
    idx = idx.reshape(-1, 2, 2)
    full = np.full((*active.shape, 2, 2), -1, dtype=np.int64)
    full[active] = idx
    x = rows.reshape(-1, 2, 8)
    np.testing.assert_array_equal(x[full[active]], parts)
    assert (full[~active] == -1).all()
    with np.load(pair.DEST) as f:
        w, weights = f["w"], f["weights"]
    saved = {
        "run": 5583,
        "registration": REG,
        "source": LOCK,
        "w": w,
        "weights": weights,
        "index": full,
        "x": x,
        "errors": errors,
        "times": times,
        "observed": observed,
        "axes": "panel schedule history path experienceTime relationTime",
        "absent": -1,
    }
    print(len(parts), len(x))
    print(read.write_arrays(DEST, **saved))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    report()
