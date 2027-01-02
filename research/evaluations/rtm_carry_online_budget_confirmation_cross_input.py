"""R5575. Pair verified histories on visible prefixes and cross two experiences with two relations."""

import numpy as np
import rtm_carry_online_budget_confirmation_record_match as prev
import torch

s, m, source = prev.s, prev.m, prev.source
REG = "eff00ba868bb9fd447415389a3e3fcdcd3f62b03"
LOCK = "7e6aa0dfaaa8b4d75af95f8d15b1ff03b19ceef4bfabf56fdf3f353a89a2e216"
GEMMA = (
    "1dbab7bef5246ea38e079202585b23cb7dba82c04a290316919c6c0d47213d8d",
    "a23420ee9fd555b707dab386177de2b1a1a5753445bf9ea8ad96779c8a259d77",
)
DEST = source.ROOT / "rtm-autoresearch-5575-confirmation-cross-input.npz"


def select(flips, first, seen):
    if first.shape != (2, len(flips)) or seen not in (6, 7, 8):
        raise ValueError("Invalid visible paths")
    mask = (1 << seen) - 1
    paths = {}
    for b, code in enumerate(flips):
        key = int(code) & mask
        prior = paths.setdefault(key, b)
        if not np.array_equal(first[:, prior], first[:, b]):
            raise ValueError("First check changes across identical prefixes")
    pairs = []
    for key, i in paths.items():
        if key & 32 == 0 and key ^ 32 in paths:
            j = paths[key ^ 32]
            for t in (0, 1):
                if first[t, i] != first[t, j]:
                    raise ValueError("Different first checks")
                pairs.append((0, t, i, t, j))
        if first[0, i] != first[1, i]:
            pairs.append((1, 0, i, 1, i))
    return pairs


def cross(records):
    if records.shape[-3:] != (2, 2, 8) or not np.isfinite(records).all():
        raise ValueError("Expected paired writes")
    e = records[..., 0, :].copy()
    r = records[..., 1, :]
    saved = e[..., 1:4].copy()
    e[..., 1:4] = 0
    np.testing.assert_array_equal(e[..., 0, [0, 7]], e[..., 1, [0, 7]])
    x = np.stack(np.broadcast_arrays(e[..., :, None, :], r[..., None, :, :]), -2)
    np.testing.assert_array_equal(
        x[..., 0, :, 0, :], x[..., 0, 0, 0, :][..., None, :].repeat(2, -2)
    )
    np.testing.assert_array_equal(
        x[..., 1, :, 0, :], x[..., 1, 0, 0, :][..., None, :].repeat(2, -2)
    )
    np.testing.assert_array_equal(x[..., 0, :, 1, :], x[..., 1, :, 1, :])
    restored = x[..., [0, 1], [0, 1], :, :].copy()
    restored[..., 0, 1:4] = saved
    np.testing.assert_array_equal(restored, records)
    return x


def panel(j, ref):
    i = j % 4
    read = m.r.pool.fixed.transfer.read if j >= 4 else source.read
    with (
        read(f"{5233 + i}-replication-inputs") as d,
        read(f"{5241 + i}-variance-scores") as f,
        m.mix.history(j) as z,
    ):
        steps, flips, first = d["steps"], d["flips"], f["first"]
        np.testing.assert_array_equal(steps, z[f"steps{i}"])
    assert ref["onset-hidden.npz"][j] == source.sha(m.memory.path(j))
    _, (index, origin, stored) = m.memory.load(j)
    with np.load(m.memory.path(j)) as z:
        for key, item in zip(
            ("index", "prior", "records"), (index, origin, stored), strict=True
        ):
            np.testing.assert_array_equal(z[key], item)
    at = m.mix.times(steps)
    keys = []
    raw = []
    gap = 0.0
    for a in (0, 1):
        for h in range(len(steps)):
            if a and at[0, h] == at[1, h]:
                continue
            seen = int((steps[h] <= at[a, h]).sum())
            codes = flips[h] & ((1 << seen) - 1)
            rows = stored[index[a, :, h]]
            for b, code in enumerate(codes):
                near = rows[:, codes == code]
                gap = max(gap, float(abs(near - rows[:, b : b + 1]).max()))
            links = select(flips[h], first[:, h], seen)
            assert links == select(
                flips[h] ^ (255 ^ ((1 << seen) - 1)), first[:, h], seen
            )
            for task, t, b, u, c in links:
                keys.append((j, task, h, a, t, b, u, c))
                raw.append(rows[[t, u], [b, c]])
    assert gap < 1e-10, gap
    keys = np.array(keys)
    assert set(keys[:, 1]) == {0, 1}
    print(
        j,
        len(keys),
        [len(set(keys[keys[:, 1] == k, 2])) for k in (0, 1)],
        gap,
        flush=True,
    )
    return keys, cross(np.stack(raw)), gap


def report():
    assert source.sha(prev.DEST) == LOCK
    import json

    ref = json.loads(prev.DEST.read_text())["files"]
    panels = [panel(j, ref) for j in range(8)]
    meta, x, gaps = zip(*panels, strict=True)
    xx = np.concatenate(x)
    records, index = np.unique(xx.reshape(-1, 16), axis=0, return_inverse=True)
    records = records.reshape(-1, 2, 8)
    index = index.reshape(*xx.shape[:-2])
    np.testing.assert_array_equal(records[index], xx)
    assert index.shape == (len(xx), 2, 2)
    files = [
        source.ROOT / f"rtm-autoresearch-{key}.npz"
        for key in ("5461-confirmation-input", "5462-confirmation-gemma")
    ]
    assert tuple(map(source.sha, files)) == GEMMA
    locks, ws = m.memory.hidden.weights()
    with np.load(files[0]) as old, np.load(files[1]) as gold:
        assert tuple(old["weights"]) == tuple(gold["weights"]) == tuple(locks)
        assert str(gold["input"]) == GEMMA[0] and str(gold["names"][0]) == "internal"
        w = old["w"]
        np.testing.assert_array_equal(w, torch.stack(ws))
        probe = np.linspace(0, len(old["x"]) - 1, 48, dtype=int)
        legacy = old["x"][probe]
        target = gold["scores"][:, 0][:, probe]
    data = {
        "run": 5575,
        "registration": REG,
        "source": LOCK,
        "gemma": GEMMA,
        "weights": locks,
        "w": w,
        "legacy": legacy,
        "target": target,
        "probe": probe,
        "x": records,
        "index": index,
        "key": np.concatenate(meta),
        "errors": gaps,
        "columns": "panel task history write scheduleA pathA scheduleB pathB",
        "tasks": ["reply", "schedule"],
        "axes": "pair experience relation",
    }
    if not DEST.exists():
        with DEST.open("xb") as f:
            np.savez_compressed(f, **data)
    with np.load(DEST) as z:
        assert set(z.files) == set(data)
        for k, v in data.items():
            np.testing.assert_array_equal(z[k], v)
    print(len(xx), len(records))
    print(source.sha(DEST))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    report()
