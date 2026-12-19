"""R4981–4984. Compare separate coordinate reads with a duplicated mean."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_clock_split as split
import rtm_carry_online_budget_split_bound as bound

head = split.head
old = head.old
REG = "7b70abf73bbbc12f849fe9a52e89da60cad2ccb3"
MODES = ("separate", "mean")
# A linear interpolation on the average uses midpoint policies on the mixed corners.
PROJECTION = np.kron(np.array([[1, 0], [0.5, 0.5], [0.5, 0.5], [0, 1]]), np.eye(2))


def path(folder, i):
    return folder / f"rtm-autoresearch-{4981 + i}-corners.npz"


def axes(doc, t, reply):
    steps = doc["steps"]
    first, last = doc["indices"][:, t]
    due = steps[:, 5] + 2
    refresh = steps[:, 6]
    check = head.protocol.duration.factor.panel.prefix.audit
    for seed, (raw, error) in enumerate(head.evidence(doc, t, reply)):
        # Forward scan uses each coordinate only after the read becomes available.
        state = np.zeros_like(first)
        scale = (1 + np.tanh(doc["signals"][:, seed])) * 0.5
        x = np.zeros_like(raw)
        y = np.zeros_like(raw)
        for j in range(64):
            now = due == j
            late = (refresh > due) & (refresh == j)
            state[now] = first[now]
            state[late] = last[late]
            live = due <= j
            pair = scale[:, :, state]
            x[:, :6, ..., j] = pair[..., 0] * live[None, None, :, None]
            y[:, :6, ..., j] = pair[..., 1] * live[None, None, :, None]
            x[:, 6:, ..., j] = y[:, 6:, ..., j] = (
                (raw[:, 6:, ..., j] + 1) * 0.5
            ) * live[None, None, :, None]
        target = (raw + 1) * 0.5 * (np.arange(64) >= due[:, None, None])
        assert abs((x + y) * 0.5 - target).max() < 1e-14
        for z in (x, y):
            assert z.min() >= 0 and z.max() <= 1
            count, e = check(
                np.moveaxis(z.reshape(24, 256, 9, 64), 0, -1), steps, doc["flips"]
            )
            assert count > 0 and e < 1e-8
            error = max(error, e)
        yield x, y, error


def moments(x, y, d, r, w):
    # [arm, method, corner, action, request]
    size = x.shape[-1]
    mix = np.stack([(1 - x) * (1 - y), (1 - x) * y, x * (1 - y), x * y], axis=-2)
    assert abs(mix.sum(-2) - 1).max() < 1e-14
    cols = (mix[..., None, :] * d).reshape(3, 8, 8, size)
    b = (2 * cols @ (w * r).T).swapaxes(-1, -2)
    gram = np.stack([(cols * q) @ cols.swapaxes(-2, -1) for q in w], axis=-3)
    gram = (gram + gram.swapaxes(-2, -1)) * 0.5
    test = np.arange(1, 9) / 20
    delta = ((mix.swapaxes(-1, -2) @ test.reshape(4, 2)) * d.T).sum(-1)
    actual = (r**2 - (r - delta) ** 2) @ w.T
    err = float(abs(actual - (b @ test - test @ gram @ test)).max())
    assert err < 1e-14
    return b, gram, err


def collect(i, doc, y, masks, ref, folder):
    source = head.protocol.duration.path(i)
    assert head.sha(source) == ref["hash"]
    with np.load(source) as z:
        values = z["values"]
    reply, _ = old.inputs(i, doc)
    keys = []
    linear = []
    quadratic = []
    peak = prefix = 0.0
    for t, sched in enumerate(old.forecast.SCHEDULES):
        p = doc["one"][t]
        w = doc["prob"][t]
        live = np.arange(64) >= (doc["steps"][:, 5] + 2)[:, None, None]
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
        flags = (doc["flips"][h, a] & 32) != 0
        assert (k >= doc["steps"][h, 5] + 2).all()
        b = np.zeros((2, 2, 12, 3, 8, 8))
        c = np.zeros((*b.shape, 8))
        for u, v, pe in axes(doc, t, reply[t]):
            prefix = max(prefix, pe)
            for group in range(2):
                use = flags == group
                left = u[:, :, h[use], a[use], k[use]]
                right = v[:, :, h[use], a[use], k[use]]
                for mode in range(2):
                    if mode:
                        left = right = (left + right) * 0.5
                    bb, cc, ce = moments(
                        left,
                        right,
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
    parent = split.path(head.ROOT, i)
    prev = head.ROOT / "rtm-autoresearch-4978-split-score.json"
    assert (
        head.sha(prev) == bound.LOCK
        and head.sha(parent) == json.loads(prev.read_text())["inputs"][i]
    )
    with np.load(parent) as z:
        assert sorted(keys) == z["keys"].tolist()
        g = z["gains"]
    # Recover all 9 x 9 matrices, not just the fitted values.
    maps = PROJECTION @ head.VERTEX.T
    terms = b @ maps * 0.5
    restored = terms[..., None, :] + terms[..., :, None] - maps.T @ c @ maps
    check = float(abs(restored - g).max())
    assert check < 1e-14
    for j in [2, 6, 7]:
        np.testing.assert_array_equal(b[0, :, :, :, j], b[1, :, :, :, j])
        np.testing.assert_array_equal(c[0, :, :, :, j], c[1, :, :, :, j])
    assert b.shape == (2, 2, 24, 3, 8, 8) and c.shape == (*b.shape, 8)
    dest = path(folder, i)
    assert not dest.exists()
    np.savez_compressed(
        dest,
        run=4981 + i,
        registration=REG,
        parent=head.sha(parent),
        modes=MODES,
        groups=split.GROUPS,
        keys=sorted(keys),
        arms=bound.ARMS,
        methods=head.METHODS,
        b=b,
        c=c,
        error=peak,
        prefix=prefix,
        projection=check,
    )
    print(i, head.sha(dest), peak, prefix, check, flush=True)


def build(folder):
    checks = head.ROOT / "rtm-autoresearch-4968-duration-checks.json"
    assert (
        head.sha(checks)
        == "bebb0fc1a5605e88cc63268e9ef9518f56f6e2f79efea87706fe912920d6157e"
    )
    items, key, docs = old.trial.seal.load()
    pub, files, labels = old.trial.outcomes(items, key)
    assert head.sha(old.value.TRIAL) == old.value.LOCK
    ref = json.loads(old.value.TRIAL.read_text())
    assert (
        pub == ref["publication"]
        and key == ref["seal"]
        and {str(k): v for k, v in files.items()} == ref["sources"]
    )
    for i, (doc, label, check) in enumerate(
        zip(docs, labels, json.loads(checks.read_text())["data"], strict=True)
    ):
        collect(i, doc, *label, check, folder)


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, required=True)
    if not __debug__:
        p.error("Assertions required")
    head.torch.set_num_threads(1)
    build(p.parse_args().folder)
