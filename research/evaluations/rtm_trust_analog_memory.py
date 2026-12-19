"""R1820. Retrieve disjoint training episodes and fit local reliability analytically."""

import numpy as np
import rtm_trust_receipt_project as proj
import torch

study, head, data = proj.study, proj.head, proj.data
PATH = data.root / "rtm-autoresearch-1820-analog.npz"
NAMES = ("kernel", "nearest", "uniform", "global", "weight", "omit", "use", "flipped")
EVENT = np.arange(896)
FAMILY = EVENT // 56 % 4
GROUP = EVENT // 448 * 32 + EVENT // 7 % 32


def features(z, q):
    v = study.encode(z, q).numpy()
    a, b = np.split(v, 2)
    np.testing.assert_array_equal(a, b)
    return np.concatenate([np.sqrt(a[:, 10:]), a[:, :8]], 1)


def retrieve(query, bank, training):
    assert bank.shape == (896, 16)
    if training:
        np.testing.assert_array_equal(query, bank)
    blocks = np.argsort(GROUP, kind="stable").reshape(64, 14)
    np.testing.assert_array_equal(
        GROUP[blocks], np.broadcast_to(np.arange(64)[:, None], blocks.shape)
    )
    ids, ds = [], []
    for start in range(0, len(query), 64):
        x = query[start : start + 64]
        d = ((x[:, None] - bank) ** 2).sum(-1)
        if training:
            d[FAMILY[start : start + len(x), None] == FAMILY] = np.inf
        j = blocks[np.arange(64), d[:, blocks].argmin(2)]
        r = np.arange(len(x))[:, None]
        order = np.lexsort((j, d[r, j]), axis=1)[:, :7]
        chosen = j[r, order]
        ids.append(chosen)
        ds.append(d[r, chosen])
    index, dist = map(np.concatenate, (ids, ds))
    assert np.isfinite(dist).all() and (np.diff(dist, axis=1) >= 0).all()
    assert (np.diff(np.sort(GROUP[index], axis=1), axis=1) > 0).all()
    if training:
        assert (FAMILY[index] != FAMILY[:, None]).all()
    return index, dist


def stats(pair, y, e):
    m, u, _, _ = proj.components(*pair, e)
    p = np.array([1 - e, e])[:, None]
    v = u.reshape(2, -1)
    return (p * (y - m.ravel() - v) * v).sum(0), (p * v**2).sum(0)


def weights(dist):
    v = np.exp(-4 * dist)
    return v / v.sum(-1, keepdims=True)


def strength(g, d, w, cap):
    return (1 + (w * g).sum(-1) / (0.01 + (w * d).sum(-1))).clip(0, cap)


def direct(pair, train, y, e, index, dist):
    m, u, c, limit = proj.components(*pair, e)
    g, d = stats(train, y, e)
    alt, d2 = stats(train, 1 - y, e)
    np.testing.assert_array_equal(d, d2)
    w = weights(dist)
    cap = limit.ravel()

    def local(first):
        value = g[index]
        value[:, 0] = first[index[:, 0]]
        return strength(value, d[index], w, cap)

    h = local(g)
    damaged = local(alt)
    np.testing.assert_array_equal(h, local(g))
    scales = np.stack(
        [
            h,
            strength(g[index[:, :1]], d[index[:, :1]], 1, cap),
            strength(g[index], d[index], 1 / 7, cap),
            strength(g, d, 1 / len(y), cap),
            np.ones_like(h),
            np.zeros_like(h),
            damaged,
        ]
    )
    pred = m + scales.reshape(-1, 1, *m.shape) * u
    np.testing.assert_allclose((pred * c).sum(1) - m, 0, rtol=0, atol=1e-10)
    original = pair[0][:2, ..., 1::2].sum(-1)
    assert (pred >= np.minimum(original, m) - 1e-10).all() and (
        pred <= np.maximum(original, m) + 1e-10
    ).all()
    return np.concatenate([pred[:-1], original[None], pred[-1:]]).clip(0, 1)


def inputs():
    rows, (y, original) = study.inputs()
    folds = head.base.b.fresh.read(head.base.seal.fixed.direct.data.PATH)["folds"]
    assert [v["omit"] for v in folds] == list(range(4)) * 2
    assert original[:896].all() and not original[896:].any()
    torch.testing.assert_close(*y.chunk(2))
    return rows, y[:896].numpy()


def prepare():
    rows, y = inputs()
    bank = features(*rows["train"])
    doc = {"names": np.array(NAMES), "sources": np.array(proj.SOURCES[:2])}
    for key, pair in rows.items():
        index, dist = retrieve(features(*pair), bank, key == "train")
        doc[key + "Index"] = index
        doc[key + "Distance"] = dist
        if key != "train":
            p = np.stack(
                [direct(pair, rows["train"], y, e, index, dist) for e in proj.RATES]
            )
            assert p.shape == (3, len(NAMES), 2, 256, 7)
            doc[key] = p
            doc[key + "Changes"] = (np.abs(p[:, 0] - p[:, -1]).max(1) > 1e-10).sum(
                (1, 2)
            )
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    for k in study.KEYS:
        print(k, doc[k + "Changes"])
    data.pairs.base.save(doc, PATH)
