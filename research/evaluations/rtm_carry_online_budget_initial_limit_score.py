"""R4578–4592. Apply a shared early limit before the next read, without refitting."""

import json

import numpy as np
import rtm_carry_online_budget_initial_limits as fit
import rtm_carry_online_budget_paired_readers as paired
import rtm_carry_online_budget_untied as untied
import torch

ROOT = fit.ROOT
score = fit.route.score
sha = fit.dual.model.sha
METHODS = (
    "internal",
    "direct",
    "mixed",
    "mlp",
    "linearized",
    "relationOff",
    "untied",
    "first",
    "fixed",
    "original",
    "originalDirect",
    "originalOff",
    "originalUntied",
    "strict",
    "full",
)
SEEDS = tuple(range(459201, 459207))
HASHES = {
    "4577-initial-limits": "01aefc1410b54bce34ebc9fc6bd93b587a72c6a9b7796db2b4965313453452b8",
    "4164-exposure-score": "174a087c4a09ba5a6eb49c47886ccef2c6c94cfa65bddc36c9c1d57fb16dcf54",
    "4224-untied": "e59f7440011117fd04821a2094c29278f7ee8744f248e3b6d551df7c87ea3a3e",
    "3880-trial-minimum": fit.exposure.cross.LOCK,
}


def inputs():
    data = []
    for name, lock in HASHES.items():
        p = ROOT / f"rtm-autoresearch-{name}.json"
        assert sha(p) == lock
        data.append(json.loads(p.read_text()))
    limits, ref, free, clock = data
    assert limits == fit.fit() and free["arms"][-1] == "11"
    table = np.asarray(clock["development"]["direction"]["beta"])
    assert table.shape == (256,) and ref["names"][:6] == list(METHODS[:6])
    (batch, locks, features), _ = fit.exposure.material()
    key = fit.dual.base.batch_key(batch)
    x = features["x"].reshape(-1, 16)
    with np.load(fit.dual.fit.base.rank.PATH) as f:
        h = f["h"] / f["scale"]
    values = []
    for s, lock in zip(fit.dual.train.SEEDS, ref["weights"], strict=True):
        path = fit.exposure.output(s)
        alt = untied.path("11", s)
        assert sha(path) == lock and sha(alt) == free["weights"][alt.name]
        with np.load(path) as f, np.load(alt) as g:
            np.testing.assert_array_equal(f["batch"], key)
            np.testing.assert_array_equal(f["training"], locks)
            np.testing.assert_array_equal(f["order"], g["order"])
            assert f["ordinary"].tolist() == [6, 0] and f["audit"].max() < 1e-8
            assert str(g["source"]) == lock and g["audit"].max() < 1e-10
            assert int(f["seed"]) == int(g["seed"]) == s
            fit.dual.verify(f, features["x"], h)
            np.testing.assert_allclose(
                g["scores"],
                np.einsum("bi,kij,bj->bk", x[:, :8], g["weights"], x[:, 8:]),
                atol=1e-12,
                rtol=0,
            )
            values.append(np.tanh(np.concatenate([f["scores"], g["scores"][None]])))
    limits = np.array([limits[k] for k in ("cap", "strict", "full")])
    return ref, free, (features, table, np.stack(values), limits)


def gains(panel, i, t, features, table, readers, limits, activity):
    n, p, q, w, y, v, *_ = panel
    a = p[t]
    run, lock = score.factor.alignment.SOURCES[i]
    src = ROOT / f"rtm-autoresearch-{run}-pool-inputs.npz"
    assert sha(src) == lock
    with np.load(src) as z:
        steps, flips = z["steps"], z["flips"]
    u = steps[:, 5] + 2
    np.testing.assert_array_equal(v, steps[:, 6])
    ab, ba = score.study.cross_predictions(i)[:, t]
    move, active, key = fit.cells(a, q[t], ab, ba, u, v)
    first = features[f"{n}_initial_index"].reshape(2, 256, 9)[t]
    valid = features[f"{n}_refresh_use"]
    np.testing.assert_array_equal(valid, v > u)
    last = first.copy()
    last[valid] = features[f"{n}_refresh_index"].reshape(2, -1, 9)[t]
    time = np.arange(64)
    late = valid[:, None, None] & (time >= v[:, None, None])
    current = np.where(late, last[..., None], first[..., None])
    age = (time - np.where(late, v[:, None, None], u[:, None, None])).clip(0)
    base = table[2 * (age + 64 * late) + (move > 0)]
    cut = np.where(active, limits[:, key], 1.0)
    result = np.zeros((len(METHODS), *a.shape))
    err = []
    checks = []
    counts = []
    for reader in readers:
        z = reader[:, current, (move < 0).astype(int)]
        rate = base * (1 - abs(z)) + np.maximum(z, 0)
        np.testing.assert_array_equal(rate[5], base)
        rates = np.concatenate(
            [
                np.minimum(rate, cut[0]),
                np.zeros_like(a)[None],
                np.ones_like(a)[None],
                rate[[0, 1, 5, 6]],
                np.minimum(rate[0], cut[1:]),
            ]
        )
        assert rates.min() >= 0 and rates.max() <= 1
        pred = a + rates * move
        np.testing.assert_array_equal(
            pred[[0, 1, 5, 6]][:, ~np.broadcast_to(active, a.shape)],
            pred[9:13][:, ~np.broadcast_to(active, a.shape)],
        )
        assert abs(np.where(time < u[:, None, None], pred - a, 0)).max() < 1e-14
        assert not (rates[13] > rates[0]).any() and not (rates[0] > rates[14]).any()
        event = (abs(pred[0] - pred[9]) > 1e-12) & (w[t, ..., None] > 0)
        counts.append(event.any(1))
        chk = fit.route.prior.trace.prefix.audit(np.moveaxis(pred, 0, -1), steps, flips)
        assert chk[0] > 0 and chk[1] < 1e-10
        checks.append(chk)
        original = y[:, None] - a
        direct = original**2 - (y[:, None] - pred) ** 2
        err.append(abs(direct - (2 * original - rates * move) * rates * move).max())
        result += direct / len(readers)
    assert max(err) < 2e-15
    for j, env in enumerate(("usual", "shifted")):
        changed = np.array(counts)[:, 128 * j : 128 * (j + 1)]
        label = f"{n}/{env}/{score.factor.seal.SCHEDULES[t]}"
        activity[label] = {
            "bySeed": changed.sum((1, 2)).tolist(),
            "any": int(changed.any(0).sum()),
            "all": int(changed.all(0).sum()),
        }
    return result, [checks[0][0], max(e for _, e in checks), float(max(err))]


def report():
    ref, free, args = inputs()
    activity = {}

    def validate(tag, row):
        n, label = tag.split("/", 1)
        orig = np.array(ref["trials"][n]["rows"][label])
        alt = np.array(free["rows"][tag][-1])
        return float(
            max(
                abs(row[[7, 8, 9, 10, 11]] - orig[[10, 9, 0, 1, 5]]).max(),
                abs(row[[9, 10, 12]] - alt).max(),
            )
        )

    doc = paired.evaluate(
        METHODS, SEEDS, lambda p, i, t: gains(p, i, t, *args, activity), validate
    )
    assert len(activity) == 12
    return {
        "run": 4592,
        "registration": fit.REGISTER,
        "sources": HASHES,
        "changed": activity,
        **doc,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
