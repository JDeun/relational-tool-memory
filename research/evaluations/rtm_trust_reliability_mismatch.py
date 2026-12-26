"""R1664. Compare sign correction with explicit detection of another history."""

import numpy as np
import rtm_trust_reliability_consistency as prior
import torch

trial, seal, mix, b = prior.trial, prior.seal, prior.mix, prior.b
PATH = seal.root / "rtm-autoresearch-1664-mismatch.npz"
LOCK = "ab75b9ed1ee922cb0c2ab61141c3350da1beafeaee3538588f85cebebb3e9d8a"
SCENARIOS = ("clean", "signal", "shared")
MODES = ("mixture", "withdraw", "sign", "received", "proxy")
TRANSITION = np.array(
    [[63 / 64, 1 / 128, 1 / 128], [1 / 8, 7 / 8, 0], [1 / 8, 0, 7 / 8]]
)


def plan():
    rng = np.random.default_rng(166401)
    donor = np.empty(256, int)
    for group in np.arange(256).reshape(-1, 16):
        order = rng.permutation(group)
        donor[order] = np.roll(order, -1)
    ids = np.arange(256)
    assert (
        (ids != donor).all()
        and (ids // 16 == donor // 16).all()
        and (np.sort(donor) == ids).all()
    )
    start = rng.integers(4, 36, size=256)
    stop = start + rng.integers(8, 21, size=256)
    t = np.arange(64)
    return donor, (t >= start[:, None]) & (t < stop[:, None])


def second_moment(names):
    direct = b.fresh.read(seal.fixed.direct.PATH)
    assert mix.digest(direct) == seal.fixed.FROZEN
    moments = []
    for m in names:
        if m in seal.MODELS:
            raw, meta = seal.fixed.verify(m, b.fresh.read(seal.raw(1041, m)))
            assert meta["valid"]
            s = raw["residual"]
        else:
            s = np.array(direct["outputs"][m]["s"])
        assert s.shape == (12288,)
        moments.append(np.mean(s**2))
    return np.array(moments)


def weights(s, u, var, other):
    assert var > 0 and other > 0 and s.shape == u.shape and s.ndim == 2
    reverse = -2 * s * u / var
    wrong = 0.5 * (np.log(var / other) + (s - u) ** 2 / var - s**2 / other)
    ratios = np.exp(np.clip(np.stack([np.zeros_like(s), reverse, wrong], -1), -8, 8))
    w = np.zeros_like(ratios)
    w[:, 0, 0] = 1
    for t in range(1, s.shape[1]):
        post = (w[:, t - 1] @ TRANSITION) * ratios[:, t]
        w[:, t] = post / post.sum(-1, keepdims=True)
    np.testing.assert_allclose(w.sum(-1), 1, atol=1e-12, rtol=0)
    return w


def predict(z, s, u, var, other):
    w = weights(s, u, var, other)
    old, _ = prior.predict(z, s, u, var)
    common = w[..., 0] * old[2] + w[..., 1] * mix.forecast(z, -s)
    off = z[..., 1].sum(-1)
    return np.stack(
        [common + w[..., 2] * old[3], common + w[..., 2] * off, old[0], old[2], old[3]]
    ), w


def apply_fault(z, s, u, var, other, donor, mask):
    bad_s = np.where(mask, s[donor], s)
    bad_u = np.where(mask, u[donor], u)
    p, w = map(
        np.stack,
        zip(
            *(
                predict(z, a, c, var, other)
                for a, c in ((s, u), (bad_s, u), (bad_s, bad_u))
            ),
            strict=True,
        ),
    )
    early = ~np.maximum.accumulate(mask, axis=1)
    for i in (1, 2):
        np.testing.assert_array_equal(p[i][:, early], p[0][:, early])
        np.testing.assert_array_equal(w[i][early], w[0][early])
        np.testing.assert_array_equal(p[i, 3][~mask], p[0, 3][~mask])
    np.testing.assert_array_equal(p[1, 3], p[2, 3])
    np.testing.assert_array_equal(p[0, 4], p[1, 4])
    return p, w


def prepare():
    assert seal.sha(prior.PATH) == LOCK
    items, _, key = seal.load()
    x = np.asarray([e["x"] for e in items])
    signals = mix.signals(x, items)
    names = list(signals)
    with np.load(prior.PATH, allow_pickle=False) as f:
        assert f["readers"].tolist() == names and str(f["source"]) == key
        u = f["proxy"]
        var = f["variance"]
        old = f["forecasts"][:, 0]
        np.testing.assert_allclose(
            (prior.features(x) @ f["matrix"] + f["bias"]).T.reshape(u.shape),
            u,
            atol=1e-12,
            rtol=0,
        )
    donor, mask = plan()
    moments = second_moment(names)
    z = mix.extract(items, x)[0]["D"].reshape(256, 64, 4, 2)
    pred = []
    probs = []
    for j, m in enumerate(names):
        s = np.asarray(signals[m]["residual"], dtype=float).reshape(256, 64)
        p, w = apply_fault(z, s, u[j], var[j], moments[j], donor, mask)
        np.testing.assert_array_equal(p[0, 2:], old[j, [0, 2, 3]])
        pred.append(p)
        probs.append(w)
    return {
        "source": np.array(key),
        "parent": np.array(LOCK),
        "readers": np.array(names),
        "scenarios": np.array(SCENARIOS),
        "modes": np.array(MODES),
        "forecasts": np.stack(pred),
        "weights": np.stack(probs),
        "moments": moments,
        "donor": donor,
        "mask": mask,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        assert set(doc) == set(f.files)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(seal.sha(PATH))
