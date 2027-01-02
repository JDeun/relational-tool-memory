"""R1338. Replay both internal writes and lock observable trust strata."""

import numpy as np
import rtm_trust_occurrence_live_score as score
import torch

t = score.study
b, digest = t.b, t.digest
PATH = t.root / "rtm-autoresearch-1338-corners.json.gz"
KEYS = ("off", "noLive", "noEvent", "hierarchy")


def odds(p, q, u):
    a = p * np.exp(16 * u)
    return np.divide(a, a + q, out=np.zeros_like(p), where=a + q > 0)


def blend(z, u, v, a, d):
    before, change, _, returned = z.sum(-1).T
    h = change + returned

    def fraction(p, q, s, w):
        lo = odds(p, q, 0.0)
        hi = odds(p, q, s)
        scale = np.divide(
            odds(p, q, s * w) - lo, hi - lo, out=np.zeros_like(p), where=hi != lo
        )
        return scale.clip(0, 1)

    x = fraction(h, before, u, a)
    y = fraction(change, returned, v, d)
    return np.stack([(1 - x) * (1 - y), x * (1 - y), (1 - x) * y, x * y], 1)


def groups(z, corners):
    state = z.sum(-1).argmax(1)
    b, h, c, _ = corners.T
    signed = 4 * state + 2 * (h - b > 1e-12) + (c - b > 1e-12)
    detail = 8 * signed + 4 * (b >= 0.5) + np.arange(len(b)) % 64 // 16
    return {
        "constant": np.zeros_like(state),
        "state": state,
        "signs": signed,
        "detail": detail,
    }


def flat(pred):
    return np.concatenate(
        [np.asarray(pred["tool"][k]).ravel() for k in ("pairs", "mixed")]
    )


def prepare():
    z, _, _, off = t.inputs()
    doc = b.fresh.read(t.INTERNAL)
    assert digest(doc) == score.INTERNAL
    models = {}
    for m, entry in doc["models"].items():
        files = [t.root / f"rtm-autoresearch-{i}-{m}.json.gz" for i in (1041, 1056)]
        assert [b.decoder.sha256_file(p) for p in files] == entry["sha256"]
        u, v = (np.asarray(b.fresh.read(p)["predictions"]["residual"]) for p in files)
        data = entry["outputs"] | {"off": off}
        corners = np.stack([flat(data[k]) for k in KEYS], 1)
        assert corners.shape == (12288, 4)

        def check(a, d, u=u, v=v, corners=corners):
            pred = t.update(z, a * u, d * v)[:, :, 1].sum(1)
            weights = blend(z, u, v, a, d)
            np.testing.assert_allclose(weights.sum(1), 1.0, atol=1e-12, rtol=0)
            return float(np.abs(pred - (weights * corners).sum(1)).max())

        rng = np.random.default_rng(133801)
        for j, (a, d) in enumerate([(0, 0), (1, 0), (0, 1), (1, 1)]):
            np.testing.assert_allclose(
                t.update(z, a * u, d * v)[:, :, 1].sum(1),
                corners[:, j],
                rtol=0,
                atol=1e-12,
            )
        drift = max(check(*rng.random((2, len(z)))) for _ in range(8))
        assert drift < 1e-12
        keys = groups(z, corners)
        models[m] = {
            "corners": corners.tolist(),
            "drift": drift,
            "strata": {k: v.tolist() for k, v in keys.items()},
        }
    return {
        "run": 1338,
        "source": score.INTERNAL,
        "order": list(KEYS),
        "models": models,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    x = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, x)
    assert x == b.fresh.read(PATH)
    print(digest(x), [v["drift"] for v in x["models"].values()])
