"""R1537. Compare memory in the same history with and without an intervention."""

import numpy as np
import rtm_age_audit_recovery_score as previous
import torch

seal = previous.seal
j = previous.r.j
PATH = seal.root / "rtm-autoresearch-1537-contrast.json.gz"
MODES = ("contrast", "withOnly", "withoutOnly")


def features(a, b, scale, mode):
    assert mode in MODES
    x = j.features(a, scale, "joint")
    z = j.features(b, scale, "joint")
    if mode == "contrast":
        return torch.cat((x, z - x), 1)
    t = x if mode == "withOnly" else z
    return torch.cat((t, t * t[:, :1]), 1)


def paired(rows, test, old, before):
    direct = j.b.fresh.read(j.review.direct.PATH)["outputs"]
    for name, a, v, metadata in j.signals(rows, test):
        if name == "tv":
            b = j.tv(old)
            other = {"residual": j.tv(before)}
        elif name in seal.MODELS:
            raw = j.b.fresh.read(seal.raw(1083, name))
            prior, _, _ = j.review.verify(name, raw, seal.raw(1075, name))
            b = prior["residual"]
            raw = j.b.fresh.read(seal.raw(1085, name))
            other = {k: np.asarray(x[:8192]) for k, x in raw["predictions"].items()}
        else:
            row = direct["slot_" + name]
            b = j.transfer.transfer(old, name, row["matrix"])
            np.testing.assert_array_equal(b, row["s"])
            other = {"residual": j.transfer.transfer(before, name, row["matrix"])}
        yield name, a, b, v, other, metadata


def run():
    rows, y = j.training()
    old = j.b.fresh.read(j.transfer.source.PATH)
    assert seal.digest(old) == j.transfer.source.LOCK
    old = old["held"]["x"]
    items, models, key = seal.load()
    _, pair, base, _ = seal.inputs()
    before, test = pair.tolist()
    q, h = j.masses(rows), j.masses(test)
    post = (
        np.arange(64)[None, :]
        >= np.array([c["step"] for e in items for c in e["choices"]])[:, None]
    )
    same = (pair[0] == pair[1]).all(-1)
    assert same[~post].all()
    predictions, weights, checks, masks = {}, {}, {}, {}
    valid = np.asarray([e["matched"] for e in items], bool)
    for name, a, b, x, z, _ in paired(rows, test, old, before):
        scale = float(np.sqrt(np.mean(a**2)))
        u, v = x["residual"], z["residual"]
        unchanged = (np.asarray(rows) == np.asarray(old)).all(-1).ravel()
        np.testing.assert_array_equal(a[unchanged], b[unchanged])
        np.testing.assert_array_equal(u[same.ravel()], v[same.ravel()])
        if name in models:
            original = models[name]["predictions"]
            for i, (k, val) in enumerate((("before", v), ("after", u))):
                np.testing.assert_allclose(
                    seal.forecasts.forecast(pair[i], val),
                    np.asarray(original[k])[valid],
                    atol=1e-10,
                    rtol=0,
                )
        for mode in MODES:
            ident = name + "_" + mode
            params = j.fit_features(q, features(a, b, scale, mode), y, "joint", scale)
            weights[ident] = params
            w = torch.tensor(params["matrix"], dtype=torch.float64)
            assert w.shape == (4, 3)

            def forecast(left, right, w=w, mode=mode, scale=scale):
                f = features(left, right, scale, mode)
                return j.predict(h, f, w, "joint").numpy().reshape(-1, 64)

            p = forecast(u, v)
            predictions[ident] = seal.forecasts.expand(items, p).tolist()
            if mode == "contrast" and name in models:
                blank = np.zeros_like(u)
                masks[name] = {
                    "removeBefore": forecast(u, blank).tolist(),
                    "removeAfter": forecast(blank, v).tolist(),
                }
            errors = {"first": float(abs(p[:, 0] - base[1, :, 0]).max())}
            for k in ("removed", "retracted", "currentOnly", "restored"):
                left = x.get(k, u if k == "restored" else np.zeros_like(u))
                right = z.get(k, v if k == "restored" else np.zeros_like(v))
                restored = forecast(left, right)
                errors[k] = float(
                    abs(restored - (p if k == "restored" else base[1])).max()
                )
            checks[ident] = errors
            assert max(errors.values()) <= 1e-6
    return {
        "run": 1537,
        "source": key,
        "training": j.review.INPUTS,
        "targetDigest": seal.digest(y.tolist()),
        "predictions": predictions,
        "weights": weights,
        "checks": checks,
        "masks": masks,
        "unchanged": int(same.sum()),
        "beforeStep": int((~post).sum()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    j.b.fresh.write(PATH, run())
    print(seal.sha(PATH))
