"""R1362–63. Bound restoration odds when reconciling two internal signals."""

import numpy as np
import rtm_trust_nested_score as prior
import torch

old, t, b = prior.study, prior.t, prior.b
PATH = t.root / "rtm-autoresearch-1363-capped.json.gz"
CAPS = (1, 2, 8)
PRIMARY = "cap2"


def project(e, l, r, k, missing_before, missing_active):
    assert k >= 1 and np.all((0 <= r) & (r <= 1))
    low = r / (r + k * (1 - r))
    high = k * r / (k * r + 1 - r)
    # A fixed difference d leaves one scalar, with 0 <= l <= 1-d.
    # On a missing endpoint its coordinate is fixed even if the supplied
    # unconstrained score is incompatible with the original support.
    desired = np.where(missing_before, 1.0 - l, np.where(missing_active, e, e - l))
    d = np.clip(desired, low, high)
    live = np.clip((e + l - d) / 2, 0, 1 - d)
    live = np.where(missing_before, 1 - d, live)
    live = np.where(missing_active, 0, live)
    before = np.where(missing_before, 0, 1 - d - live)
    assert np.all(d >= low - 1e-12) and np.all(d <= high + 1e-12)
    return before, live, d


def adjust(z, u, v, k):
    before, c, f, r = z.sum(2).T
    active = c + f
    a = (active + r) * np.exp(16 * u)
    d = active * np.exp(16 * v)
    e = a / (before + a)
    l = d / (before + r + d)
    b0, live, returned = project(e, l, r.clip(0, 1), k, before == 0, active == 0)
    mass = np.stack([b0, live, live, returned], axis=1)
    prev = np.stack([before, active, active, r], axis=1)
    y = (
        np.divide(z, prev[:, :, None], out=np.zeros_like(z), where=prev[:, :, None] > 0)
        * mass[:, :, None]
    )
    assert y.min() >= 0
    np.testing.assert_allclose(y.sum((1, 2)), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(y[z == 0], 0.0)
    return y


def read(z, u, v, k):
    y = adjust(z, u, v, k)
    return t.p.pack(
        {
            label: t.p.direct.split(p.clip(0, 1))
            for label, p in (
                ("tool", y[:, :, 1].sum(1)),
                ("active", y[:, 1:3].sum((1, 2))),
            )
        }
    )


def prepare():
    original = b.fresh.read(old.PATH)
    assert t.digest(original) == prior.LOCK
    z, a, d, base = t.inputs()
    zero = np.zeros(len(z))
    for k in CAPS:
        assert t.p.error(read(z, zero, zero, k), base) < 1e-12
    direct = {
        f"cap{k}_{ka}_{kd}": read(z, u, v, k)
        for k in CAPS
        for ka, u in (a | {"off": zero}).items()
        for kd, v in (d | {"off": zero}).items()
        if ka != "off" or kd != "off"
    }
    assert len(direct) == 129
    models = {}
    for m, entry in original["models"].items():
        files = [t.root / f"rtm-autoresearch-{i}-{m}.json.gz" for i in (1041, 1056)]
        assert [b.decoder.sha256_file(p) for p in files] == entry["sha256"]
        x, y = (
            {k: np.asarray(q) for k, q in b.fresh.read(path)["predictions"].items()}
            for path in files
        )
        u, v = x["residual"], y["residual"]
        assert t.p.error(old.read(z, u, v), entry["outputs"]["nested"]) <= 1e-12
        pred = {f"cap{k}": read(z, u, v, k) for k in CAPS}
        pred.update(
            {
                "capNoEvent": read(z, zero, v, 2),
                "capNoLive": read(z, u, zero, 2),
                "capDirectEvent": read(z, a["time_bilinear"], v, 2),
                "capDirectLive": read(z, u, d["live_bilinear"], 2),
            }
        )
        checks = {}
        for key in ("removed", "retracted", "currentOnly", "restored"):
            for code, one, two, ref in (
                ("both", x[key], y[key], base),
                ("event", x[key], v, pred["capNoEvent"]),
                ("live", u, y[key], pred["capNoLive"]),
            ):
                checks[key + code] = t.p.error(
                    read(z, one, two, 2), pred[PRIMARY] if key == "restored" else ref
                )
        checks["first"] = float(abs(adjust(z, u, v, 2)[::64] - z[::64]).max())
        assert max(checks.values()) <= 1e-6
        recovered = {
            "base": z[:, 3].sum(1).tolist(),
            "nested": old.update(z, u, v)[0][:, 3].sum(1).tolist(),
            **{f"cap{k}": adjust(z, u, v, k)[:, 3].sum(1).tolist() for k in CAPS},
        }
        models[m] = {"outputs": pred, "checks": checks, "return": recovered}
    return {
        "run": 1363,
        "primary": PRIMARY,
        "parent": prior.LOCK,
        "direct": direct,
        "models": models,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert doc == b.fresh.read(PATH)
    print(
        t.digest(doc), {m: max(v["checks"].values()) for m, v in doc["models"].items()}
    )
