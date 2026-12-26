"""R1359–60. Project occurred and active scores onto the nested event constraints."""

import numpy as np
import rtm_trust_occurrence_live_score as old
import torch

t, b = old.study, old.b
root = t.root
PATH = root / "rtm-autoresearch-1360-nested.json.gz"
PRIMARY = "nested"


def update(z, u, v):
    assert z.shape == (len(u), 4, 2) and u.shape == v.shape == (len(z),)
    assert z.min() >= 0 and np.abs(u).max() <= 1 and np.abs(v).max() <= 1
    m = z.sum(2)
    np.testing.assert_allclose(m.sum(1), 1, atol=1e-10, rtol=0)
    before, change, fault, returned = m.T
    active = change + fault
    a = (active + returned) * np.exp(16 * u)
    c = active * np.exp(16 * v)
    e = a / (before + a)
    l = c / (before + returned + c)
    conflict = l > e
    bind = conflict | (returned == 0)
    pooled = (l + e) / 2
    e, l = np.where(bind, pooled, e), np.where(bind, pooled, l)
    scale = np.divide(l, active, out=np.zeros_like(l), where=active > 0)
    mass = np.stack([1 - e, change * scale, fault * scale, e - l], axis=1)
    np.testing.assert_array_equal(mass[m == 0], 0.0)
    conditional = np.divide(
        z, m[:, :, None], out=np.zeros_like(z), where=m[:, :, None] > 0
    )
    y = conditional * mass[:, :, None]
    assert y.min() >= 0
    np.testing.assert_array_equal(y[z == 0], 0.0)
    np.testing.assert_allclose(y[:, 1:].sum((1, 2)), e, rtol=0, atol=1e-12)
    np.testing.assert_allclose(y[:, 1:3].sum((1, 2)), l, rtol=0, atol=1e-12)
    np.testing.assert_allclose(y.sum((1, 2)), 1, rtol=0, atol=1e-12)
    return y, conflict


def read(z, u, v):
    y, _ = update(z, u, v)
    return t.p.pack(
        {
            k: t.p.direct.split(p.clip(0, 1))
            for k, p in (("tool", y[:, :, 1].sum(1)), ("active", y[:, 1:3].sum((1, 2))))
        }
    )


def prepare():
    z, a, d, base = t.inputs()
    zero = np.zeros(len(z))
    assert t.p.error(read(z, zero, zero), base) < 1e-12
    direct = {
        "nested_" + ka + "_" + kd: read(z, u, v)
        for ka, u in (a | {"off": zero}).items()
        for kd, v in (d | {"off": zero}).items()
        if ka != "off" or kd != "off"
    }
    assert len(direct) == 43
    models = {}
    for m in t.s.MODELS:
        files = [root / f"rtm-autoresearch-{i}-{m}.json.gz" for i in (1041, 1056)]
        x, i = t.event.verify(m, b.fresh.read(files[0]))
        y, j = t.s.verify(m, b.fresh.read(files[1]))
        assert i["valid"] and j["valid"]
        u, v = x["residual"], y["residual"]
        full, conflict = update(z, u, v)
        shift = full[:, 3].sum(1) - z[:, 3].sum(1)
        pred = {
            PRIMARY: read(z, u, v),
            "nestedNoEvent": read(z, zero, v),
            "nestedNoLive": read(z, u, zero),
            "nestedDirectEvent": read(z, a["time_bilinear"], v),
            "nestedDirectLive": read(z, u, d["live_bilinear"]),
        }
        checks = {}
        for k in ("removed", "retracted", "currentOnly", "restored"):
            restored = k == "restored"
            for code, one, two, ref in (
                ("both", x[k], y[k], base),
                ("event", x[k], v, pred["nestedNoEvent"]),
                ("live", u, y[k], pred["nestedNoLive"]),
            ):
                checks[k + code] = t.p.error(
                    read(z, one, two), pred[PRIMARY] if restored else ref
                )
        checks["first"] = float(abs(full[::64] - z[::64]).max())
        assert max(checks.values()) <= 1e-6
        diag = {
            k: {
                "conflict": int(conflict[sl].sum()),
                "returnShift": float(shift[sl].mean()),
            }
            for k, sl in (("pairs", slice(0, 8192)), ("mixed", slice(8192, None)))
        }
        models[m] = {
            "outputs": pred,
            "checks": checks,
            "diagnostic": diag,
            "sha256": [b.decoder.sha256_file(p) for p in files],
        }
    return {
        "run": 1360,
        "direct": direct,
        "models": models,
        "prior": [old.DIRECT, old.INTERNAL],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert doc == b.fresh.read(PATH)
    print(
        t.digest(doc),
        {
            m: (max(v["checks"].values()), v["diagnostic"])
            for m, v in doc["models"].items()
        },
    )
