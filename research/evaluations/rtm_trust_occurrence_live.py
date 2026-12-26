"""R1335–36. Separate occurrence from persistence, preserving fault probability."""

import numpy as np
import rtm_age_internal as event
import rtm_trust_recovery_score as rec
import torch

r, b, s, p = rec.r, rec.b, rec.s, rec.p
root, digest = r.root, r.digest
DIRECT = root / "rtm-autoresearch-1335-stages.json.gz"
INTERNAL = root / "rtm-autoresearch-1336-stages.json.gz"
PRIMARY = "hierarchy"


def ratio(a, b):
    return np.divide(a, b, out=np.ones_like(a), where=b > 0)


def update(z, u, v, joint=False):
    assert z.shape == (len(u), 4, 2) and u.shape == v.shape == (len(z),)
    assert z.min() >= 0 and np.abs(u).max() <= 1 and np.abs(v).max() <= 1
    before, change, _, returned = z.sum(-1).T
    h = change + returned
    a = np.exp(16 * u)
    d = np.exp(16 * v)
    h_tilted = change * d + returned
    if joint:
        # Renormalize all three unfrozen states at once.
        bscale = ratio(before + h, before + a * h_tilted)
        rscale = a * bscale
    else:
        # First update H vs B. Splitting H again must not alter its new mass.
        bscale = ratio(before + h, before + a * h)
        rscale = a * bscale * ratio(h, h_tilted)
    y = z.copy()
    y[:, 0] *= bscale[:, None]
    y[:, 1] *= (rscale * d)[:, None]
    y[:, 3] *= rscale[:, None]
    np.testing.assert_array_equal(y[:, 2], z[:, 2])
    np.testing.assert_array_equal(y[z == 0], 0.0)
    np.testing.assert_allclose(y.sum((1, 2)), 1.0, atol=1e-12, rtol=0)
    np.testing.assert_allclose(
        y[:, :, 1] * z.sum(-1), z[:, :, 1] * y.sum(-1), atol=1e-12, rtol=0
    )
    return y


def read(z, u, v, joint=False):
    y = update(z, u, v, joint)
    return p.pack(
        {
            k: p.direct.split(a.clip(0, 1))
            for k, a in (("tool", y[:, :, 1].sum(1)), ("active", y[:, 1:3].sum((1, 2))))
        }
    )


def inputs():
    z, live = p.inputs()
    occurred = b.fresh.read(event.direct.PATH)
    assert digest(occurred) == event.FROZEN
    old = b.fresh.read(event.direct.data.PATH)
    now = p.direct.inputs()
    assert digest(old) == event.direct.SOURCE == now["source"]
    assert old["order"] == now["order"] and old["bridges"] == now["bridges"]
    for part in ("train", "held"):
        np.testing.assert_array_equal(
            np.asarray(old[part]["x"])[..., 8:], np.asarray(now[part]["x"])[..., 8:]
        )
    extra = b.fresh.read(p.prev.PATH)
    assert digest(extra) == p.limit.SOURCE
    a = {k: np.asarray(val["s"]) for k, val in occurred["outputs"].items()}
    d = {
        k: np.asarray(val["signal"])
        for k, val in (live["outputs"] | extra["outputs"]).items()
    }
    assert len(a) == 3 and len(d) == 10
    off = np.zeros(len(z))
    assert p.error(read(z, off, off), live["base"]) <= 1e-12
    return z, a, d, live["base"]


def prepare():
    z, a, d, _ = inputs()
    zero = np.zeros(len(z))
    out = {}
    for first, u in (a | {"off": zero}).items():
        for second, v in (d | {"off": zero}).items():
            if first == second == "off":
                continue
            name = first + "_" + second
            out["stage_" + name] = read(z, u, v)
            if first != "off" and second != "off":
                out["joint_" + name] = read(z, u, v, True)
            elif second == "off":
                assert p.error(read(z, u, v, True), out["stage_" + name]) <= 1e-12
            else:
                assert p.error(read(z, u, v, True), p.read(z, v, "fault")) <= 1e-12
    assert len(out) == 73
    return {
        "run": 1335,
        "event": event.FROZEN,
        "active": s.FROZEN,
        "extra": p.limit.SOURCE,
        "outputs": out,
    }


def internal():
    z, a, d, base = inputs()
    models = {}
    for m in s.MODELS:
        left = root / f"rtm-autoresearch-1041-{m}.json.gz"
        right = root / f"rtm-autoresearch-1056-{m}.json.gz"
        x, uinfo = event.verify(m, b.fresh.read(left))
        y, vinfo = s.verify(m, b.fresh.read(right))
        assert uinfo["valid"] and vinfo["valid"]
        u, v = x["residual"], y["residual"]
        zero = np.zeros_like(u)
        pred = {
            PRIMARY: read(z, u, v),
            "noEvent": read(z, zero, v),
            "noLive": read(z, u, zero),
            "swapped": read(z, v, u),
            "together": read(z, u, v, True),
            "directEvent": read(z, a["time_bilinear"], v),
            "directLive": read(z, u, d["live_bilinear"]),
        }
        checks = {}
        for key in ("removed", "retracted", "currentOnly", "restored"):
            target = pred[PRIMARY] if key == "restored" else base
            checks[key] = p.error(read(z, x[key], y[key]), target)
            checks[key + "_first"] = p.error(
                read(z, x[key], v), target if key == "restored" else pred["noEvent"]
            )
            checks[key + "_second"] = p.error(
                read(z, u, y[key]), target if key == "restored" else pred["noLive"]
            )
        assert max(checks.values()) <= 1e-6
        models[m] = {
            "checks": checks,
            "outputs": pred,
            "timing": [uinfo, vinfo],
            "sha256": [b.decoder.sha256_file(path) for path in (left, right)],
        }
    return {"run": 1336, "models": models}


if __name__ == "__main__":
    torch.set_num_threads(1)
    for path, fn in ((DIRECT, prepare), (INTERNAL, internal)):
        doc = fn()
        if not path.exists():
            b.fresh.write(path, doc)
        assert doc == b.fresh.read(path)
        print(path.name, digest(doc), flush=True)
