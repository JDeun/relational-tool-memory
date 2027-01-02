"""R6008. Freeze equal-observation policies, including the posterior-only control."""

import json

import numpy as np
import rtm_patch_feed as feed

d = feed.d
p = d.policy
DEST = d.file(6008, "patch-plan")
ARMS = (
    "joint",
    "off",
    "posterior",
    "witness",
    "prior",
    "size",
    "external",
    "interaction",
    "ignore",
)
FOCUS = (4, 8)
SOURCES = (5979, 5980, 5981, 5987, 6005, 6006, 6007)


def external(raw, bank, axes):
    train = p.balance(bank["original"])
    z = float(p.balance(raw["logits"])[0]) / np.sqrt(np.mean(train[:64] ** 2))
    x = np.concatenate([axes, np.full((*axes.shape[:2], 1), z)], axis=-1)
    y = np.tanh(x @ bank["ext_0_weight"].T + bank["ext_0_bias"])
    return (y @ bank["ext_2_weight"].T + bank["ext_2_bias"])[..., 0]


def select(y, axes, z, scales, factor, outside, strength=0.8):
    joint, off, role, event = np.moveaxis(p.balance(y), 2, 0)

    def read(m, scale):
        return p.attenuate(m * scale, p.Q)

    def exact(signal):
        return 0.5 + signal[:, None, :] * (p.Q[None, :, None] - 0.5)

    a, t = axes.transpose(2, 0, 1)

    def oriented(z):
        return np.stack([z, -z], axis=1)

    probs = np.stack(
        [
            read(joint, scales[0]),
            read(off, scales[3]),
            exact(a * t),
            exact(np.array([-strength, strength])[:, None] * t),
            exact(z * t),
            read(oriented(a * t), 8.0),
            read(oriented(outside), scales[5]),
            read(joint - role - event + off, factor),
            exact(t * 0),
        ]
    )
    states = p.states(probs)
    out = p.inspect(states)
    if np.any(out["decisions"][..., 0] == 0):
        raise ValueError("Must charge one probe per target")
    for j in (1, 4, 8):
        np.testing.assert_array_equal(out["decisions"][j, 0], out["decisions"][j, 1])
    return {"sender": probs, **out}


def one(
    i,
    x,
    scale,
    factor,
    *,
    start=6006,
    label="patch",
    registration=feed.REG,
    strength=0.8,
):
    name = d.feed.MODELS[i]
    path = d.file(start + i, label + "-" + name)
    m = json.loads(path.read_text())
    raw = d.io.load(path, d.PINS[start + i])
    f = d.file(5979 + i, "binding-" + name)
    bank = d.io.load(f, d.PINS[5979 + i])
    if not (
        m["revision"] == json.loads(f.read_text())["revision"]
        and m["source"] == d.PINS[start - 1]
        and m["registration"] == registration
        and m["ordinary"] == [6, 0]
        and m["changed"] == 384
        and m["offGap"] <= 1e-3
        and m["ratio"] <= 0.20001
        and all(n > 0 and e < 1e-3 for n, e in m["live"])
    ):
        raise ValueError("Failed intervention checks")
    for key in ("jointState", "logitsTail"):
        np.testing.assert_array_equal(raw[key][0], raw[key][2])
    axes = x[name + "_axes"]
    z = x[name + "_prior"]
    pred = external(raw, bank, axes)
    a, b = [
        select(raw["logitsTail"][[phase, 1]], axes, z, scale, factor, pred, strength)
        for phase in (0, 2)
    ]
    for k, v in a.items():
        np.testing.assert_array_equal(v, b[k])
    return {**a, "external": pred}


def report():
    x = d.io.load(feed.DEST, d.PINS[6005])
    raw = d.io.load(d.DEST, d.PINS[5981])["scale"]
    factor = d.io.load(feed.source.base.old.source.DEST, d.PINS[5987])["scale"][:, 0]
    a, b = [one(i, x, raw[i], factor[i]) for i in range(2)]
    return {
        "run": 6008,
        "registration": feed.REG,
        "sources": [d.PINS[n] for n in SOURCES],
        "models": d.feed.MODELS,
        "arms": ARMS,
        "focus": FOCUS,
        "axes": "Model, arm, inspection result, history, notice, family, (probe, false action, true action). Focus arms use a second inspection on one of eight targets.",
    }, {k: np.stack([a[k], b[k]]) for k in a}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
