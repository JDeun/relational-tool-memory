"""R6026. Compile every possible combination of signs and history into an action."""

import json

import numpy as np
import rtm_blind_audit as audit
import rtm_blind_feed as feed
import rtm_patch_plan as prev

d = feed.d
p = d.policy
DEST = d.file(6026, "blind-plan")
ARMS = (
    "joint",
    "off",
    "conditional",
    "odds",
    "probe",
    "memory",
    "fixed75",
    "ignore",
    "external",
    "interaction",
)
EXTRA = np.array([0, 0, 0, 0, 0, 48, 32, 80, 0, 0])
SOURCES = (5979, 5980, 5981, 5987, 6022, 6023, 6024, 6025)


def policies(est, axes, logits, scale, factor, outside):
    joint, off, role, event = np.moveaxis(p.balance(logits), 2, 0)

    def reader(scores, k):
        return p.attenuate(scores * k, p.Q)

    def direct(a):
        return 0.5 + a[:, None, :] * (p.Q[None, :, None] - 0.5)

    signed = est.transpose(3, 2, 0, 1).reshape(4, 2, 96).repeat(2, axis=-1)
    np.testing.assert_array_equal(signed[0], axes[..., 0])
    signed *= axes[None, ..., 1]
    sender = np.stack(
        [
            reader(joint, scale[0]),
            reader(off, scale[3]),
            *(direct(a) for a in signed),
            direct(np.array([-0.5, 0.5])[:, None] * axes[..., 1]),
            direct(np.zeros((2, 192))),
            reader(np.stack([outside, -outside], 1), scale[5]),
            reader(joint - role - event + off, factor),
        ]
    )
    a = p.inspect(p.states(sender))
    if np.any(a["decisions"][..., 0] == 0):
        raise ValueError("Each target gets one probe")
    for arm in (1, 5, 7):
        np.testing.assert_array_equal(a["decisions"][arm, 0], a["decisions"][arm, 1])
    return {"sender": sender, **a}


def one(i, x, rows, scale, factor):
    name = d.feed.MODELS[i]
    path = d.file(6024 + i, "blindread-" + name)
    m = json.loads(path.read_text())
    raw = d.io.load(path, d.PINS[6024 + i])
    trained = d.file(5979 + i, "binding-" + name)
    bank = d.io.load(trained, d.PINS[5979 + i])
    axes = x[name + "_axes"]
    estimated = x[name + "_estimate"]
    audit.verify(rows["past"][i], rows["signal"], rows["truth"], estimated)
    expected = (axes[0] != axes[1]).any(-1)
    if not (
        m["revision"] == json.loads(trained.read_text())["revision"]
        and m["source"] == d.PINS[6023]
        and m["registration"] == feed.REG
        and m["ordinary"] == [6, 0]
        and m["changed"] == 2 * int(expected.sum())
        and m["ratio"] <= 0.20001
        and m["offGap"] < 0.001
        and all(n > 0 and e < 0.001 for n, e in m["live"])
    ):
        raise ValueError("Writer mismatch")
    for key in ("jointState", "logitsTail"):
        np.testing.assert_array_equal(raw[key][0], raw[key][2])
    np.testing.assert_array_equal(
        (raw["jointState"][0] != raw["jointState"][1]).any(-1),
        np.repeat(expected[:, None], 2, axis=1),
    )
    outside = prev.external(raw, bank, axes)
    a, b = [
        policies(estimated, axes, raw["logitsTail"][[phase, 1]], scale, factor, outside)
        for phase in (0, 2)
    ]
    for k, v in a.items():
        np.testing.assert_array_equal(v, b[k])
    return {**a, "external": outside}


def report():
    x = d.io.load(feed.DEST, d.PINS[6023])
    rows = d.io.load(feed.obs.DEST, d.PINS[6022])
    scale = d.io.load(d.DEST, d.PINS[5981])["scale"]
    factor = d.io.load(prev.feed.source.base.old.source.DEST, d.PINS[5987])["scale"][
        :, 0
    ]
    a, b = [one(i, x, rows, scale[i], factor[i]) for i in (0, 1)]
    return {
        "run": 6026,
        "registration": feed.REG,
        "sources": [d.PINS[n] for n in SOURCES],
        "arms": ARMS,
        "models": d.feed.MODELS,
        "layout": "Model, arm, observed signal, history reliability bin, shuffled episode-memory-event combination, family, probe and two contingent actions. No evaluation outcomes.",
    }, {k: np.stack([a[k], b[k]]) for k in a}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    d.io.save(DEST, *report())
