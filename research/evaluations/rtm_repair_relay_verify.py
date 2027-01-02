"""R6757. Audit replay, exact state restoration, and option attention movements."""

import json

import numpy as np
import rtm_repair_relay_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6757, "verify")
ARMS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1))


def verify(a, name, heads, width):
    n = 48
    expected = {
        "base": (n, 2),
        "mass": (n, 9, 2, heads),
        "logits": (n, 9, 2),
        "fixed": (n, 4, 2),
        "restore": (n, 4, 2),
        "live": (8, 5, 3),
        "slope": (n, 2),
        "tokens": (n,),
        "maskCount": (n, 2),
        "kv": (n, 3),
        "valueScale": (n, heads),
        "inputNorm": (n,),
        "episode": (n, 2, heads, width),
    }
    if (
        a["relation"].ndim != 2
        or a["relation"].shape[0] != n
        or a["relation"].shape[1] == 0
        or not np.isfinite(a["relation"]).all()
        or any(
            a[k].shape != sh or not np.isfinite(a[k]).all()
            for k, sh in expected.items()
        )
    ):
        raise ValueError("Invalid probe shapes or values")
    if (
        (a["maskCount"] <= 0).any()
        or (a["maskCount"].sum(1) >= a["tokens"]).any()
        or (a["live"] < 0).any()
        or (a["inputNorm"] <= 0).any()
        or (a["valueScale"] <= 0).any()
        or (a["kv"] <= 0).any()
        or (heads % a["kv"][:, 0]).any()
        or not (a["kv"][:, 2] == width).all()
    ):
        raise ValueError("Empty span, invalid KV layout or scale")
    np.testing.assert_array_equal(a["kv"][:, 1], a["tokens"] - int(name == "qwen"))
    norm_r = np.linalg.norm(a["relation"].astype(float), axis=-1) / a["inputNorm"]
    norm_e = (
        np.linalg.norm(a["episode"].astype(float), axis=-1) / a["valueScale"][:, None]
    )
    for ratio in (norm_r, norm_e):
        np.testing.assert_allclose(ratio, 0.05, rtol=0, atol=1e-6)
    mass = a["mass"].astype(float)
    if (mass < 0).any() or (mass.sum(2) > 1.00001).any():
        raise ValueError("Nonprobability attention")
    # An experience contribution is downstream of the native probability vector.
    np.testing.assert_array_equal(mass, mass[:, [0, 1, 2, 0, 0, 1, 1, 2, 2]])
    diff = (mass[:, :, 0] - mass[:, :, 1]).mean(-1)
    shift = diff[:, 1] - diff[:, 0]
    live = a["live"].max((0, 1))
    base = np.max(np.abs(a["logits"][:, 0] - a["base"]))
    restored = np.max(np.abs(a["logits"][:, 5:] - a["restore"]))
    return {
        "liveError": live,
        "baseError": base,
        "restoreError": restored,
        "passed": max(live.max(), base) <= 0.001 and restored == 0,
        "shift": shift,
        "direction": (shift > 0).sum(),
        "normError": np.array([np.max(abs(a - 0.05)) for a in (norm_r, norm_e)]),
    }


def report():
    data = io.load(src.DEST, PINS[6754])
    np.testing.assert_array_equal(data["family"], np.repeat(np.arange(6), 8))
    np.testing.assert_array_equal(data["order"], np.tile([0, 1], 24))
    rows = []
    for n, name in enumerate(("qwen", "gemma"), 6755):
        path = src.file(n, name)
        a = io.load(path, PINS[n])
        m = json.loads(path.read_text())
        if (
            m["registration"] != REG
            or m["sources"] != [PINS[n - 82], PINS[6754]]
            or m["name"] != name
            or m["arms"] != [list(x) for x in ARMS]
        ):
            raise ValueError("Probe provenance")
        rows.append(verify(a, name, m["heads"], m["width"]))
    return {
        "run": 6757,
        "registration": REG,
        "sources": [PINS[k] for k in (6754, 6755, 6756)],
        "layout": "Per model. Live error is the maximum discrepancy over 40 full checks for logits, option attention and last block input. Base includes every display. Require restored raw logits bitwise equal in all joint settings. Positive direction counts displays with an increased signed mean option mass after the positive relation write.",
    }, {k: np.stack([x[k] for x in rows]) for k in rows[0]}


if __name__ == "__main__":
    io.save(DEST, *report())
