"""R8125. Freeze 22 choices per presentation without consulting held-out answers."""

import hashlib

import numpy as np
import rtm_repair_memopairwrite_data as p
from rtm_repair_memopairwrite_decide import NAMES, decide

io, PINS = p.io, p.PINS
DEST = p.file(8125, "policy")
TRAIN = ("slot", "single", "external")


def initialization(x):
    h = hashlib.sha256()
    names = sorted(k.removeprefix("init_") for k in x if k.startswith("init_"))
    if len(names) != 13 or "router" not in names:
        raise ValueError("Expected one router and four two-layer channels")
    for name in names:
        v = x["init_" + name]
        h.update(repr((name, v.shape, v.dtype.str)).encode("ascii"))
        h.update(v.tobytes())
        for arm in TRAIN:
            a = x[arm + "_" + name]
            if a.shape != v.shape or a.dtype != v.dtype or not np.isfinite(a).all():
                raise ValueError("Invalid trained weights")
    expected = np.frombuffer(h.hexdigest().encode("ascii"), np.uint8)
    np.testing.assert_array_equal(x["initial"], np.tile(expected, (3, 1)))


def inputs(x, keys):
    eq = np.testing.assert_array_equal
    eq(x["keys"], keys)
    for site, rows in (("north", keys[:512]), ("south", keys[512:])):
        t = x[site + "_tokens"]
        if t.ndim != 3 or t.shape[:2] != (len(rows), 3):
            raise ValueError("Bad token grid")
        eq(x[site + "_writePositions"], np.arange(t.shape[-1] - 5, t.shape[-1] - 1))
        bit = x[site + "_bits"][rows[:, 0]]
        eq(t[np.arange(len(rows)), :, x[site + "_pastPos"]], bit[:, None].repeat(3, 1))
    sim = x["sim"]
    eq(sim[np.arange(1536) ^ 2], sim[:, ::-1])
    eq(sim[np.arange(1536) ^ 12], sim)
    eq(sim[np.arange(1536) ^ 4], sim)
    delta = sim[:, 0] - sim[:, 1]
    scale = np.sqrt(np.mean(delta[:512] ** 2, axis=0)).clip(min=1e-6)
    np.testing.assert_allclose(x["scale"], scale, rtol=1e-6, atol=1e-8)
    z = delta / x["scale"]
    np.testing.assert_allclose(
        x["features"],
        np.column_stack([keys * 2 - 1, z, z[np.arange(len(z)) ^ 1]]),
        rtol=1e-6,
        atol=1e-8,
    )


def validate(x, v):
    initialization(x)
    inputs(x, v["keys"])
    np.testing.assert_array_equal(x["steps"], v["steps"])
    for k, shape in (
        ("loss", (3, 64)),
        ("grad", (3, 64)),
        ("trainSeconds", (3,)),
        ("testSeconds", (8,)),
        ("choiceSeconds", ()),
        ("prepSeconds", ()),
        ("generalMax", (120,)),
    ):
        if x[k].shape != shape or not np.isfinite(x[k]).all() or (x[k] < 0).any():
            raise ValueError(k)
    if int(x["choiceRows"]) != 256:
        raise ValueError("Bad number of unique classification prompts")
    np.testing.assert_array_equal(x["choices"][np.arange(1024) ^ 4], x["choices"])
    np.testing.assert_array_equal(x["choices"][np.arange(1024) ^ 8], x["choices"])
    logits = x["amountLogits"]
    restored = np.max(np.abs(logits[:, 0] - logits[:, -1]))
    np.testing.assert_array_equal(restored, x["restoreError"])
    np.testing.assert_array_equal(x["generalMax"].max(), x["generalError"])
    return restored == 0, x["generalError"] == 0


def report():
    v = p.public(io.load(p.DEST, PINS[8122]))
    rows = [io.load(p.file(i, name), PINS[i]) for i, name in enumerate(p.MODELS, 8123)]
    restored, general = np.array([validate(x, v) for x in rows]).T
    weights = np.stack([[x[a + "_router"] for a in TRAIN] for x in rows])
    args = {k: np.stack([x[k] for x in rows]) for k in ("choices", "sim", "scale")}
    actions = decide(
        np.stack([x["amountLogits"] for x in rows]),
        **args,
        weights=weights,
        keys=v["keys"],
        train=v["train"],
    )
    return {
        "run": 8125,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8122, 8123, 8124)],
        "arms": NAMES,
        "layout": "Two models, two registers, 32 pairs, four states, two display orders, two requests. No aggregation across displays. First eight are raw conditional choices. Fourteen direct rules use public changes and request evidence.",
    }, dict(**actions, restored=restored, general=general)


if __name__ == "__main__":
    io.save(DEST, *report())
