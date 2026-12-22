"""R8089. Check paired service inputs and freeze both model and direct decisions."""

import numpy as np
import rtm_repair_memotopic_data as p
import rtm_repair_memotopic_direct as direct

io, PINS = p.io, p.PINS
DEST = p.file(8089, "policy")
FIELDS = ("pred", "laneLogits", "amountLogits", "sim", "restoreError", "generalError")


def _array(x, name, shape, kinds):
    v = np.asarray(x[name])
    if v.shape != shape or v.dtype.kind not in kinds:
        raise ValueError(f"Unexpected dimensions or dtype for {name}")
    return v


def _schedule(x, d):
    np.testing.assert_array_equal(d["site"], np.repeat(["north", "south"], 256))
    steps = _array(x, "steps", (128, 16), "iu")
    task = _array(x, "task", (128,), "iu")
    np.testing.assert_array_equal(steps, d["steps"])
    np.testing.assert_array_equal(task, d["task"])
    np.testing.assert_array_equal(task, np.arange(128) % 2)
    # One complete pass per task every 32 updates.
    for epoch in steps.reshape(4, 16, 2, 16):
        for j in range(2):
            np.testing.assert_array_equal(np.sort(epoch[:, j].ravel()), np.arange(256))


def _observations(x, d):
    keys = _array(x, "keys", (512, 8), "biu")
    np.testing.assert_array_equal(keys, d["keys"])
    sim = _array(x, "sim", (512, 2, 6), "f")
    if not np.isin(keys, (0, 1)).all() or (np.abs(sim) > 1.00001).any():
        raise ValueError("Expected binary records and cosine similarities")
    cards = _array(d, "cards", (512, 2), "U")
    query = _array(d, "query", (512,), "U")
    if (cards[:, 0] == cards[:, 1]).any():
        raise ValueError("Expected distinct service records")
    rows = np.arange(512)
    # The three low bits index task, record order, and query within a provider.
    swap = rows ^ 2
    np.testing.assert_array_equal(cards[swap], cards[:, ::-1])
    np.testing.assert_array_equal(query[swap], query)
    np.testing.assert_array_equal(keys[swap], keys[:, [0, 1, 2, 3, 6, 7, 4, 5]])
    np.testing.assert_allclose(sim[swap], sim[:, ::-1], atol=1e-6, rtol=0)
    np.testing.assert_array_equal(cards[rows ^ 4], cards)
    np.testing.assert_array_equal(query[rows ^ 4], query)
    np.testing.assert_allclose(sim[rows ^ 4], sim, atol=1e-6, rtol=0)

    tokens = x["tokens"]
    if (
        tokens.ndim != 3
        or tokens.shape[:2] != (512, 3)
        or tokens.dtype.kind not in "iu"
    ):
        raise ValueError("Expected three token sequences per input")
    length = tokens.shape[-1]
    write = _array(x, "writePositions", (4,), "iu")
    np.testing.assert_array_equal(write, np.arange(length - 5, length - 1))
    positions = _array(x, "pastPos", (512,), "iu")
    bits = _array(x, "bits", (2,), "iu")
    if bits[0] == bits[1] or (positions < 0).any() or (positions >= length - 5).any():
        raise ValueError("Invalid past digit position or token IDs")
    expected = bits[keys[:, 0].astype(int)]
    np.testing.assert_array_equal(
        tokens[rows, :, positions], np.repeat(expected[:, None], 3, axis=1)
    )


def validate(x, d):
    for name, v in x.items():
        if np.asarray(v).dtype.kind in "fc" and not np.isfinite(v).all():
            raise ValueError(f"Nonfinite capture in {name}")
    _schedule(x, d)
    _observations(x, d)
    for name, shape in (
        ("loss", (2, 128)),
        ("grad", (2, 128)),
        ("trainSeconds", (2,)),
        ("testSeconds", (8,)),
        ("generalMax", (120,)),
    ):
        if (_array(x, name, shape, "f") < 0).any():
            raise ValueError(f"Negative trace in {name}")
    initial = _array(x, "initial", (2, 64), "u")
    if (
        initial.dtype != np.uint8
        or not np.isin(
            initial, np.frombuffer(b"0123456789abcdef", dtype=np.uint8)
        ).all()
    ):
        raise ValueError("Expected lowercase hex initialization digests")
    np.testing.assert_array_equal(initial[0], initial[1])
    general = _array(x, "generalError", (), "fiu")
    if (
        d["general"].shape != (120,)
        or general > 0.003
        or general != x["generalMax"].max()
    ):
        raise ValueError("Invalid disabled-write general control")
    pred = _array(x, "pred", (256, 8, 2), "iu")
    lane = _array(x, "laneLogits", (256, 8, 2), "f")
    amount = _array(x, "amountLogits", (256, 8, 8), "f")
    np.testing.assert_array_equal(pred[..., 0], lane.argmax(-1))
    np.testing.assert_array_equal(pred[..., 1], amount.argmax(-1) + 1)
    # Preserve failed restorations for scoring, including changes in either field.
    slot, restore = p.ARMS.index("slot"), p.ARMS.index("restore")
    error = max(np.abs(v[:, slot] - v[:, restore]).max() for v in (lane, amount))
    recorded = _array(x, "restoreError", (), "fiu")
    if recorded < 0:
        raise ValueError("Negative restore error")
    np.testing.assert_allclose(recorded, error, rtol=1e-6, atol=1e-8)
    result = {name: x[name] for name in FIELDS}
    result["direct"] = direct.predict(x["sim"], x["keys"], d["target"][:256])
    return result


def report():
    d = io.load(p.DEST, PINS[8086])
    rows = [
        validate(io.load(p.file(i, name), PINS[i]), d)
        for i, name in enumerate(p.MODELS, 8087)
    ]
    return {
        "run": 8089,
        "registration": p.REG,
        "sources": [PINS[i] for i in (8086, 8087, 8088)],
        "arms": p.ARMS,
        "directNames": direct.NAMES,
        "layout": "Model, southern case, arm, then selected lane and quantity. Similarities retain both sites and both card orders. Fit direct comparators using northern labels only. Restore failures remain for scoring.",
    }, {name: np.stack([row[name] for row in rows]) for name in (*FIELDS, "direct")}


if __name__ == "__main__":
    io.save(DEST, *report())
