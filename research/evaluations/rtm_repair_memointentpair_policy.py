"""R8146. Freeze nine outputs and seventeen matched direct actions."""

import numpy as np
import rtm_repair_memointentpair_data as p
from rtm_repair_memopairwrite_decide import NAMES, decide

io, PINS = p.io, p.PINS
ARMS = (*p.ARMS, *NAMES[8:], "balanced", "mix4", "mix12")
DEST = p.file(8146, "policy")


def validate(x, prior, keys):
    eq = np.testing.assert_array_equal
    eq(x["keys"], keys)
    eq(prior["keys"][:512], keys[:512])
    for k in ("scale", "slot_router", "single_router", "external_router"):
        eq(x[k], prior[k])
    sim = x["sim"]
    eq(sim[:512], prior["sim"][:512])
    eq(sim[np.arange(len(sim)) ^ 2], sim[:, ::-1])
    for flag in (4, 8):
        eq(sim[np.arange(len(sim)) ^ flag], sim)
        eq(x["choices"][np.arange(1024) ^ flag], x["choices"])
    diff = (sim[512:, 0] - sim[512:, 1]) / x["scale"]
    eq(
        x["features"],
        np.column_stack((keys[512:] * 2 - 1, diff, diff[np.arange(1024) ^ 1])),
    )
    t = x["tokens"]
    if t.ndim != 3 or t.shape[:2] != (1024, 3):
        raise ValueError("Unexpected token grid")
    eq(
        t[np.arange(1024), :, x["pastPos"]],
        np.repeat(x["bits"][keys[512:, 0], None], 3, axis=1),
    )
    eq(x["writePositions"], np.arange(t.shape[-1] - 5, t.shape[-1] - 1))
    if int(x["choiceRows"]) != 256:
        raise ValueError("Incorrect selector batch")
    for k, shape in (
        ("amountLogits", (1024, 9, 8)),
        ("generalMax", (120,)),
        ("testSeconds", (9,)),
        ("prepSeconds", ()),
        ("choiceSeconds", ()),
    ):
        if (
            x[k].shape != shape
            or not np.isfinite(x[k]).all()
            or (k != "amountLogits" and (x[k] < 0).any())
        ):
            raise ValueError(k)
    a = x["amountLogits"]
    eq(x["restoreError"], np.abs(a[:, 0] - a[:, -1]).max())
    return x["restoreError"] == 0, x["generalMax"].max() == 0


def extra(base, keys):
    m = base.reshape(2, 1024, 14)
    rev = np.arange(1024) ^ 2
    r, u = ((m[:, :, j] - m[:, rev, j]) / 2 for j in (9, 13))
    margins = np.stack([u, r + 4 * u, r + 12 * u], -1)
    signal = np.where(margins == 0, r[..., None], margins)
    chosen = (
        (signal < 0) | ((signal == 0) & (np.arange(1024)[None, :, None] % 2 == 1))
    ).astype(np.int64)
    s = keys[512:]
    candidates = 6 + (s[:, :1] ^ s[:, 4::2] ^ s[:, 5::2])
    direct = candidates[np.arange(1024)[None, :, None], chosen]
    return chosen[..., 0], margins, r, direct


def freeze(rows, keys, train):
    def stack(k):
        return np.stack([x[k] for x in rows])

    weights = np.stack(
        [stack(name + "_router") for name in ("slot", "single", "external")], 1
    )
    logits = stack("amountLogits")
    base = decide(
        logits[:, :, :8],
        stack("sim"),
        stack("choices"),
        weights,
        stack("scale"),
        keys,
        train,
    )
    selected, margins, r, direct = extra(base["directMargin"], keys)
    np.testing.assert_array_equal(selected, stack("selected"))
    np.testing.assert_array_equal(margins[..., 0], stack("choiceMargin"))
    np.testing.assert_allclose(r, stack("routerMargin"), rtol=0, atol=1e-12)
    grid = (2, 2, 32, 4, 2, 2)
    last = 6 + (logits[:, :, 8, 6] > logits[:, :, 8, 5])
    a = base["amount"]
    return {
        "selected": selected,
        "amount": np.concatenate(
            (a[..., :8], last.reshape(*grid, 1), a[..., 8:], direct.reshape(*grid, 3)),
            -1,
        ),
        "directMargin": np.concatenate(
            (base["directMargin"], margins.reshape(*grid, 3)), -1
        ),
    }


def report():
    v = p.public(io.load(p.DEST, PINS[8143]))
    rows = [io.load(p.file(n, name), PINS[n]) for n, name in enumerate(p.MODELS, 8144)]
    restored, general = np.array(
        [
            validate(x, io.load(p.first.file(n, name), PINS[n]), v["keys"])
            for n, (x, name) in enumerate(zip(rows, p.MODELS, strict=True), 8123)
        ]
    ).T
    return {
        "run": 8146,
        "registration": p.REG,
        "sources": [PINS[n] for n in (8123, 8124, 8143, 8144, 8145)],
        "arms": ARMS,
        "layout": "Frozen actions per model, wording, provider, state, order, request and method. Last three direct rules use both display orders. Teacher diagnostic not accessible here.",
    }, dict(**freeze(rows, v["keys"], v["train"]), restored=restored, general=general)


if __name__ == "__main__":
    io.save(DEST, *report())
