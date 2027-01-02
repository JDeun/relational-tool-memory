"""R5918. Per-display trust gate and matched external mixture."""

import numpy as np
import rtm_amplitude_selection as gate

prev = gate.previous
base = prev.base
io = gate.io
p = prev.p
pins = gate.pins
DEST = base.data.prior.file(5918, "amplitude-plan")
ARMS = (
    "gatedHigh",
    "high",
    "gatedSwap",
    "gatedLow",
    "low",
    "direct",
    "external",
    "gatedExternal",
    "neutral",
)


def read(i, x):
    low, _, _ = prev.read(i, x)
    path = base.data.prior.file(5916 + i, "attention-" + p.MODELS[i])
    high = io.load(path, pins[5916 + i])
    manifest = base.audit.manifest(path, pins[5916 + i])
    ref = base.audit.manifest(
        base.data.prior.file(5904 + i, "attention-" + p.MODELS[i]), pins[5904 + i]
    )
    for k in (
        "labels",
        "name",
        "ordinary",
        "revision",
        "depth",
        "blockIndex",
        "restored",
        "audited",
        "write",
        "direction",
        "directionBytes",
        "keyBytes",
        "source",
    ):
        if manifest[k] != ref[k]:
            raise ValueError("Changed setting: " + k)
    if (
        manifest["run"] != 5916 + i
        or manifest["registration"] != gate.REG
        or manifest["scale"] != 0.20
    ):
        raise ValueError("Invalid amplitude run")
    for k in low:
        if k != "logits":
            np.testing.assert_array_equal(high[k], low[k])
    if high["logits"].shape != (3, 224, 2) or not np.isfinite(high["logits"]).all():
        raise ValueError("Invalid conditional logits")
    np.testing.assert_array_equal(high["logits"][1], low["logits"][1])
    return low, high


def prepare(lo, hi, take, signal, cosine, original):
    if take.shape != (224,) or take.dtype != bool:
        raise ValueError("Expected one frozen decision per display")
    perm = base.data.prior.old.orders()[1]
    direct = lo[1]
    np.testing.assert_array_equal(direct, hi[1])

    def gated(y):
        return np.where(take[:, None], y, direct)

    controls = (gated(hi[0]), hi[0], gated(hi[2]), gated(lo[0]), lo[0], direct)
    rows = [p.paired(row, perm) for row in controls]

    def balanced(z):
        return p.pred.cal.balanced(p.pred.ridge.grouped(z, perm))

    ext = prev.mix.fit(rows[-1]["score"], balanced(take * signal), balanced(cosine))
    cols = ("score", "scale", "prob")
    rows.extend(
        [{k: original[k][7] for k in cols}, ext, p.paired(np.zeros_like(direct), perm)]
    )
    raw = {k: np.stack([r[k] for r in rows]) for k in cols}
    for k in cols:
        np.testing.assert_array_equal(raw[k][[4, 5, 6, 8]], original[k][[0, 1, 7, 4]])
    raw.update(p.inspect.plan(raw["prob"]))
    np.testing.assert_array_equal(raw["mask"][:, 0], raw["mask"][:, 1])
    raw["mask"] = np.stack(
        [raw["mask"], np.broadcast_to(original["mask"][1, 0], raw["prob"].shape)]
    )
    np.testing.assert_array_equal(
        raw["mask"][:, [4, 5, 6, 8]], original["mask"][:, [0, 1, 7, 4]]
    )
    for k in ("loss", "beta", "rms", "ratio"):
        raw["external_" + k] = ext[k]
    raw["gate"] = p.pred.ridge.grouped(take, perm)
    return raw


def report():
    x = io.load(prev.data.DEST, pins[5903])
    o = io.load(prev.DEST, pins[5906])
    v = io.load(gate.DEST, pins[5915])
    rows = []
    for i in range(2):
        lo, hi = read(i, x)
        t, c = gate.signals(lo, x["fold"])
        np.testing.assert_array_equal(t, v["tanh"][i])
        np.testing.assert_array_equal(c, v["cosine"][i])
        rows.append(
            prepare(
                lo["logits"],
                hi["logits"],
                v["take"][i],
                t,
                c,
                {k: z[i] for k, z in o.items()},
            )
        )
    return {
        "registration": gate.REG,
        "run": 5918,
        "sources": [pins[k] for k in (5903, 5904, 5905, 5906, 5915, 5916, 5917)],
        "models": p.MODELS,
        "arms": ARMS,
        "rules": p.RULES,
        "axes": "As in R5906. gate has axes model, development then evaluation request, display.",
    }, {k: np.stack([r[k] for r in rows]) for k in rows[0]}


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
