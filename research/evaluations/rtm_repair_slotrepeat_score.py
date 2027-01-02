"""R6923. Evaluate transfer, paired wording changes and physical ablation."""

import numpy as np
import rtm_repair_slotread_score as old
import rtm_repair_slotrepeat_data as src
import rtm_repair_slotrepeat_policy as policy
import rtm_repair_slottrust_score as gate

io, PINS = src.io, src.PINS
DEST = src.file(6923, "score")
LOCK = "820a669b823e1bafc82b6bf0c4050d1114667b1ef6129f6c7bf3a3b56e7d3f94"
COMMIT = "26996495fbea875cade3d8aff5b95a7de4af05f3"


def screen(before, rate, pair, version, bypass):
    if (
        before.shape != (2, 10, 2, 3, 4, 64)
        or rate.shape != (2, 5, 2, 2, 3, 3, 64)
        or not np.isfinite(before).all()
        or not np.isfinite(rate).all()
    ):
        raise ValueError("Incomplete prediction panel")
    original = before[:, :, :, :, 0].mean((2, 3))
    model = rate[:, :, :, :, :, 0].mean((3, 4))
    mean = model.mean(-1)
    diff = model[:, 0, 0] - original[:, 0]
    gain = diff.mean(-1)
    kinds = np.stack([diff[:, version // 2 == i].mean(-1) for i in range(2)], axis=1)
    compare = np.concatenate(
        [model[:, 0, 0, None], model[:, 1:].reshape(2, 8, 64), original[:, 1:8]], axis=1
    )

    def gap(x):
        m = x.mean(-1)
        return m[:, 0] - m[:, 1:].max(1)

    lead = gap(compare)
    masks = np.stack([(pair != i).all(1) for i in range(8)])
    if not (masks.sum(1) == 48).all():
        raise ValueError("Unbalanced pair counts")
    deletion = np.stack([gap(compare[:, :, k]) for k in masks])
    repeated = (gain >= 0.01 - 1e-12) & (kinds.min(-1) >= -1e-12) & bypass
    return {
        "original": original.mean(-1),
        "mean": mean,
        "gain": gain,
        "wording": kinds,
        "gap": lead,
        "leave": deletion,
        "replicated": repeated,
        "unique": repeated & (lead >= 0.01 - 1e-12) & (deletion.min(0) > 1e-12),
        "relationGain": (rate[:, :, 0, :, :, 0] - rate[:, :, 1, :, :, 0]).mean((2, 4)),
        "repairGain": (rate[:, :, 0, :, :, 2] - rate[:, :, 0, :, :, 1]).mean((2, 4)),
    }


def report():
    if LOCK != PINS[6922]:
        raise ValueError("Changed prediction file")
    data = io.load(src.DEST, PINS[6919])
    prediction = io.load(policy.DEST, LOCK)
    pair, side, lang, version = src.keys()
    for k, v in src.report()[1].items():
        np.testing.assert_array_equal(data[k], v)
    np.testing.assert_array_equal(data["pair"], pair)
    original, read = old.expected(data, prediction["choice"], side, size=64)
    rate = gate.expected(data["flip"], prediction["gated"], side, methods=5, size=64)
    return {
        "run": 6923,
        "registration": src.REG,
        "freeze": LOCK,
        "commit": COMMIT,
        "sources": [PINS[6919], LOCK],
        "baseMethods": src.METHODS,
        "gatedMethods": policy.METHODS,
        "layout": "R6914 base and R6917 trust modes with a removal control. Wording gains are explicit and indirect. Compare internal vs all versions of controls, excluding swap and oracle. Replication of gain and unique write advantage are separate gates.",
    }, {
        "rate": rate,
        "base": original,
        "side": side,
        "version": version,
        "lang": lang,
        "conflict": read,
        **screen(original, rate, pair, version, prediction["bypass"]),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
