"""R7246. Freeze five clean readers for three panels without ticket targets."""

import numpy as np
import rtm_repair_gainpair_policy as gain
import rtm_repair_latepair_data as late
import rtm_repair_repeatlate_data as repeat
import rtm_repair_valuelate_data as value

REG = "086373c609c2ae2f60acf0acb3b979751754e527"
io, PINS = value.io, value.PINS
PANELS = ((7186, late), (7201, repeat), (7225, value))
METHODS = (13, 45, 46, 47, (2, 1))


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-pairedops-{label}.json"


DEST = file(7246, "policy")


def decide(data, bank, raws):
    if bank.shape != (2, 4, 68, 128):
        raise ValueError("Expected two complete reader banks")
    visible = {
        k: data[k]
        for k in (
            "historyExample",
            "example",
            "receipt",
            "historyIndex",
            "beta",
            "gram",
        )
    }
    visible["index"] = data["index"][:, :2].copy()
    labels, d = gain.relation(visible)
    direct = np.stack(
        [
            gain.observe(
                raw["hidden"],
                raw["logits"][0],
                data["order"],
                visible["historyIndex"][:, 3],
                labels,
                d,
            )[0, gain.PAIRS.index((2, 1))]
            for raw in raws
        ]
    )
    result = np.concatenate([bank[:, 0, [13, 45, 46, 47]], direct[:, None]], axis=1)
    if not np.isin(result, (-1, 0, 1)).all():
        raise ValueError("Invalid votes")
    return result.astype(np.int8)


def report():
    blocks = []
    for n, src in PANELS:
        data = io.load(src.DEST, PINS[n])
        bank = io.load(src.file(n + 3, "policy"), PINS[n + 3])["bank"]
        raws = (
            io.load(src.file(i, name), PINS[i])
            for i, name in enumerate(src.MODELS, n + 1)
        )
        blocks.append(decide(data, bank, raws))
    return {
        "run": 7246,
        "registration": REG,
        "sources": [PINS[i] for n, _ in PANELS for i in range(n, n + 4)],
        "methods": METHODS,
        "layout": "Clean votes by panel, model, reader and ticket. The direct reader adds 2d and ed to the neutral margin. Only the group and language columns are visible.",
    }, {"choice": np.stack(blocks)}


if __name__ == "__main__":
    io.save(DEST, *report())
