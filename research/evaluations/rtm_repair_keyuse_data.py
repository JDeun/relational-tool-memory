"""R7390. Connect inspected forward outputs to an intermediate object key."""

import rtm_repair_forward_data as prior

io, PINS, MODELS = prior.io, prior.PINS, prior.MODELS
REG = "b6be1101d8b1a9e1dace96b8485137ba3a50b10d"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-keyuse-{label}.json"


DEST = file(7390, "data")


def prepare(d):
    from rtm_repair_keyuse_panel import panel

    payload = panel(d["index"][:, :2].copy())
    # One current observed outcome selects the rule. Current truth and action labels are not read here.
    aligned = (d["mass"][[3, 6]] - d["mass"][0]).sum(2)
    if (
        aligned.shape != (2, 128, 2)
        or not (aligned > 0).sum(-1).min() == 1
        or (aligned > 0).sum(-1).max() != 1
    ):
        raise ValueError("Expected one selected rule per inspection")
    key = aligned.argmax(-1)
    if (key[0] == key[1]).any():
        raise ValueError("Paired inspection does not switch key")
    return {**payload, "key": key, "general": d["general"]}


def report():
    return {
        "run": 7390,
        "registration": REG,
        "sources": [PINS[7369]],
        "layout": "Forty object pairs in both languages with crossed object and answer order. Eight calibration pairs. Remaining 128 events matched to forward tickets by independent shuffles, seed 739001. Key indices 0 and 1 denote object numbers 1 and 2.",
    }, prepare(io.load(prior.DEST, PINS[7369]))


if __name__ == "__main__":
    io.save(DEST, *report())
