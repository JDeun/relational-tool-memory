"""R7309. Freeze matched per-display signal and four physical margins."""

import numpy as np
import rtm_repair_grounded_policy as prior

io, PINS = prior.io, prior.PINS
REG = "7677403ee728ab4249f7b637c217d1e0d2d76272"
SOURCES = (7300, 7301, 7302, 7303)


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-conduct-{label}.json"


DEST = file(7309, "policy")


def matched(raw):
    values = raw["logits"].astype(float)
    if values.shape != (23, 128, 2, 2) or not np.isfinite(values).all():
        raise ValueError("Expected all paired forwards")
    score = values @ np.array([1, -1])
    signal = raw["mid"][9:13, :, :, 0]
    np.testing.assert_allclose(signal, -raw["mid"][13:17, :, :, 0], atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        signal,
        raw["signal"][17:21, :, :, 0] - raw["signal"][5:9, :, :, 0],
        atol=1e-10,
        rtol=0,
    )
    return np.stack(
        [signal, *np.split(score[5:21], 4), raw["learned"][9:13].mean(-1)], -1
    )


def report():
    data, _, _, raws = prior.inputs()
    f = io.load(prior.DEST, PINS[7303])
    return {
        "run": 7309,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Model, orientation, ticket, display; r, B, P, N, L, learned mean. No trust threshold applied to the fixed final sign.",
    }, {
        "raw": np.stack([matched(x) for x in raws]),
        "state": f["state"],
        "slot": data["index"][:, :2] @ [2, 1],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
