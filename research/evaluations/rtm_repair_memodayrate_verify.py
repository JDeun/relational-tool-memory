"""R9030. Recount measured responses and independently audit the batching tradeoff."""

from math import fsum

import numpy as np
from rtm_repair_memodaypairedhint_verify import _energy, _panel

SHAPE = (5, 4, 64, 4)


def _model(raw, pred, target):
    setup = _panel(raw["setupMs"], (5,), "fiu", "setupMs")
    space = _panel(raw["setupPeak"], (5,), "iu", "setupPeak")
    pairs = _panel(raw["setupMJ"], (5, 2), "iu", "setupMJ")
    if setup[0] or space[0] or pairs[0].any() or not setup[1:].all():
        raise ValueError("Exactly the four reference paths must pay for setup")
    prep = [0, *_energy(pairs[1:], (4, 2), "setupMJ")]
    wall = _panel(raw["wallMs"], (5, 4), "fiu", "wallMs")
    peak = _panel(raw["peak"], (5, 4), "iu", "peak")
    energy = _energy(raw["mJ"], (5, 4, 2), "mJ")
    latency = _panel(raw["latency"], (5, 4, 256), "fiu", "latency")
    if not wall.all() or not latency.all():
        raise ValueError("Elapsed and response times must be positive")

    rows = []
    for arm in range(5):
        hits = flips = 0
        for world in range(4):
            choices = pred[arm, world]
            hits += np.count_nonzero(choices == target[world])
            flips += np.count_nonzero(choices != pred[1, world])
            if arm != 4:
                counts = np.unique(latency[arm, world], return_counts=True)[1]
                if np.any(counts % 8):
                    raise ValueError("A batch must give eight answers the same latency")
        if not hits:
            raise ValueError("Energy per correct answer is undefined at zero hits")
        # Only wall time is additive. Each batch latency belongs to eight answers.
        ms = fsum([setup[arm], *wall[arm]])
        mj = prep[arm] + sum(energy[4 * arm : 4 * arm + 4])
        high = max(int(space[arm]), int(peak[arm].max()))
        ordered = sorted(latency[arm].ravel().tolist())
        # Interpolate at 0.95 * (1024 - 1) = 971 + 17/20.
        p95 = (3 * ordered[971] + 17 * ordered[972]) / 20
        rows.append((hits, ms, high, 1000 * hits / ms, mj / (1000 * hits), p95, flips))
    names = ("hits", "ms", "peak", "rate", "unit", "p95", "flips")
    out = dict(zip(names, zip(*rows, strict=True), strict=True))
    h, r, u = out["hits"], out["rate"], out["unit"]
    out["passed"] = r[1] >= 2 * r[4] and h[1] + 4 >= h[4] and u[1] <= u[4]
    out["unique"] = all(h[1] >= h[k] + 8 and r[1] > r[k] for k in (0, 2, 3))
    return out


def check(raw, lock, target, expected):
    if len(raw) != 2:
        raise ValueError("Expected two backbone captures")
    pred = _panel(lock["pred"], (2, *SHAPE), "biu", "pred", binary=True)
    target = _panel(target, (4, 64, 4), "biu", "target", binary=True)
    rows = [_model(row, p, target) for row, p in zip(raw, pred, strict=True)]
    checked = {k: np.asarray([r[k] for r in rows]) for k in rows[0]}
    if checked.keys() != expected.keys():
        raise ValueError("Missing or unexpected R9029 field")
    for key, value in checked.items():
        np.testing.assert_equal(expected[key].shape, value.shape, err_msg=key)
        if value.dtype.kind == "f":
            np.testing.assert_allclose(
                expected[key], value, rtol=1e-12, atol=1e-12, err_msg=key
            )
        else:
            np.testing.assert_array_equal(
                expected[key], value, strict=True, err_msg=key
            )
    return checked


def report():
    import rtm_repair_memodayrate_data as data

    target = data.labels(data.read(9024)["seeds"])
    qwen, gemma, lock, score = map(data.read, range(9026, 9030))
    checked = check([qwen, gemma], lock, target, score)
    return {
        "run": 9030,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9024, 9026, 9027, 9028, 9029)],
        "layout": (
            "Independently recomputed 1024 decisions per path, per-answer p95, "
            "one-time setup, four world costs, batching and placement gates."
        ),
    }, {
        "reproduced": np.ones(2, dtype=bool),
        "passed": checked["passed"],
        "unique": checked["unique"],
    }


if __name__ == "__main__":
    import rtm_repair_memodayrate_data as data

    data.io.save(data.file(9030, "verify"), *report())
