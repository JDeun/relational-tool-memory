"""R9062. Matched deployment costs at the selection and application boundary."""

import numpy as np
import rtm_repair_memodayroutecost_measure as data


def summarize(raw, pol, hits):
    equal = np.testing.assert_array_equal
    equal(raw["order"], data.schedule())
    equal(raw["size"], np.broadcast_to(raw["size"][0], (15, 40)))
    if (
        raw["ticks"].shape != (15, 40, 2, 3)
        or raw["checks"].shape != (15, 40, 2)
        or np.any(raw["size"] <= 0)
    ):
        raise ValueError("Incomplete measurement")
    delta = np.diff(raw["ticks"], axis=-1)
    if (
        np.any(delta <= 0)
        or not np.isfinite(raw["checks"]).all()
        or (raw["checks"] < 0).any()
    ):
        raise ValueError("Invalid timer or output check")
    med = np.median(delta, axis=0).reshape(*data.DESIGN, 2, 2) / 1e6
    cold = np.median(delta.sum(-1), axis=0).reshape(*data.DESIGN, 2) / 1e6
    costs = med[..., 1]
    checks = raw["checks"].max((0, 1))
    ok = checks[0] == 0 and checks[1] <= 2e-5
    old, new, direct = costs[1, -1, [0, 2, 3]]
    count = np.sum(pol["initial"][:2] < 0, axis=(1, 2))
    dots = np.zeros(data.DESIGN, dtype=np.int64)
    dots[:, :, :2] = (
        256 + count[:, None, None] * np.array(data.source.WIDTHS)[None, :, None]
    )
    dots[:, :, 2:4] = 256 * np.array(data.source.WIDTHS)[None, :, None]
    return {
        "ms": med,
        "totalMs": cold,
        "bytes": raw["size"][0].reshape(*data.DESIGN),
        "dots": dots,
        "checks": checks,
        "matched": np.asarray(ok),
        "faster": np.asarray(ok and new[1] <= 0.85 * old[1] and new[0] < old[0]),
        "internal": np.asarray(
            ok
            and new[1] <= 0.90 * direct[1]
            and new[0] < direct[0]
            and hits[1, -1, 1] >= hits[1, -1, 2]
        ),
    }


def report():
    return {
        "run": 9062,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9058, 9059, 9061)],
        "arms": data.ARMS,
        "layout": "Medians in ms over 15 repetitions of 256 reports. Phase, width, arm, wall/CPU, preparation/processing. Total is median of paired sums.",
    }, summarize(
        data.read(9061), data.source.read(9058), data.source.read(9059)["hits"]
    )


if __name__ == "__main__":
    data.io.save(data.file(9062, "score"), *report())
