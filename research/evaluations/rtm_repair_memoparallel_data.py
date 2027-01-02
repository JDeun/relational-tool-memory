"""R7918. Reuse the fixed R7900 development panel with rotating training reliabilities."""

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

REG = "2c714ea6823d0a2cfc37fd1409cfd5094060aac7"
MODELS = ("qwen", "gemma")
TRAIN = np.array([[0.25, 0.10], [0.10, 0.25], [0.10, 0.10], [0.25, 0.25]])
TRUST = np.array([[0.35, 0.10], [0.20, 0.20], [0.10, 0.35]])


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memoparallel-{label}.json"


DEST = file(7918, "data")


def rotate():
    tool, _, h, b, j = np.indices((64, 2, 2, 2, 2)).reshape(5, -1)
    trust = TRAIN[(tool + np.arange(4)[:, None]) % 4]
    e, f = np.moveaxis(trust, -1, 0)
    mass = np.stack(
        [
            0.5 * np.where(h == (t ^ j), 1 - e, e) * np.where(b == (t ^ j), 1 - f, f)
            for t in range(2)
        ],
        -1,
    )
    np.testing.assert_allclose(mass.sum((1, 2)), 256, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(mass[:, ::2], mass[:, 1::2, ::-1])
    return trust, mass


def report():
    import rtm_repair_memomasknum_data as panel
    import rtm_repair_memoprecise_data as dev

    x = io.load(panel.DEST, PINS[7900])
    d = io.load(dev.DEST, PINS[7882])
    np.testing.assert_array_equal(d["trainKey"], x["trainKey"])
    if set(x["testText"].ravel()) & set(d["trainText"]):
        raise ValueError("Training overlap")
    record = {
        k: x[k]
        for k in (
            "runs",
            "groups",
            "names",
            "testText",
            "repairedText",
            "repairedCheckText",
            "general",
        )
    }
    for k in ("testKey", "repairedKey", "repairedCheckKey"):
        record[k] = x[k][..., :19].copy()
    trust, mass = rotate()
    record.update(
        trainKey=x["trainKey"][..., :19].copy(),
        trainText=d["trainText"],
        trainTrust=trust,
        trainMass=mass,
        profiles=TRUST,
    )
    return {
        "run": 7918,
        "registration": REG,
        "sources": [PINS[7882], PINS[7900]],
        "layout": "Four training rotations of 1024 rows, three inference profiles. Prior R7900 development evaluation reused, no new independent tools.",
    }, record


if __name__ == "__main__":
    io.save(DEST, *report())
