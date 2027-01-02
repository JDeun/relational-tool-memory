"""R8630. Request paired reads using only single-view signals."""

import numpy as np
import rtm_repair_memodayrefer_data as data
from rtm_repair_memodayselect_policy import two


def allocate(margin, score):
    if (
        margin.shape != (3, 256)
        or score.shape != (3, 3, 256, 7)
        or not np.isfinite(margin).all()
        or not np.isfinite(score).all()
    ):
        raise ValueError("Malformed first-pass decision")
    x = score[0, 0]
    use = np.zeros((3, 10, 256), bool)
    use[:, 0] = two(abs(margin))
    use[:, 1] = two(abs(x[:, :3].T))
    use[:, 2] = use[:, 1]
    use[:, 3] = two(np.random.default_rng(863003).random(256))
    use[:, 4] = two(abs(x[:, 3]))
    use[:, 5] = two(-abs(x[:, 4:].T - x[:, 3]))
    use[:, 7] = use[:, 0]
    use[:, 8:] = True
    return use


def apply(pred, mask):
    path = np.isin(np.arange(10), [2, 7, 9])
    a = pred[:, np.where(path, 3, 0)]
    b = pred[:, np.where(path, 17, 16)]
    return np.where(mask[..., None], b, a)


def report():
    locked = data.prior.read(8627)
    masks = []
    rows = []
    for j in range(2):
        raw = data.prior.read(8625 + j)
        m = allocate(raw["margin"], locked["score"][j])
        masks.append(m)
        rows.append(apply(locked["prediction"][j], m))
    return {
        "run": 8630,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8625, 8626, 8627)],
        "arms": data.ARMS,
        "seed": 863003,
        "layout": "Two extra reads per eight, selected from first-pass outputs only. Arms 6, 8 and 9 are endpoints.",
    }, {"mask": np.stack(masks), "prediction": np.stack(rows)}


if __name__ == "__main__":
    data.io.save(data.file(8630, "policy"), *report())
