"""R8714. Apply virtual joint corrections without overwriting raw experience."""

import numpy as np
import rtm_repair_memodaycoflip_data as data
from rtm_repair_memodaycoflip_policy import archives
from rtm_repair_memodaystatus_sql import infer
from rtm_repair_memodaytwin_observe import apply, select
from rtm_repair_memodaytwin_policy import polarities
from rtm_repair_memodaytwin_service import observe


def panels(x, ep, obs):
    sign = polarities(x)
    current = infer(ep["base"], ep["newProbe"], ep["current"])
    a, b = np.moveaxis(sign[:, :, :, :, None, :] * current, 1, 0)
    flip = (obs >= 0) & (obs != x["received"][:, 0])

    def update(index, joint):
        active = flip[index]
        new_a = np.where(active[..., None, None], -a, a)
        new_b = np.where((active & joint)[..., None, None], -b, b)
        return select(new_a, new_b)

    return np.stack(
        [
            update(0, x["coupled"]),
            update(0, False),
            update(1, x["coupled"]),
            update(0, True),
            select(a, b),
        ]
    )


def report():
    x = data.read(8713)
    public, hid = archives()
    for k, v in public.items():
        np.testing.assert_array_equal(x[k], v)
    checks = [observe(mask, public, hid) for mask in np.split(x["mask"], 2, axis=1)]
    observed, calls = [np.concatenate(v, axis=1) for v in zip(*checks, strict=True)]
    ep, lock = data.prior.read(8703), data.prior.read(8706)
    signs = panels(x, ep, observed)
    pred = np.stack(
        [apply(x, ep, data.prior.read(8704 + i), lock, i, signs) for i in range(2)]
    )
    return {
        "run": 8714,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8703, 8704, 8705, 8706, 8713)],
        "arms": data.ARMS,
        "sharing": data.SHARING,
        "layout": "Predictions frozen before current answer join. Shared response for the first, second and fourth paths. No change to the raw receipts.",
    }, {"observed": observed, "calls": calls, "prediction": pred}


if __name__ == "__main__":
    data.io.save(data.file(8714, "observe"), *report())
