"""R8709. Allocate the same two checks before consulting the recheck service."""

import numpy as np
import rtm_repair_memodaytwin_data as data
from rtm_repair_memodaytwin_service import generate


def polarities(x):
    honored = x["received"] == x["offers"][None, ..., 0]
    return np.where(honored[..., None], 1, -1) * (1 - 2 * x["flags"])


def choose(rank):
    rows = rank.reshape(-1, 8)
    chosen = np.argsort(-rows, axis=-1, kind="stable")[:, :2]
    out = np.zeros_like(rows, dtype=bool)
    np.put_along_axis(out, chosen, True, axis=-1)
    return out.reshape(rank.shape)


def report():
    x, _ = generate(data.SEED, data.prior.permutation())
    a, b = np.moveaxis(polarities(x), 1, 0)
    disagreements = np.count_nonzero(a != b, axis=-1)
    noise = np.random.default_rng(870902).random((256, 32))
    random = np.broadcast_to(noise, disagreements.shape)
    mask = np.stack([choose(disagreements + random), choose(random)])
    return {
        "run": 8709,
        "registration": data.REG,
        "sources": [data.PINS[8702]],
        "seed": data.SEED,
        "tieBreak": 870902,
        "layout": "Two environments, two previous deliveries. Zero, one or two incompatible signs. The service returns no true outcome or error position.",
    }, {
        **x,
        "swap": data.prior.read(8702)["swap"],
        "disagreements": disagreements,
        "mask": mask,
    }


if __name__ == "__main__":
    data.io.save(data.file(8709, "policy"), *report())
