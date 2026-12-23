"""R8854. Select once before seeing any semantic requests or answers."""

import numpy as np
import rtm_repair_memodaynotice_data as data


def route(histories, calls, probe):
    used = calls.astype(bool)
    if not (calls.reshape(8, 8).sum(1) == 3).all() or (probe[~used] != -1).any():
        raise ValueError("Unexpected intervention panel")
    if not (probe[used, :2] == probe[used, 2, None]).any(1).all():
        raise ValueError("Unrecognized result")
    return np.where(
        used, probe[:, 1] == probe[:, 2], histories[:, 0, 1] == histories[:, 0, 2]
    ).astype(np.int64)


def report():
    obs = data.read(8853)
    rng = np.random.default_rng(885306)
    return {
        "run": 8854,
        "registration": data.REG,
        "sources": [data.PINS[8853]],
        "seeds": [885306],
        "layout": "Source 0=A or 1=B, observed reply when checked and first history otherwise. Order of six timed methods per group of eight.",
    }, {
        "choice": route(obs["histories"], obs["calls"], obs["probe"]),
        "order": np.stack([rng.permutation(6) for _ in range(8)]),
    }


if __name__ == "__main__":
    data.io.save(data.file(8854, "extra"), *report())
