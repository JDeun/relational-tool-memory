"""R8648. Commit action locations before querying the diagnostic service."""

import numpy as np
import rtm_repair_memodayprobe_data as data


def two(priority):
    if priority.shape[-1] != 512 or not np.isfinite(priority).all():
        raise ValueError("Expected 512 finite priorities")
    x = priority.reshape(-1, 8)
    idx = np.argsort(x, kind="stable", axis=-1)[:, :2]
    result = np.zeros_like(x, dtype=bool)
    np.put_along_axis(result, idx, True, axis=1)
    return result.reshape(priority.shape)


def positions(score):
    if score.shape != (2, 3, 8, 512) or not np.isfinite(score).all():
        raise ValueError("Incomplete initial scores")
    margin, prior, z = score[:, :, 0], score[:, :, 1], score[:, :, 2]
    internal, gate = two(abs(margin)), two(abs(z))
    same = (margin >= 0) == (prior >= 0)
    random = np.broadcast_to(
        two(np.random.default_rng(864803).random(512)), margin.shape
    )
    return np.stack([internal, gate, random, two(same), gate, internal], axis=2)


def report():
    return {
        "run": 8648,
        "registration": data.REG,
        "sources": [data.PINS[8645]],
        "arms": data.ARMS[:6],
        "seed": 864803,
        "layout": "Two actions for each eight arrivals. No service results are available at selection.",
    }, {"mask": positions(data.prior.read(8645)["score"])}


if __name__ == "__main__":
    data.io.save(data.file(8648, "policy"), *report())
