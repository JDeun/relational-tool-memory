"""R9567. Freeze source choices and classify observable conflicts before scoring."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaywriter_data as w
from rtm_prefix_locks import PINS

REG = "6c482f60854d13980acedfb0e2345b567d8e7668"
NAMES = ("policy", "score", "verify")
READERS = (0, 3, 4, 5, 6)
POLICIES = ("hard", "rounded", "old", "neutral", "last")


def file(n, label):
    if n not in range(9567, 9570) or label != NAMES[n - 9567]:
        raise ValueError("Unknown choice experiment")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayresolve-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9567]), PINS[n])


def choose(old, site, reply, prob):
    if (
        site.shape != reply.shape
        or site.shape != (*prob.shape[:-1], 8)
        or prob.shape != (len(old), 2, 2, 4, 32)
        or old.shape != (len(old), 32)
        or not np.isin(site, np.arange(32)).all()
        or not np.isin(reply, (-1, 1)).all()
        or not np.isin(old, (-1, 1)).all()
        or not ((prob >= 0) & (prob <= 1)).all()
    ):
        raise ValueError("Invalid observations")
    prior = np.broadcast_to(old[:, None, None, None, :], prob.shape)
    p = np.where(prior > 0, 1 - prob, prob)
    visits = np.zeros_like(prior, dtype=np.uint8)
    conflicts = visits.copy()
    latest = prior.copy()
    for k in range(8):
        address = site[..., k, None]
        response = reply[..., k, None]
        for data, inc in (
            (visits, 1),
            (conflicts, response != np.take_along_axis(prior, address, axis=-1)),
        ):
            np.put_along_axis(
                data, address, np.take_along_axis(data, address, axis=-1) + inc, axis=-1
            )
        np.put_along_axis(latest, address, response, axis=-1)
    if visits.max() > 2:
        raise ValueError("At most two replicas")
    groups = visits * (visits + 1) // 2 + conflicts
    ticks = np.stack(
        [
            np.sign(p - 0.5) * 4 + 4,
            np.rint(8 * p),
            4 + 4 * prior,
            np.full_like(prior, 4),
            4 + 4 * latest,
        ]
    )
    return {"ticks": ticks.astype(np.uint8), "groups": groups}


def report():
    bank = w.read(9551)
    return {
        "run": 9567,
        "registration": REG,
        "sources": [PINS[9551]],
        "policies": POLICIES,
        "layout": "DP routing for all phases. Group is unvisited, agree, disagree, agree twice, split or disagree twice relative to past. Only posterior, old and observed transcript used.",
    }, choose(bank["old"], *(bank[k][..., 4, :] for k in ("site", "reply", "prob")))


if __name__ == "__main__":
    io.save(file(9567, "policy"), *report())
