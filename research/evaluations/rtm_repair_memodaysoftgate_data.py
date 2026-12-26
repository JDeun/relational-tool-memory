"""R9230. Reconstruct source-change probabilities from two fixed SQLite traces."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaybundle_data as b
import rtm_repair_memodaygate_data as gate  # noqa: F401
import rtm_repair_memodayspancap_data as cap
from rtm_prefix_locks import PINS

REG = "c735824f20b5591409161ac94e89d638c4e5a2d7"
NAMES = ("data", "policy", "score", "verify")
ARMS = ("gate", "off", "concat", "post")
MODES = ("prior", "hard8", "soft8", "hard9", "soft9")


def file(n, label):
    if n not in range(9230, 9234) or label != NAMES[n - 9230]:
        raise ValueError("Unknown soft source stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaysoftgate-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9230]), PINS[n])


def reconstruct(order, sites, bits, table, plan):
    if (
        sites.shape != bits.shape
        or sites.shape[-2:] != (2, 9)
        or not np.array_equal(np.sort(order), np.arange(32))
    ):
        raise ValueError("Missing matched queries")
    if not (
        np.all(bits[..., 0, 8] == -1)
        and np.all(sites[..., 0, 8] == -1)
        and np.isin(bits[..., 1, :], (0, 1)).all()
        and np.all((sites[..., 1, :] >= 0) & (sites[..., 1, :] < 32))
    ):
        raise ValueError("Incomplete or unexpected observations")
    np.testing.assert_array_equal(sites[..., 0, :8], sites[..., 1, :8])
    np.testing.assert_array_equal(bits[..., 0, :8], bits[..., 1, :8])
    word = bits[..., 0, :8] @ (1 << np.arange(7, -1, -1))
    np.testing.assert_array_equal(order[table["ranks"][word]], sites[..., 0, :8])
    inverse = np.argsort(order)
    rank = inverse[sites[..., 1, 8]]
    if np.any(rank[..., None] == table["ranks"][word]):
        raise ValueError("Ninth query repeats a previous site")
    p8 = table["posterior"][word]
    p9 = plan["after"][word, rank, bits[..., 1, 8]]
    return np.stack((p8[..., inverse], p9[..., inverse]), axis=-2)


def report():
    trace = cap.read(9214)
    prior, plan = b.ninth.table.read(9128), b.ninth.read(9134)
    p = np.stack(
        [
            reconstruct(
                order,
                trace["sites"][i, ..., :2, :],
                trace["bits"][i, ..., :2, :],
                prior,
                plan,
            )
            for i, order in enumerate(trace["order"])
        ]
    )
    np.testing.assert_array_equal(np.round(p, 12) > 0.5, trace["decision"][..., :2, :])
    return {
        "run": 9230,
        "registration": REG,
        "sources": [PINS[n] for n in (9128, 9134, 9214)],
        "layout": "History, regime, map, eight or nine observed changes, public site. No true change used to select or weight the source.",
    }, {"posterior": p}


if __name__ == "__main__":
    io.save(file(9230, "data"), *report())
