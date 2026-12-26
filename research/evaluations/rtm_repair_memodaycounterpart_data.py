"""R9304. Match two partners for each fixed question and selected report."""

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayfocuspair_data as focus
from rtm_prefix_locks import PINS

REG = "0978a4d811e9d056d3e4dd67ad5334c6c2cbe119"
NAMES = ("data", "score", "verify")
ARMS = ("shared", "off", "direct", "post", "concat", "postConcat")
READERS = tuple(focus.ARMS.index(name) for name in ARMS)


def file(n, label):
    if n not in range(9304, 9307) or label != NAMES[n - 9304]:
        raise ValueError("Invalid counterpart stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaycounterpart-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9304]), PINS[n])


def pair(bank, policy):
    index = bank["index"]
    signs = policy["direction"][0]
    if (
        index.shape != (64, 4, 2)
        or index.dtype.kind not in "iu"
        or not np.isin(index, [0, 1, 2, 3]).all()
        or not np.array_equal(index, index[::4].repeat(4, axis=0))
        or signs.shape != (2, 64)
        or not np.isin(signs, [-1, 1]).all()
        or not np.array_equal(signs[0], -signs[1])
        or not np.array_equal(signs, signs[:, ::4].repeat(4, axis=1))
    ):
        raise ValueError("Expected shared edges and opposite institution choices")
    scores = policy["scores"][0, list(READERS)]
    if (
        scores.shape != (6, 2, 64, 4)
        or not np.isfinite(scores).all()
        or not np.array_equal(policy["pred"][0, list(READERS)], scores > 0)
    ):
        raise ValueError("Invalid clean scores or predictions")

    # Stable order groups by selected report, then by original edge number.
    slots = np.arange(64)[:, None, None]
    ordered = np.argsort(index.reshape(64, 8), axis=1, kind="stable")
    edge, side = np.divmod(ordered.reshape(64, 4, 2), 2)
    tenant = side ^ (signs[0, :, None, None] < 0)
    selected = index[slots, edge, side]
    other = index[slots, edge, 1 - side]
    labels = focus.labels(index)
    truth = labels[slots, edge, side]
    conflict = truth != labels[slots, edge, 1 - side]
    if (
        not (selected == np.arange(4)[None, :, None]).all()
        or not (edge[..., 0] < edge[..., 1]).all()
        or not np.isin(selected ^ other, [1, 2]).all()
        or not (conflict.sum(-1) == 1).all()
    ):
        raise ValueError("Each report must meet one neighbor along each fact")
    return {
        "edge": edge,
        "tenant": tenant,
        "other": other,
        "conflict": conflict,
        "truth": truth[..., 0],
        "scores": scores[:, tenant, slots, edge],
    }


def report():
    return {
        "run": 9304,
        "registration": REG,
        "sources": [PINS[n] for n in (9267, 9271)],
        "arms": ARMS,
        "layout": "Retrospective clean R9271 observations. Slot, selected report, two appearances in ascending edge order. Scores have a leading reader axis. Conflict means the partner differs on the queried fact.",
    }, pair(focus.read(9267), focus.read(9271))


if __name__ == "__main__":
    io.save(file(9304, "data"), *report())
