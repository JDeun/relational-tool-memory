"""R9684. Seal score lookup and all utility choices before inspecting answers."""

import numpy as np
import rtm_repair_memodayutility_data as m
from rtm_repair_memodaycausesafe_audit import differing
from rtm_repair_memodaycausewrite_routes import classify
from rtm_repair_memodayutility_fit import bins


def select(counts, p):
    if (
        not ((p >= 0.5) & (p <= 1)).all()
        or counts.shape != (2, 7, 3, 4, 5, 2)
        or (counts < 0).any()
    ):
        raise ValueError("Expected confidence above chance")
    values = counts[..., 0, None] * p + counts[..., 1, None] * (1 - p)
    chosen = (values >= values.max(-2, keepdims=True) - 1e-10).argmax(-2)
    chosen[..., p == 0.5] = 0
    return chosen.astype(np.uint8)


def routes(old, site, reply, prob):
    if (
        site.shape != (len(old), 3, 2, 4, 8)
        or reply.shape != site.shape
        or prob.shape != (*site.shape[:-1], 32)
        or not np.isin(old, (-1, 1)).all()
        or not ((0 <= prob) & (prob <= 1)).all()
    ):
        raise ValueError("Invalid transcript")
    prior = old[:, None, None, None, :]
    address = site[..., None] == np.arange(32)
    count = address.sum(-2, dtype=np.uint8)
    conflict = (address & (reply[..., None] != prior[..., None, :])).sum(
        -2, dtype=np.uint8
    )
    groups = count * (count + 1) // 2 + conflict
    bank = np.where(differing(site, reply), classify(groups), 2)
    signed = (1 - 2 * prob) * prior
    rows = np.stack([bank, np.sign(signed), np.maximum(prob, 1 - prob)], axis=-1)
    unique, key = np.unique(rows.reshape(-1, 3), axis=0, return_inverse=True)
    return unique, key.reshape(prob.shape).astype(np.int32)


def assemble(grid, prob, counts, unique):
    if (
        grid.shape != (2, 7, 3, 9, 16, 16)
        or not np.isfinite(grid).all()
        or prob.shape != (2, 16, 16)
    ):
        raise ValueError("Invalid frozen grids")
    mags = select(counts, unique[:, 2])
    membership = bins(prob)
    indices = np.indices((16, 16))
    table = np.empty((2, 11, len(unique), 16, 16), np.uint8)
    for i, j in np.ndindex(2, 11):
        b = unique[:, 0, None, None].astype(int)
        d = unique[:, 1, None, None].astype(int)
        if j < 7 or j == 10:
            scale = mags[
                i, j if j < 7 else 0, b, membership[i], np.arange(len(b))[:, None, None]
            ]
        else:
            scale = {7: 4, 8: np.rint(4 * (2 * unique[:, 2, None, None] - 1)), 9: 2}[j]
        table[i, j] = 4 + d * scale * (-1 if j == 10 else 1)
    scores = np.stack(
        [
            np.stack(
                [
                    grid[i, j if j < 7 else 0, b, table[i, j], indices[0], indices[1]]
                    for j in range(11)
                ]
            )
            for i in range(2)
        ]
    )
    return {"ticks": table, "scores": scores}


def report():
    bank = m.read(9680)
    unique, key = routes(
        bank["old"], *(bank[k][..., 0, :] for k in ("site", "reply", "prob"))
    )
    raw = [m.read(n) for n in (9682, 9683)]
    out = assemble(
        np.stack([r["grid"][0] for r in raw]),
        np.stack([r["prob"][0] for r in raw]),
        m.read(9681)["counts"],
        unique,
    )
    return m.meta(
        9684,
        [9680, 9681, 9682, 9683],
        "Observed key (bank, sign, chosen probability) maps to a frozen tick and score per model, reader and item. Controls 7 to 10 are internal double, linear, unit and reversed utility.",
        arms=m.ARMS,
    ), {"unique": unique, "key": key, **out}


if __name__ == "__main__":
    m.io.save(m.file(9684, "seal"), *report())
