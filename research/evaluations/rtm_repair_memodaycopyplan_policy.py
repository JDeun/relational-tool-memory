"""R9670. Freeze the scale, branch and bank without looking at response labels."""

import numpy as np
import rtm_repair_memodaycopyplan_data as m
from rtm_repair_memodaycausesafe_audit import differing
from rtm_repair_memodaycausewrite_routes import classify


def encode(old, sites, replies, p):
    shape = (len(old), 3, 2, 4, 3)
    if (
        sites.shape != (*shape, 8)
        or sites.shape != replies.shape
        or old.shape != (len(old), 32)
        or p.shape != (*shape, 32)
        or not ((p >= 0) & (p <= 1)).all()
        or not np.isin(old, (-1, 1)).all()
    ):
        raise ValueError("Unexpected prior or transcript")
    diverse = differing(sites, replies)
    prior = old[:, None, None, None, None, :]
    address = sites[..., None] == np.arange(32)
    count = address.sum(-2, dtype=np.uint8)
    conflict = (address & (replies[..., None] != prior[..., None, :])).sum(
        -2, dtype=np.uint8
    )
    groups = count * (count + 1) // 2 + conflict
    bank = np.where(diverse, classify(groups), 2)
    ticks = 4 + np.rint(4 * prior * (1 - 2 * p))
    return (bank * 9 + ticks).astype(np.uint8)


def report():
    raw = m.read(9669)
    return m.meta(
        9670,
        [9659, 9669],
        "Bank times nine plus signed tick. Use R9659 adaptive correction on all three plans. R9662 grids will be attached before joining targets.",
        policies=m.PLANS,
    ), {"indices": encode(raw["old"], raw["site"], raw["reply"], raw["prob"])}


if __name__ == "__main__":
    m.io.save(m.file(9670, "policy"), *report())
