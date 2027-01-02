"""R9412. Integrate competing historical explanations before observing the prefix."""

import numpy as np
import rtm_repair_memodayplanlookup_data as m
from rtm_repair_memodayprobeagain_measure import rank

BITS = 1 << np.arange(8)
CHANGED = (np.arange(256)[:, None] & BITS) != 0
FLIP = np.arange(128)[:, None] ^ BITS[:7]


def table(old, now, order, masks):
    # Each independent word has mass two. Integrate unprobed sites analytically.
    free = np.where(now == old, old, 0)
    signs = np.where(CHANGED, -old[order], old[order])
    sums = 2 * np.tile(free.astype(np.int64), (256, 1))
    sums[:, order] = 2 * signs

    def add(row, weight):
        sums[(row[order] != old[order]) @ BITS] += weight * row.astype(np.int64)

    add(old, 256)
    add(now, 256)
    for mask in masks:
        add(np.where(mask, now, old), 128)
        add(np.where(mask, old, now), 128)
    out = np.zeros((128, 8, 2, 32), np.int64)
    for j in range(8):
        pair = [
            (sums * (signs[:, j, None] == s)).reshape(2, 128, 32).sum(0)
            for s in (-1, 1)
        ]
        for reply in (0, 1):
            base = pair[reply]
            reverse = pair[1 - reply]
            for k, site in enumerate(order[:7]):
                # Actual change and stale-both have identical replies.
                # Only the actual change reverses the signed target.
                alt = reverse if j == k else base
                flipped = alt[FLIP[:, k]]
                out[:, j, reply] += 2 * flipped + base[FLIP[:, k]] + alt + base
                out[:, j, reply, site] -= 2 * flipped[:, site]
    return out


def choose(total):
    value = np.abs(total).sum((-2, -1))
    first = value.argmax(-1)
    return np.where(value[..., -1] == value.max(-1), 7, first).astype(np.int8)


def build(bank):
    episodes = bank["episodes"]
    axis = np.linalg.svd(
        episodes - episodes.mean(2, keepdims=True), full_matrices=False
    )[2][:, 0]
    group = (axis > 0) == (axis[:, :1] > 0)
    order = np.empty((len(group), 8), np.int64)
    total = np.empty((len(group), 128, 8, 2, 32), np.int64)
    for i, g in enumerate(group):
        order[i], old, now = rank(bank["totals"][i], bank["tie"][i])
        total[i] = table(old, now, order[i], np.stack((np.arange(32) < 16, g)))
    return {"group": group, "order": order, "total": total, "action": choose(total)}


def report():
    return {
        "run": 9412,
        "registration": m.REG,
        "sources": [m.PINS[9411]],
        "layout": "Total signed target mass by history, first seven change bits, selected rank, normalized final sign and address. Maximize expected matches with novel then lowest rank winning ties.",
    }, build(m.read(9411))


if __name__ == "__main__":
    m.io.save(m.file(9412, "plan"), *report())
