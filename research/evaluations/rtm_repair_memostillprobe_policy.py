"""R8365. Choose a second question to separate the two highest masses."""

import numpy as np
import rtm_repair_memostill_policy as h
import rtm_repair_memostillprobe_data as d
from rtm_repair_memopair_support import table

io, PINS, REG = d.io, d.PINS, d.REG
DEST = d.file(8365, "policy")
NAMES = (
    "adaptive",
    "history",
    "split0",
    "split1",
    "skip",
    "directHybrid",
    "directHidden",
    "directChar",
    "directHistory",
    "directSplit0",
    "directSplit1",
)
eq = np.testing.assert_array_equal


def join(gate, extra, j):
    fourth = np.stack([extra["fourth0"], extra["fourth1"]], 1).argmax(-1).astype(bool)
    slot = np.concatenate((gate["slot"][j], extra["missing"][..., None]), 2)
    writes = np.concatenate((gate["writes"][j], fourth[:, :, None, :]), 2)
    eq(np.sort(slot.reshape(256, 8)), np.tile(np.arange(8), (256, 1)))
    return slot, writes


def plan(gate, catalog, extra, j):
    slot, writes = join(gate, extra, j)
    eq(catalog["choice"], gate["choice"])
    eq(catalog["support"], gate["support"])
    n = len(slot)
    permitted = catalog["agree"]
    eq((slot[..., None] == np.arange(8)).any(2), permitted)
    history = np.stack((catalog["support"], ~catalog["support"]), axis=1)
    # Axes: request, validity condition, observed first bit, reader, hypothesis.
    logmass = (
        8 * gate["scores"][j, :, None, None]
        + np.log(3.0) * history[:, :, None, None, :]
    )
    weights = np.where(permitted[:, None, :, None, :], logmass, -np.inf)
    top = np.argsort(-weights, axis=-1, kind="stable")[..., :2]
    side = np.take_along_axis(history[:, :, None, None, :], top, axis=-1)
    adaptive = (side[..., 0] == side[..., 1]).astype(int)
    zeros = np.zeros_like(adaptive[..., 0])
    pick = np.stack(
        (
            adaptive[..., 0],
            zeros,
            zeros + 1,
            zeros + 2,
            zeros + 3,
            adaptive[..., 0],
            adaptive[..., 1],
            adaptive[..., 2],
            zeros,
            zeros + 1,
            zeros + 2,
        ),
        axis=-1,
    )
    reader = np.array([0] * 6 + [1, 2, 0, 0, 0])
    ranked = weights[..., reader, :]
    # Verify that each adaptive question splits its two leading hypotheses.
    probes = catalog["probes"]
    q = np.take_along_axis(probes[:, None], np.minimum(pick, 2), axis=-1)
    top_response = table()[top, q[..., [5, 6, 7], None]]
    eq(top_response.sum(-1), 1)
    # Counterfactual replies for each method, with the one-answer control
    # ignoring this indicator identically on both branches.
    agrees = table().T[q][..., None, :, :] == np.arange(2)[:, None, None]
    live = agrees | (pick[..., None, :, None] == 3)
    feasible = np.where(live, ranked[..., None, :, :], -np.inf)
    if not np.isfinite(feasible.max(-1)).all():
        raise ValueError("Empty second-reply branch")
    ids = feasible.argmax(-1)
    inside = ids[..., :5]
    matches = inside[..., None] == slot[:, None, :, None, None, :]
    eq(matches.sum(-1), 1)
    actual = writes[
        np.arange(n)[:, None, None, None, None],
        np.arange(2)[None, None, :, None, None],
        matches.argmax(-1),
    ]
    direct = table()[ids[..., 5:, None], gate["states"][:, None, None, None, None, :]]
    actions = np.concatenate((actual, direct.astype(bool)), axis=-2).swapaxes(-1, -2)
    return {"pick": pick, "rules": ids, "actions": actions}


def report():
    gate = io.load(h.DEST, PINS[8353])
    catalog = io.load(d.DEST, PINS[8362])
    items = []
    for j in range(2):
        x, _ = h.raw(j)
        extra = io.load(d.file(8363 + j, d.MODELS[j]), PINS[8363 + j])
        eq(extra["common"], x["best0"])
        eq(extra["fingerprint"], x["fingerprint"])
        np.testing.assert_allclose(
            extra["scores"], gate["scores"][j], atol=1e-9, rtol=0
        )
        items.append(plan(gate, catalog, extra, j))
    return {
        "run": 8365,
        "registration": REG,
        "sources": [PINS[n] for n in (8240, 8241, 8351, 8352, 8353, 8362, 8363, 8364)],
        "arms": NAMES,
        "layout": "Per history and delivered bit, select audit, first split, second split or stop. Freeze prediction under each second reply before replay.",
    }, h.stack(items)


if __name__ == "__main__":
    io.save(DEST, *report())
