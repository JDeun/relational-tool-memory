"""R7216. Choose bypass, relation or fusion from the observed correction alone."""

import numpy as np
import rtm_repair_gainpair_policy as grid
import rtm_repair_repeatstop_policy as stop

old, io, PINS, REG = stop.old, stop.io, stop.PINS, grid.REG
PATH = (17, 4, 2, 2, 2, 16)
EPS = 1e-12


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-useagain-{label}.json"


DEST = file(7216, "policy")


def modes(confidence):
    if not ((confidence >= -EPS) & (confidence <= 1 + EPS)).all():
        raise ValueError("Nonprobability")
    return np.searchsorted(
        np.array([0.5, 0.75]) - EPS, confidence, side="right"
    ).astype(np.int8)


def decide(q, estimate, matches, calls, state):
    if (
        q.shape != (4, 16)
        or estimate.shape != (17,)
        or matches.shape != (4, 2, 2, 16)
        or calls.shape != PATH
        or state.shape != PATH
        or not all(((x >= 0) & (x <= 1)).all() for x in (q, estimate))
        or not np.isin(matches, (-1, 1)).all()
        or not np.isin(calls, range(3)).all()
        or not np.isin(state, range(4)).all()
    ):
        raise ValueError("Invalid conditional observations")
    if (
        ((calls == 0) != (calls[:, :, :, :1, :1] == 0)).any()
        or (calls != calls[:, :, :, :, :1]).any()
        or ((calls == 1) & (state != state[:, :, :, :, :1])).any()
    ):
        raise ValueError("Unseen result influenced inspection")
    confidence = np.empty(PATH)
    for w, v, b, t in np.ndindex(4, 2, 2, 2):
        trial = (slice(None), w, v, b, t)
        count = calls[trial]
        final = state[trial]
        if ((count == 0) & (final != w)).any():
            raise ValueError("Changed an uninspected assignment")
        chosen = old.H[w] * old.H[final]
        edit = (chosen[..., None, :] == old.H).all(-1)
        # Mask observations before inference. Each branch only receives purchased signs.
        for n in (0, 1, 2):
            k, slot = np.nonzero(count == n)
            if not len(k):
                continue
            prob = q[w, slot]
            belief = old.prior(prob)
            if n:
                r = matches[w, v, b, slot]
                belief *= np.where(old.H[:, v] == r[:, None], 0.8, 0.2)
            if n == 2:
                s = matches[w, 1 - v, t, slot]
                belief = old.posterior(prob, v, r, s, estimate[k, None])
            confidence[trial][k, slot] = (belief * edit[k, slot]).sum(-1) / belief.sum(
                -1
            )
    return {"confidence": confidence, "mode": modes(confidence)}


def routed(bank, grid):
    if bank.shape != (2, 4, 68, 128) or grid.shape != (2, 4, 81, 128):
        raise ValueError("Missing controls")
    if not np.array_equal(grid[:, :, 0], bank[:, :, 13]):
        raise ValueError("Mismatched bypass")
    internal = np.stack([bank[:, :, i] for i in (13, 45, 46)], axis=2)
    direct = np.stack(
        [
            np.broadcast_to(grid[:, :, :1], grid.shape),
            np.repeat(grid[:, :, ::9], 9, axis=2),
            grid,
        ],
        axis=2,
    )
    return np.concatenate((internal[:, :, :, None], direct), axis=3)


def report():
    f = io.load(stop.src.DEST, PINS[7207])
    actions = io.load(stop.DEST, PINS[7210])
    c = io.load(old.cal.DEST, PINS[7159])["estimate"][1]
    bank = io.load(grid.panel.DEST, PINS[7204])["bank"]
    external = io.load(grid.DEST, PINS[7213])["grid"]
    actions_for_use = decide(
        f["q"],
        c,
        f["matches"],
        actions["calls"][..., 1, :],
        actions["state"][..., 1, :],
    )
    actions_for_use["branches"] = routed(bank, external)
    return {
        "run": 7216,
        "registration": REG,
        "sources": [PINS[n] for n in (7159, 7204, 7207, 7210, 7213)],
        "layout": "Probability that both labels after a price .01 decision are correct. Mode 0 bypasses the write, 1 uses d and 2 uses d+ed. The external grid matches the mode with zero, relation-only or both gains.",
    }, actions_for_use


if __name__ == "__main__":
    io.save(DEST, *report())
