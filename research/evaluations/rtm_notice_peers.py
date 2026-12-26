"""R800. Leave the focal tool out when evaluating contemporaneous shared notice quality."""

import numpy as np
import rtm_notice_limit as bound
import torch

study = bound.study
STATES = np.array([0.1, 0.5, 0.9])


def paths():
    rng = np.random.default_rng(80001)
    order = np.stack([rng.permutation(32) for _ in range(512)])
    swap = rng.random(order.shape) < 0.5
    u = rng.random(order.shape)
    return tuple(np.vstack(p).reshape(1024, 8, 4) for p in ((order, order), (swap, ~swap), (u, u)))


def likelihood(u):
    return u[..., None] * STATES + (1 - u[..., None]) * (1 - STATES)


def mean(mass):
    return 0.5 + 0.75 * ((mass * STATES).sum(-1) / mass.sum(-1) - 0.5)


def agree(left, right):
    return ((left > 0.5 + 1e-12) & (right > 0.5 + 1e-12)) | ((left < 0.5 - 1e-12) & (right < 0.5 - 1e-12))


def beliefs(early, final, *, tempered=False, conditional=False):
    # axes are independent orders, sequential groups, concurrent scopes, request index
    assert early.shape[:-1] == final.shape and final.shape[2] == 4
    state = np.full((len(early), 3), 1 / 3)
    result = {"history": [], "peers": [], "both": []}
    if conditional:
        assert tempered
        result.update(half=[], quarter=[])
    if tempered:
        result["full"] = []
    for j in range(early.shape[1]):
        factors = likelihood(early[:, j])
        others = np.stack([np.prod(np.delete(factors, k, axis=1), axis=1) for k in range(4)], axis=1)
        before = state[:, None, None, :]
        result["history"].append(np.broadcast_to(mean(before), early[:, j].shape))
        result["peers"].append(mean(others))
        if tempered:
            result["full"].append(mean(others * before))
            half = np.sqrt(before)
            before = np.sqrt(half)
            if conditional:
                result["half"].append(mean(others * half))
                result["quarter"].append(mean(others * before))
                keep = agree(result["history"][-1], result["peers"][-1])
                before = np.where(keep[..., None], half, before)
        result["both"].append(mean(others * before))
        # Current partial factors are discarded. The four completed paths enter once.
        state = state * likelihood(final[:, j]).prod(1)
        state = 7 / 8 * state / state.sum(1, keepdims=True) + 1 / 24
    return {k: np.stack(v, axis=1) for k, v in result.items()}


def compare(loss, novel, window):
    brier = {k: float(v[:, window].mean()) for k, v in loss.items()}
    gains = {k: v - brier["both"] for k, v in brier.items() if k != "both"}
    unseen = (loss["ignore"] - loss["both"])[:, window][novel[:, window]]
    return {"brier": brier, "gains": gains, "novelVsIgnore": float(unseen.mean())}


def audit(x, y, ref, *, tempered=False, conditional=False):
    order, swap, u = paths()
    panel = x[order, swap.astype(int)]
    label = y[order, :8]
    novel = np.array([bound.trial.experiment.PANELS[k % 8].startswith("novel/") for k in range(32)])[order]
    a, c, d, r = np.moveaxis(panel[..., :8, :], -1, 0)
    last = panel[..., -1, 3]
    change = np.arange(8)[None, :, None] >= 4
    results = {}
    for name, rate in {
        "high": 0.85,
        "random": 0.5,
        "low": 0.15,
        "drop": np.where(change, 0.15, 0.85),
        "recovery": np.where(change, 0.85, 0.15),
    }.items():
        match = (u < rate) ^ swap
        h = beliefs(
            np.where(match[..., None], r, 1 - r),
            np.where(match, last, 1 - last),
            tempered=tempered,
            conditional=conditional,
        )
        loss = {"ignore": (d - label) ** 2}
        for key, trust in {**h, "known": np.asarray(rate)[..., None]}.items():
            prior = np.where(match[..., None], trust, 1 - trust)
            prediction = c + study.method.trial.cue.update(r, prior) * (a - c)
            loss[key] = (prediction - label) ** 2
        row = compare(loss, novel, slice(None))
        if name in ("high", "low"):
            row["pass"] = row["gains"]["ignore"] >= 0.001 and row["novelVsIgnore"] >= 0
            if tempered:
                row["pass"] &= row["gains"]["peers"] >= 0.0005
        elif name == "random":
            row["pass"] = row["gains"]["ignore"] >= -0.0005
        else:
            row["first"] = first = compare(loss, novel, slice(4, 5))
            row["pass"] = first["gains"]["history"] >= 0.002 and first["gains"]["ignore"] >= -0.001
        if conditional:
            row["policyPass"] = row["pass"]
            if name in ("high", "low"):
                row["pass"] &= row["gains"]["half"] >= -0.0005
            if name in ("drop", "recovery"):
                row["pass"] &= row["first"]["gains"]["half"] >= 0.0005
        results[name] = row
    return {
        "run": 802 if conditional else (801 if tempered else 800),
        "newTargets": 0,
        "source": ref["seal"],
        "orders": 1024,
        "earlyTargets": 256,
        "scenarios": results,
        "advance": all(row["pass"] for row in results.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    bound.b.decoder.print_report(audit(*bound.read()))
