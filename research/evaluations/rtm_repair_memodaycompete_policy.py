"""R9345. Select an explanation using observed inconsistencies and no world labels."""

import numpy as np
import rtm_repair_memodaycompete_data as m
from rtm_repair_memodaylatentgroup_policy import POLICIES, choose


def phases(live):
    probe = live["probe"]
    damaged = probe.copy()
    i = np.arange(len(probe))
    damaged[i, :, live["order"][i, live["damage"]]] *= -1
    return np.stack((probe, damaged, probe), axis=1)


def select(episodes, totals, probe):
    existing = choose(episodes, totals, probe)
    picks = existing["sign"]
    recent = np.sign(totals[:, 1])[:, None]
    # Confirmed positions in picks are already overwritten, so reconstruct the prior.
    prior = np.where(totals[:, 0] >= totals[:, 1], 1, -1)[:, None]
    votes = (recent != prior) * recent * probe

    def evidence(split):
        a = (votes * split[:, None]).sum(-1)
        return np.abs(a) + np.abs(votes.sum(-1) - a)

    prefer = evidence(existing["group"]) > evidence((np.arange(32) < 16)[None])
    decision = np.where(prefer[..., None], picks[:, :, 2], picks[:, :, 1])
    return (
        existing["group"],
        prefer,
        np.concatenate((picks, decision[:, :, None]), axis=2),
    )


def report():
    bank = m.read(9343)
    applied = [
        select(bank["episodes"], bank["totals"], p)
        for p in phases(m.read(9344)).swapaxes(0, 1)
    ]
    groups, pref, sign = map(np.stack, zip(*applied, strict=True))
    if not np.all(groups == groups[0]):
        raise ValueError("Inconsistent partition")
    return {
        "run": 9345,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9343, 9344)],
        "arms": (*POLICIES, "compete"),
        "layout": "History, phase, world, policy and address. Prefer indicates strictly fewer contradictory responses for the learned partition.",
    }, {"group": groups[0], "prefer": pref.swapaxes(0, 1), "sign": sign.swapaxes(0, 1)}


if __name__ == "__main__":
    m.io.save(m.file(9345, "policy"), *report())
