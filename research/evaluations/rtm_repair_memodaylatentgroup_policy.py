"""R9340. Discover partitions without institution labels or hidden targets."""

import numpy as np
import rtm_repair_memodaylatentgroup_data as m

POLICIES = ("pooled", "institution", "learned", "unanimous", "dot", "prior")


def choose(episodes, totals, probe):
    n = len(episodes)
    if (
        episodes.shape != (n, 32, 32)
        or totals.shape != (n, 2, 32)
        or probe.shape != (n, 6, 32)
        or not (np.count_nonzero(probe, axis=-1) == 8).all()
    ):
        raise ValueError("Invalid evidence or intervention budget")
    centered = episodes - episodes.mean(-1, keepdims=True)
    axis = np.linalg.svd(centered, full_matrices=False)[2][:, 0]
    group = (axis > 0) == (axis[:, :1] > 0)
    all_time, last = totals[:, 0, None, :], totals[:, 1, None, :]
    prior = np.where(all_time >= last, 1, -1)
    recent = np.where(last == 0, prior, np.sign(last))
    vote = (prior != recent) * probe * recent

    def grouped(marker):
        graph = marker[:, None, :] == marker[:, :, None]
        return vote @ graph, np.abs(vote) @ graph

    local, _ = grouped((np.arange(32) < 16)[None])
    shared, count = grouped(group)
    history = episodes.astype(np.int64)
    similarity = history.transpose(0, 2, 1) @ history
    choices = np.stack(
        [
            np.broadcast_to(vote.sum(-1, keepdims=True) > 0, probe.shape),
            local > 0,
            shared > 0,
            (shared == count) & (count >= 2),
            vote @ similarity > 0,
            np.zeros_like(probe, dtype=bool),
        ],
        axis=2,
    )
    picks = np.where(choices, recent[:, :, None], prior[:, :, None])
    observed = probe[:, :, None]
    return {
        "group": group,
        "sign": np.where(observed != 0, observed, picks).astype(np.int8),
    }


def report():
    bank = m.read(9338)
    return {
        "run": 9340,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9338, 9339)],
        "arms": POLICIES,
        "layout": "Same interventions for pooled, institutional, discovered group, conservative, uncentered matching and prior policies.",
    }, choose(bank["episodes"], bank["totals"], m.read(9339)["probe"])


if __name__ == "__main__":
    m.io.save(m.file(9340, "policy"), *report())
