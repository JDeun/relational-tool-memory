"""R808. Separate the value of partition membership and knowing its orientation."""

from itertools import product

import numpy as np
import rtm_notice_partition_trial as test
import torch

policy, b, trial = test.partition, test.b, test.trial
ROOT = policy.ROOT
STATES = np.array(list(product([0.15, 0.85], repeat=4)))


def data(version):
    run = policy.run if version == 803 else test
    arc = b.fresh.read(ROOT / f"rtm-autoresearch-{version}-notice-evidence.json.gz")
    with run.fresh_domains():
        run.verify(arc, b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS))
        base = arc["sealed"]["data"]
        labels = []
        for v in run.study.RUNS:
            trial.select_fixture(v)
            for s in base["groups"][str(v)]:
                meta = s["meta"]
                packets = arc["outcomes"][meta["name"]]
                labels.append(
                    [
                        trial.verified_outcome(meta, row, p, arc["seal"], s["split"])
                        for row, p in zip(s["rows"], packets, strict=True)
                    ]
                )
    return run, np.asarray(base["traces"]), np.asarray(labels), np.asarray(base["novel"]), arc["seal"]


def estimate(early, final, truth):
    rates = STATES.T
    restricted = (STATES > 0.5).sum(1) == 2
    pairs = np.all((truth[:, None, :] > 0.5) == (STATES > 0.5), axis=2)
    pairs |= np.all((truth[:, None, :] > 0.5) != (STATES > 0.5), axis=2)
    assert np.all(pairs.sum(1) == 2) and np.all(restricted[pairs.nonzero()[1]])
    masks = {"independent": np.ones(len(STATES)), "balanced": restricted, "paired": pairs}
    result = {k: np.empty_like(early) for k in masks}
    prior = np.ones((len(early), 16)) / 16
    for j in range(early.shape[1]):
        for focal in range(4):
            w = prior[:, None, :].copy()
            for p in range(4):
                if p != focal:
                    u = early[:, j, p, :, None]
                    w = w * (u * rates[p] + (1 - u) * (1 - rates[p]))
            for k, mask in masks.items():
                weighted = w * np.broadcast_to(mask, prior.shape)[:, None, :]
                result[k][:, j, focal] = (weighted * rates[focal]).sum(-1) / weighted.sum(-1)
        u = final[:, j, :, None]
        prior *= np.prod(u * rates + (1 - u) * (1 - rates), axis=1)
        prior /= prior.sum(axis=1, keepdims=True)
    return result


def audit(run, traces, y, novel, seal):
    order, swap, u, _, rates = run.assignments()
    truth = np.broadcast_to(rates["mixed"], order.shape)
    assert np.all(truth == truth[:, :1])
    match = (u < truth) ^ swap
    panel = traces[order, swap.astype(int)]
    a, c, d, r = np.moveaxis(panel[..., :8, :], -1, 0)
    last = panel[..., -1, 3]
    beliefs = estimate(np.where(match[..., None], r, 1 - r), np.where(match, last, 1 - last), truth[:, 0])
    loss = {"ignore": (d - y[order, :8]) ** 2}
    for k, h in {**beliefs, "oriented": truth[..., None]}.items():
        s = np.where(match[..., None], h, 1 - h)
        pred = c + run.study.method.trial.cue.update(r, s) * (a - c)
        loss[k] = (pred - y[order, :8]) ** 2
    gain = {k: float((loss["independent"] - v).mean()) for k, v in loss.items()}
    unseen = {k: float((loss["independent"] - v)[novel[order]].mean()) for k, v in loss.items()}
    return {
        "source": seal,
        "brier": {k: float(v.mean()) for k, v in loss.items()},
        "gain": gain,
        "novelGain": unseen,
        "directionBelowThreshold": gain["oriented"] < 0.0005,
        "passes": {k: gain[k] >= 0.0005 and unseen[k] >= 0 for k in ("balanced", "paired")},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    table = {str(k): audit(*data(k)) for k in (803, 806)}
    b.decoder.print_report(
        {
            "run": 808,
            "newTargets": 0,
            "data": table,
            "advance": {k: all(row["passes"][k] for row in table.values()) for k in ("balanced", "paired")},
        }
    )
