"""R3269–3270. Reconstruct only the post-reply portion of seven signed trials."""

import json
import sys

import numpy as np
import rtm_carry_online_budget_history as history
import torch

fit = history.fit
sha = fit.seal.sha
root = history.root
a = history.a
primary = history.primary
POLICIES = fit.POLICIES
SOURCE = root / "rtm-autoresearch-3268-history.json"
PATH = root / "rtm-autoresearch-3270-replies.npz"
RUNS = (2397, 2465, 2550, 2654, 2739, 3086, 3246)
PHASES = ("all", "change", "fault", "matchedReturn", "novel", "returnedFault")
TAGS = tuple(
    f"{env}/{schedule}/{phase}"
    for schedule in primary.SCHEDULES
    for env in primary.gate.prior.ENVS
    for phase in PHASES
)


def batches():
    assert (
        sha(SOURCE)
        == "bda1a7924bca199783911dd99284887863ef48d2c607a6cb12d1bc67ebd18530"
    )
    prior = json.loads(SOURCE.read_text())
    assert prior["reference"] == sha(history.reference)
    z, _, _ = fit.trial.bounded.inputs(
        json.loads(history.reference.read_text())["input"]
    )
    for i, (n, batch) in enumerate(a.trial.study.batches()):
        doc, steps, flips, _, _, one, y, masks = batch
        yield n, z[i], steps, flips, one, doc["pairs"][:, :, :, 5], y, masks

    assert (
        sha(fit.trial.RESULT)
        == "3368437e50ccd786b0b1c82aa2ad10d4770e699957f5c13b53c4a7ca0d0f7e12"
    )
    items, key, doc = fit.seal.load()
    report = json.loads(fit.trial.RESULT.read_text())
    assert key == report["seal"]
    raw = []
    for item in items:
        path = fit.seal.target(item["version"])
        assert sha(path) == report["sources"][str(item["version"])]
        raw.append(primary.decode(item, primary.panel.b.fresh.read(path), key))
    y, phase = [np.concatenate(x) for x in zip(*raw, strict=True)]
    with np.load(fit.seal.data.PATH) as f:
        yield (
            3246,
            doc["scores"],
            f["steps"],
            f["flips"],
            doc["one"],
            doc["pairs"][:, :, :, 5],
            y,
            primary.masks(y, phase, items),
        )


def group(n, z, steps, flips, one, two, y, masks):
    assert one.shape == two.shape == (2, 256, 9, 64)
    assert y.shape == (256, 64) and np.isin(y, (0, 1)).all()
    assert (np.diff(steps, axis=1) > 0).all()
    arrival = steps[:, 5] + 2
    assert arrival.max() < 64
    live = np.arange(64) >= arrival[:, None]
    assert not np.where(live[:, None, :], 0, two - one).any()
    prob = np.stack([fit.allocation(z[:, t]) for t in range(2)])
    assert prob.shape == (2, 4, 256, 9)
    # The only label about delivered records is the verified sixth bit.
    return {
        "first": np.where(live[:, None, :], one, 0.0),
        "second": np.where(live[:, None, :], two, 0.0),
        "weight": prob,
        "arrival": arrival,
        "nextStep": steps[:, 6],
        "corrected": (flips >> 5) & 1,
        "targets": y.astype(bool),
        "masks": np.stack([masks[k] for k in PHASES]).astype(bool),
    }


def build():
    groups = []
    for n, batch in zip(RUNS, batches(), strict=True):
        assert n == batch[0]
        groups.append(group(*batch))
        print(n, file=sys.stderr, flush=True)
    out = {k: np.stack([g[k] for g in groups]) for k in groups[0]}
    assert out["masks"][:, 0].all()
    return dict(
        **out,
        runs=np.array(RUNS),
        policies=np.array(POLICIES),
        phases=np.array(PHASES),
        sources=np.array([sha(SOURCE), sha(fit.trial.RESULT)]),
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = build()
    with open(sys.argv[1], "xb") as f:
        np.savez_compressed(f, **data)
