"""R1206. Learn opportunity costs without accessing any extra inspection reply."""

import numpy as np
import rtm_age_inputs as data
import rtm_recovery_verification as old
import rtm_trust_policy as policy
import torch

base, b, digest = data.source, data.b, data.digest
PATH = base.root / "rtm-autoresearch-1206-prices.json.gz"


def paths(weights, entry, i, n):
    for j, (initial, rows, ledger) in enumerate(
        base.plan.select.initial_states(weights, entry, i, [True] * (16 * n), n)
    ):
        if not entry["matched"][j]:
            continue
        model = base.plan.select.state(initial)
        first = (model.fixed + model.waiting).numpy()
        prior = model.entry.sum(0)[0].numpy()
        items = [
            (a.numpy(), c.numpy(), point, witness) for a, c, point, witness in rows
        ]
        assert len(ledger) == 8
        yield j, (first, prior, items, model.error), ledger


def train(extra=None, additional=()):
    run = base.plan.run
    archive, key = run.published()
    _, phase, training = base.prior.teacher.pairing()
    assert key == training
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    samples = []
    for i, v in enumerate(run.versions):
        h = data.schedule(phase, i % 4)[3]
        with run.twins.active(v):
            for _, args, schedule in paths(weights, archive["entries"][str(v)], i, 2):
                _, _, scores = policy.trace(
                    *args, h, set(schedule), None, "none", None, extra=extra
                )
                samples.append(scores)
    assert len(samples) == 128
    fitted = {}
    for k in policy.SCORES + additional:
        table = np.array([[row[k] for row in path] for path in samples])
        assert table.shape == (128, 32)
        fitted[k] = old.prices(table).tolist()
    return {"run": 1206, "training": training, "prices": fitted, "scores": samples}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = train()
    b.fresh.write(PATH, doc)
    print(digest(doc))
