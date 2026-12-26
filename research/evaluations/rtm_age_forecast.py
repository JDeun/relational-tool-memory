"""R1035–1036. Prepare predictions without decoding either panel's target outcomes."""

import sys

import numpy as np
import rtm_age_filter as age
import rtm_record_trajectory as trajectory
import torch

prior, b, digest = trajectory.prior, trajectory.b, trajectory.digest
audit, study, root = prior.audit, prior.study, prior.root
plan = study.plan
trial = study.data.trial
PATH = root / "rtm-autoresearch-1036-forecasts.json.gz"


def learn():
    _, phase, key = prior.teacher.pairing()
    active = np.isin(phase[0], [1, 2])
    np.testing.assert_array_equal(active[0], active[1])
    assert not phase[1].any() and active.any(-1).all()
    active = active[0].reshape(32, 64)
    length = active.sum(-1)
    start = active.argmax(-1)
    steps = np.arange(64)
    np.testing.assert_array_equal(
        active, (steps >= start[:, None]) & (steps < (start + length)[:, None])
    )
    assert min(start) > 0 and max(start + length) < 64
    return age.schedule(start, length, 32), key


def batch(weights, entry, index, n, h):
    result = []
    for j, (initial, rows, ledger) in enumerate(
        plan.select.initial_states(weights, entry, index, [True] * (16 * n), n)
    ):
        if not entry["matched"][j]:
            continue
        model = plan.select.state(initial)
        assert len(ledger) == 8 and len(rows) == 64
        first = (model.fixed + model.waiting).numpy()
        other = model.entry.sum(0)[0].numpy()
        items = [
            (obs.numpy(), base.numpy(), point, witness)
            for obs, base, point, witness in rows
        ]
        result.append(age.filter_age(first, other, items, ledger, model.error, h))
    assert len(result) == 8 * n
    return np.stack(result)


def prepare():
    h, training = learn()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    original, base = prior.cal.task.load()
    assert training == base["trainSource"]
    entries, key = trial.load()
    assert key == base["evaluation"]
    blocks = []
    for i, v in enumerate(trial.versions):
        with trial.rep.active(v):
            part = batch(weights, entries[str(v)], i % 4, 1, h)
        blocks.append(part)
        print(v, file=sys.stderr, flush=True)
    matched = (
        np.stack(blocks)
        .reshape(2, 2, 4, 8, 4, 64, 4, 2)
        .transpose(0, 2, 3, 1, 4, 5, 6, 7)
    )
    raw = b.fresh.read(audit.inputs.PATH)
    assert digest(raw) == audit.observations
    blocks = []
    for i, v in enumerate(audit.versions):
        with audit.transfer.active(v):
            blocks.append(batch(weights, raw["entries"][str(v)], i + 4, 2, h))
        print(v, file=sys.stderr, flush=True)
    mixed = np.stack(blocks).reshape(4, 2, 8, 4, 64, 4, 2)
    reference = b.fresh.read(trajectory.inputs.PATH)
    assert digest(reference) == trajectory.STATES
    dev = 2 * np.array(original["held"]["x"]).reshape(2, 4, 8, 2, 64, 2, 4, 2)
    errors = {}
    for name, z, ref in (
        ("pairs", matched, dev),
        ("mixed", mixed, np.asarray(reference["states"])),
    ):
        errors[name] = float(abs(z[..., 0, :, :, :] - ref[..., 1, :, :]).max())
        assert errors[name] < 1e-10, errors
        assert z.min() >= 0
        np.testing.assert_allclose(z.sum((-2, -1)), 1, rtol=0, atol=1e-11)
    return {
        "run": 1036,
        "training": training,
        "pairedSource": key,
        "mixedSource": audit.observations,
        "modes": list(age.MODES),
        "rates": h.tolist(),
        "errors": errors,
        "rules": len(weights.prior),
        "pairs": matched.tolist(),
        "mixed": mixed.tolist(),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc), doc["errors"], doc["rules"])
