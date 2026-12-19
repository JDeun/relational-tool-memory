"""R1010. Separate recovered rules from never-changed rules without using phase labels."""

import numpy as np
import rtm_record_pair_direct as direct
import torch

data = direct.data
trial, b, plan, root = data.trial, data.b, data.plan, data.root
PATH = root / "rtm-autoresearch-1010-inputs.json.gz"


def lane(initial, rows, ledger):
    model = plan.select.state(initial)
    untouched = model.fixed.clone()
    outputs = []
    drift = 0.0
    for t, row in enumerate(rows):
        obs, base, point, reported = row
        reply = ledger.get(t)
        expected = 3 * (32 / 31) ** t * model.waiting
        drift = max(drift, float((untouched - expected).abs().max()))
        # All stable paths share the same observation and confirmation likelihood.
        restored = model.fixed - expected
        assert restored.min() >= -1e-12
        recovered = restored.clamp_min(0) @ obs
        if reply is None:
            likelihood = 1.0
        else:
            likelihood = model.error if reply != reported else 1 - model.error
        original = plan.credit.factor(model, obs, base, point, reported, reply)
        untouched = untouched * obs.sum(1) * likelihood / model.normalizer
        returned = (recovered * likelihood / model.normalizer).reshape(8, 2).sum(0)
        remaining = original[0] - returned
        assert remaining.min() >= -1e-12
        outputs.append(
            torch.stack([remaining.clamp_min(0), original[1], original[2], returned])
        )
    assert drift < 1e-10
    return torch.stack(outputs).numpy(), drift


def batch(weights, entry, i, n):
    halves = [
        plan.select.initial_states(weights, entry, i, [flag] * (16 * n), n)
        for flag in (False, True)
    ]
    values = [[] for _ in range(n)]
    err = 0.0
    for j, (left, right) in enumerate(zip(*halves, strict=True)):
        if not entry["matched"][j]:
            continue
        assert left[2] == right[2] and len(left[2]) == 8
        x, e1 = lane(*left)
        z, e2 = lane(*right)
        values[j // 16].append(np.stack([x, z], axis=1))
        err = max(err, e1, e2)
    assert all(len(v) == 8 for v in values)
    return values, err


def collapse(x):
    src = x.copy()
    src[..., 0, :] += src[..., 3, :]
    return data.encode(src[..., :3, :])


def encode(x, ref):
    assert x.shape[-3:] == (2, 4, 2) and x.min() >= 0
    np.testing.assert_allclose(x.sum((-1, -2)), 1, atol=1e-10, rtol=0)
    diff = float(np.max(abs(collapse(x) - np.asarray(ref)))) * 4
    assert diff < 1e-10
    return (x.reshape(*x.shape[:-3], 16) / 2).tolist(), diff


def prepare():
    previous = direct.read()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    run = plan.run
    doc, key = run.published()
    assert key == previous["trainSource"]
    train = [[], []]
    drift = 0.0
    for i, v in enumerate(run.versions):
        with run.twins.active(v):
            rows, e = batch(weights, doc["entries"][str(v)], i, 2)
        for chunk, target in zip(rows, train, strict=True):
            target.extend(chunk)
        drift = max(drift, e)
        print(v, drift, flush=True)
    x = np.concatenate(train)
    np.testing.assert_array_equal(x[64:96], x[96:])
    x1, e1 = encode(x, previous["train"]["x"])
    entries, dev = trial.load()
    assert dev == previous["evaluation"]
    held = []
    for i, v in enumerate(trial.versions):
        with trial.rep.active(v):
            rows, e = batch(weights, entries[str(v)], i % 4, 1)
        held.append(np.asarray(rows[0]))
        drift = max(drift, e)
        print(v, drift, flush=True)
    for i, v in enumerate(trial.versions):
        if i % 8 >= 4:
            continue
        left, right = entries[str(v)], entries[str(v + 4)]
        for j, g in enumerate(np.flatnonzero(left["matched"])):
            cut = int(plan.paths.divergence(left["cells"][g], right["cells"][g]).min())
            np.testing.assert_array_equal(held[i][j, :cut], held[i + 4][j, :cut])
    x = (
        np.asarray(held)
        .reshape(2, 2, 4, 8, 64, 2, 4, 2)
        .transpose(0, 2, 3, 1, 4, 5, 6, 7)
    )
    x2, e2 = encode(x, previous["held"]["x"])
    return {
        "run": 1010,
        "source": direct.DIGEST,
        "drift": drift,
        "trainError": e1,
        "heldError": e2,
        "train": {"x": x1, "y": previous["train"]["y"]},
        "held": {"x": x2},
        "order": previous["order"],
        "bridges": previous["bridges"],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(data.digest(doc), doc["drift"], doc["trainError"], doc["heldError"])
