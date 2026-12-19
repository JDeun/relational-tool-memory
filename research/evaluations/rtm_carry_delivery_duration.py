"""R1965. Training labels from the expected duration of a single verification."""

import numpy as np
import rtm_carry_delivery_contrast_policy as model
import torch

data = model.data
run = data.run
labels = model.old.labels
PATH = data.PATH.with_name("rtm-autoresearch-1965-duration.npz")


def suffix(impact, idx, steps, slots):
    # Once queried, the same record stays verified through the end of the history.
    path = impact[:, idx]
    cumulative = path[:, :, ::-1].cumsum(2)[:, :, ::-1]
    j = steps[:, None]
    word = np.arange(idx.shape[0])
    assert (slots >= 0).all() and (slots <= np.arange(len(steps))[:, None]).all()
    first = path[slots, word, j]
    total = cumulative[slots, word, j]
    assert first.min() >= 0 and (total >= first).all()
    return first, total


def prepare():
    x, _, prob, _ = model.policy.batch()
    values, base, _ = data.training()
    m = base["predictions"][-1]
    p, impact = data.study.conditional(values, base["steps"], m)
    valid = impact >= 0
    np.testing.assert_allclose(
        ((m - p[:, 0]) * (p[:, 1] - m))[valid], impact[valid], rtol=0, atol=2e-12
    )
    pairs = []
    for i, steps in enumerate(base["steps"]):
        idx = run.indices(steps, base["offsets"][i], 0)
        _, slots = data.study.choose(impact[:, idx[:, steps]].transpose(2, 1, 0))
        pair = suffix(impact, idx, steps, slots[4:])
        np.testing.assert_allclose(
            pair[0][:-1], x[i, data.INDEX, 1, 5].numpy(), rtol=0, atol=1e-12
        )
        np.testing.assert_array_equal(
            prob[i].numpy(), run.priors()[-1, base["original"][i] ^ run.IDS]
        )
        pairs.append(pair)
    first, total = torch.from_numpy(np.stack(pairs, axis=1))
    hit = x[:, model.policy.INDEX, 1, 5] >= 0.01
    adv, baseline = labels.advantages(total, prob, hit)
    instant, now = labels.advantages(first, prob, hit)
    later, rest = labels.advantages(total - first, prob, hit)
    torch.testing.assert_close(adv, instant + later, atol=1e-12, rtol=0)
    torch.testing.assert_close(baseline, now + rest, atol=1e-12, rtol=0)
    old = model.old.targets()
    with np.load(labels.PATH, allow_pickle=False) as f:
        eligible = torch.from_numpy(f["eligible"])
    selected = adv * eligible
    assert selected.abs().sum() > 0
    mismatch = float(
        (selected.abs() * (old.sign() != selected.sign())).sum() / selected.abs().sum()
    )
    future = float((prob * rest).sum() / (prob * baseline).sum())
    return {
        "source": np.array(model.policy.LOCK),
        "previous": np.array(model.old.LOCK),
        "advantage": adv.numpy(),
        "instant": instant.numpy(),
        "later": later.numpy(),
        "eligible": eligible.numpy(),
        "baseline": (prob * baseline).sum(1).numpy(),
        "baselineInstant": (prob * now).sum(1).numpy(),
        "mismatch": np.array(mismatch),
        "laterShare": np.array(future),
        "predictionMet": np.array(future >= 0.5 and mismatch >= 0.1),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    data.save(PATH, doc)
    print(doc["laterShare"], doc["mismatch"], doc["predictionMet"])
