"""R1985. Isolate propagation of a verified delivery error to other stored reports."""

import hashlib

import numpy as np
import rtm_carry_delivery_stopping_bound as bound
import torch

study = bound.study
run = study.run
PATH = study.PATH.with_name("rtm-autoresearch-1985-propagation.npz")


def channels(prior):
    assert prior.shape == (256,) and prior.min() > 0
    # Move all mass at the sibling bit into the observed value. This keeps the
    # joint marginal of the other seven bits, including their dependencies.
    compatible = run.MASKS.T[:, None, :] == np.arange(2)[None, :, None]
    conditional = compatible * prior
    conditional /= conditional.sum(-1, keepdims=True)
    other = run.IDS[None, :] ^ (2 ** np.arange(8)[:, None])
    local = compatible * (prior + prior[other])[:, None, :]
    for q in (conditional, local):
        np.testing.assert_allclose(q.sum(-1), 1, atol=2e-14, rtol=0)
        assert not q[~compatible].any()
    return conditional, local


def forecasts(base, p, local, i, decisions):
    rank, slot = decisions[i, :, :1]
    joint = study.forecast(base, p, i, rank, slot)
    solo = study.forecast(base, local, i, rank, slot)
    np.testing.assert_array_equal(solo[1:], joint[1:])
    where = slot[0, run.IDS ^ base["original"][i]]
    when = rank[0, run.IDS ^ base["original"][i]]
    known = run.MASKS[run.IDS, where]
    before = np.arange(64) < base["steps"][i, when, None]
    for pred in (solo, joint):
        np.testing.assert_array_equal(pred[0][before], joint[1][before])
    return np.stack([joint[0], solo[0], joint[1]]), known


def prepare():
    assert study.tree.sha(study.PATH) == bound.LOCK
    doc, base, p = study.verify()
    with np.load(study.tree.PATH, allow_pickle=False) as f:
        values = f["tree"]
    prior = run.priors()[-1]
    joint, local = channels(prior)
    checks = run.integrate(values, base["steps"], joint.reshape(-1, 256)).reshape(
        p.shape
    )
    solo = run.integrate(values, base["steps"], local.reshape(-1, 256)).reshape(p.shape)
    loc = run.indices
    digest = hashlib.sha256()
    for i, steps in enumerate(base["steps"]):
        idx = loc(steps, base["offsets"][i], 0)
        for k, t in enumerate(steps):
            np.testing.assert_allclose(
                checks[k, :, idx[:, t:]], p[k, :, idx[:, t:]], rtol=0, atol=2e-12
            )
        output, flags = forecasts(base, p, solo, i, doc["decisions"])
        digest.update(output.astype("<f8", copy=False).tobytes())
        digest.update(flags.astype("u1", copy=False).tobytes())
    record = {
        "source": np.array(bound.LOCK),
        "forecasts": np.array(digest.hexdigest()),
        "decisions": doc["decisions"][:, :, 0],
        "joint": joint @ run.MASKS,
        "local": local @ run.MASKS,
    }
    return record, base, p, solo, doc["decisions"]


def verify():
    record, base, p, solo, decisions = prepare()
    with np.load(PATH, allow_pickle=False) as f:
        assert set(f.files) == set(record)
        for k, v in record.items():
            np.testing.assert_array_equal(f[k], v)
    return record, base, p, solo, decisions


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc, *_ = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(study.tree.sha(PATH), doc["forecasts"])
