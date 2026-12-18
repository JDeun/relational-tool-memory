"""R1861. Maximize active-cause information within a fixed expected tool loss."""

import numpy as np
import rtm_carry_probe_excursion_score as prev
import torch

study = prev.study
PATH = study.PATH.with_name("rtm-autoresearch-1861-allowance.npz")
LIMIT = 0.00025


def value(law):
    joint = law.sum(-2)
    p = joint.sum(-1)
    y = joint[..., 1] / p
    np.testing.assert_allclose(p.sum(-1), 1.0, atol=1e-12, rtol=0)
    return p.prod(-1) * (y[..., 1] - y[..., 0]) ** 2


def top(metric, eligible):
    best = np.where(eligible, metric, -np.inf).max(-1, keepdims=True)
    return eligible & (metric >= best - 1e-12)


def select(v, info):
    best = v.max(-1, keepdims=True)
    possible = (best - v) <= LIMIT
    near = top(v, top(info, possible))
    direct = top(v, np.ones_like(possible))
    return np.stack([m / m.sum(-1, keepdims=True) for m in (direct, near)])


def prepare():
    sha = prev.prior.b.decoder.sha256_file
    assert (
        sha(study.PATH) == prev.LOCK
        and sha(study.source.PATH) == study.study.raw.price.LOCK
    )
    with (
        np.load(study.source.PATH, allow_pickle=False) as f,
        np.load(study.PATH, allow_pickle=False) as fixed,
    ):
        law = f["replies"]
        v = value(study.study.rechannel(law, 0.05))
        info = fixed["info"][1]
        x = select(value(law), fixed["info"][0])
        np.testing.assert_array_equal(x[0], f["actions"][:, :, 6])
        actions = select(v, info)
        gap = v.max(-1) - (actions[1] * v).sum(-1)
        assert gap.min() >= -1e-12 and gap.max() <= LIMIT + 1e-12
        return {
            "actions": actions,
            "values": v,
            "gap": gap,
            "source": np.array(prev.LOCK),
            "steps": f["steps"],
        }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        with PATH.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(PATH, allow_pickle=False) as f:
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(
        prev.prior.b.decoder.sha256_file(PATH),
        doc["gap"].mean(),
        doc["gap"].max(),
        np.any(doc["actions"][0] != doc["actions"][1], axis=-1).sum(),
    )
