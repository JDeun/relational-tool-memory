"""R996. Bound trust reductions by the direction and magnitude of three model proposals."""

import numpy as np
import rtm_constrained_imitation_score as prior
import torch

task = prior.task.task
b, trial, root = task.b, task.trial, task.ROOT
PATH = root / "rtm-autoresearch-996-predictions.json.gz"
MASS = "de19cfe9e35d9bc0c4695e0c4292726477b60ecae86f86b86d1865e35ba10180"


def reduce(p, off, pred):
    assert pred.shape == (3, *p.shape)
    gap = off - p
    direction = np.sign(gap)
    amount = np.clip((pred - p) * direction, 0, np.abs(gap))
    proposals = p + direction * np.sort(amount, axis=0)
    np.testing.assert_array_equal(
        proposals[:, gap == 0],
        np.broadcast_to(p[gap == 0], proposals[:, gap == 0].shape),
    )
    assert np.all(proposals >= np.minimum(p, off) - 1e-12)
    assert np.all(proposals <= np.maximum(p, off) + 1e-12)
    return np.clip(proposals, 0, 1)


def build():
    doc = b.fresh.read(prior.task.PATH)
    assert trial.digest(doc) == prior.DIGEST
    source = b.fresh.read(root / "rtm-autoresearch-909-inputs.json.gz")
    assert trial.digest(source) == MASS
    data = b.fresh.read(root / "rtm-autoresearch-911-inputs.json.gz")
    assert trial.digest(data) == task.direct.DIGEST
    x = np.array([r["x"] for r in data["sets"][4:]]).reshape(3, 128, 64, 3, 2)
    mass = np.array([r["mass"] for r in source["sets"]]).reshape(3, 128, 64, 2, 3, 2)
    off = mass[..., 0, :, 1].sum(-1)
    base = x[..., 1].sum(-1)
    q = x.sum(-1)
    outputs = {"removed": base, "excluded": off, "half": (base + off) / 2}
    for k, v in (
        ("rule", q[..., 1]),
        ("fault", q[..., 2]),
        ("either", q[..., 1:].sum(-1)),
    ):
        outputs[k] = base + v * (off - base)
    for k in ("internal", "residual", "imitation"):
        pred = np.array(
            [doc["models"][m]["predictions"][k] for m in task.engine.full.score.MODELS]
        )
        low, mid, high = reduce(base, off, pred)
        outputs[k] = low
        if k == "residual":
            outputs["median"] = mid
            outputs["largest"] = high
    for p in outputs.values():
        assert 0 <= p.min() <= p.max() <= 1
    return {
        "run": 996,
        "source": prior.DIGEST,
        "mass": MASS,
        "predictions": {k: v.tolist() for k, v in outputs.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = build()
    b.fresh.write(PATH, doc)
    print(trial.digest(doc))
