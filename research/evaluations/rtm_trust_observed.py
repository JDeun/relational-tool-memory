"""R1238. Freeze observation-only status preferences without reading later targets."""

import numpy as np
import rtm_trust_status_score as facts
import torch

b, score, plan = facts.b, facts.score, facts.plan
study = facts.status
PATH = score.root / "rtm-autoresearch-1238-states.json.gz"


def choices(p):
    assert p.shape == (128, 3, 4)
    np.testing.assert_allclose(p.sum(2), 1, rtol=0, atol=1e-10)
    mapping = facts.GROUPS["stage"]
    groups = p @ np.eye(3)[mapping]
    result = {
        "mode": np.eye(4)[p.argmax(-1)],
        "stage": np.eye(3)[groups.argmax(-1)][..., mapping],
        "tied": (p == p.max(-1, keepdims=True)).astype(float),
        "sharpen": p,
        "soften": -p,
    }
    for i in range(4):
        result[f"only_{i}"] = np.broadcast_to(np.eye(4)[i], p.shape)
    return result


def correct(mass, weights):
    assert weights.shape == mass.shape[:2] + (4,)
    q = np.einsum("ijtklm,ijk->ijtlm", mass, np.exp(1.6 * weights))
    return q / q.sum((-1, -2), keepdims=True)


def original():
    doc = b.fresh.read(study.PATH)
    assert study.digest(doc) == facts.LOCK
    old, _ = study.study.inputs()
    z = np.array([row["active"]["joint"] for row in old["paths"]])
    mass = np.array(doc["data"])
    np.testing.assert_allclose(
        correct(mass, np.zeros((128, 3, 4))).reshape(128, 48, 4, 2),
        z[:, 16:],
        atol=1e-10,
        rtol=0,
    )
    return old, z, mass


def prepare():
    old, z, mass = original()
    cuts = np.array(study.CUTS) - 1
    p = z[:, cuts].sum(3)
    result = {}
    for name, w in choices(p).items():
        v = z.copy()
        v[:, 16:] = correct(mass, w).reshape(128, 48, 4, 2)
        for i, t in enumerate(old["firstDifference"]["active"]):
            np.testing.assert_allclose(
                v[2 * i, :t], v[2 * i + 1, :t], rtol=0, atol=1e-12
            )
            np.testing.assert_allclose(
                w[2 * i, cuts < t], w[2 * i + 1, cuts < t], rtol=0, atol=1e-12
            )
        result[name] = {"weights": w.tolist(), "joint": v.tolist()}
    return {"run": 1238, "source": facts.LOCK, "forecasts": result}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(study.digest(doc))
