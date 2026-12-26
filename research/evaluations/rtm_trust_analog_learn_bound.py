"""R1835. Exact hindsight value of trusting, skipping and verifying."""

import json

import numpy as np
import rtm_trust_analog_learn_score as grade
import torch

mem, score = grade.mem, grade.score
LOCK = "bb144e94f5b8f2fb312693249564e8885bb7aef037b46f7adba4c5969bb5127f"
REF = "7f2016f2e1b7be9de49d086681d5c50fa95ce148e0c53cfce81833d4a0c5038d"


def bound(m, u, e, target, before, after):
    w = np.array([1 - e, e])[:, None]
    residual = target - m
    d = (w * u**2).sum(0)
    g = (w * u * residual).sum(0)
    ideal = np.divide(g, d, out=np.ones_like(g), where=d > 0)

    def loss(h):
        return (1 - e) * (residual - h * u[0]) ** 2 + e * (residual - h * u[1]) ** 2

    def project(*values):
        h = np.clip(
            ideal,
            np.minimum(1, np.minimum.reduce(values)),
            np.maximum(1, np.maximum.reduce(values)),
        )
        gain = loss(1) - loss(h)
        check = (h - 1) * (2 * g - (h + 1) * d)
        np.testing.assert_allclose(gain, check, rtol=0, atol=1e-14)
        assert gain.min() >= -1e-14
        for v in values:
            assert (loss(v) - loss(h)).min() >= -1e-14
        return gain

    p, q, joint = project(before), project(after), project(before, after)
    # In one dimension, the two intervals containing unit strength have a connected union.
    np.testing.assert_allclose(joint, np.maximum(p, q), rtol=0, atol=1e-14)
    extra = joint - p
    np.testing.assert_allclose(extra, np.maximum(0, q - p), rtol=0, atol=1e-14)
    return {
        "before": p,
        "after": q,
        "joint": joint,
        "extra": extra,
        "rawBefore": loss(1) - loss(before),
        "rawAfter": loss(1) - loss(after),
    }


def evaluate():
    path = mem.data.root / "rtm-autoresearch-1834-learn.json"
    assert (
        mem.data.seal.sha(path) == REF and mem.data.seal.sha(grade.learn.PATH) == LOCK
    )
    ref = json.loads(path.read_text())["panels"]
    rows, _ = mem.inputs()
    panels = {k: {} for k in ref}
    with np.load(grade.learn.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == grade.learn.ARMS
        for key, _, _, y, valid, _ in grade.grade.prior.pools():
            scores = f[key]
            for e in mem.proj.RATES:
                m, u, _, cap = mem.proj.components(*rows[key], e)
                for arm, z in zip(grade.learn.ARMS, scores, strict=True):
                    h = grade.post.policy.strengths(z, cap)
                    terms = bound(m.ravel(), u.reshape(2, -1), e, y.ravel(), *h)
                    for tag, pi in (
                        ("mixture", 0.5),
                        ("clean", 1.0),
                        ("corrupted", 0.0),
                    ):
                        vals = {k: score.aggregate(v, pi) for k, v in terms.items()}
                        for j, phase in enumerate(("usual", "shifted")):
                            name = key + "_" + phase
                            panel = (
                                panels[tag].setdefault(name, {}).setdefault(str(e), {})
                            )
                            active = np.arange(256) // 128 == j
                            for mode, mask in (
                                ("matched", valid),
                                ("mismatch", ~valid),
                            ):
                                take = active & mask
                                assert take.sum() == 64
                                r = ref[tag][name][str(e)][mode]
                                row = {
                                    k: float(v[take].mean()) for k, v in vals.items()
                                }
                                for s in ("before", "after"):
                                    gain = (
                                        r["weight"]["brier"]
                                        - r["new_" + arm + "_" + s]["brier"]
                                    )
                                    assert abs(row["raw" + s.title()] - gain) < 1e-12
                                panel.setdefault(mode, {})[arm] = row
    return {
        "run": 1835,
        "source": LOCK,
        "reference": REF,
        "oracle": True,
        "panels": panels,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(evaluate(), sort_keys=True, indent=2, allow_nan=False))
