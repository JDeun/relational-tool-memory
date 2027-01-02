"""R1698. Compare the reply reader with fixed fractions of the latest update."""

import numpy as np
import rtm_trust_cause_reply_score as prior
import torch

seal, last, fit = prior.seal, prior.last, prior.fit
LOCK = "53c7c5347310526eb641d048efc8f47081a6c2f277db044f8b1324a2e19e3f33"
PATH = seal.root / "rtm-autoresearch-1698-fractions.npz"
COEFS = (-1.0, -0.5, -0.25, -0.125, 0.0, 0.125)
NAMES = ("undo", "half", "quarter", "eighth", "unchanged", "addEighth")


def partition(d, move):
    reverse = last.direction(d) * last.direction(move) < 0
    over = abs(move) > abs(d)
    return np.array([(reverse & ~over).sum(), (reverse & over).sum()])


def forecasts(off, delta):
    a, c, r = last.factor(off)
    factors = last.study.transfer.factors
    cond = factors.ratio(off[..., 1], off.sum(-1))
    prob = off[..., 1].sum(-1)
    slope = a * (cond[:, 1] - cond[:, 2])
    result = []
    for k in COEFS:
        new = np.clip(c + k * delta, 0, 1)
        direct = prob + slope * (new - c)
        np.testing.assert_allclose(
            direct, (factors.combine(a, new, r) * cond).sum(-1), rtol=0, atol=1e-10
        )
        result.append(direct.clip(0, 1))
    return np.stack(result)


def prepare():
    assert seal.sha(fit.PATH) == LOCK and seal.sha(last.PATH) == fit.data.HELD
    with (
        np.load(fit.PATH, allow_pickle=False) as f,
        np.load(last.PATH, allow_pickle=False) as g,
    ):
        assert str(f["source"]) == str(g["source"]) and tuple(f["names"]) == fit.ARMS
        z = f["joint"]
        d = g["delta"]
        c = last.factor(z[-1])[1]
        counts = np.stack([partition(d, last.factor(v)[1] - c) for v in z])
        p = forecasts(z[-1], d)
        np.testing.assert_allclose(
            p[0], g["tool"][list(g["names"]).index("remove")], rtol=0, atol=1e-10
        )
        np.testing.assert_array_equal(p[4], z[-1, ..., 1].sum(-1))
        return {
            "source": f["source"],
            "reply": np.array(LOCK),
            "names": np.array(NAMES),
            "coefficients": np.array(COEFS),
            "arms": f["names"],
            "reverseCounts": counts,
            "tool": p.reshape(6, 8, 32, 64),
        }


def save(doc, path):
    if not path.exists():
        with path.open("xb") as f:
            np.savez_compressed(f, **doc)
    with np.load(path, allow_pickle=False) as f:
        assert set(doc) == set(f.files)
        for k, v in doc.items():
            np.testing.assert_array_equal(f[k], v)
    print(seal.sha(path), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    save(doc, PATH)
    print(doc["arms"], doc["reverseCounts"])
