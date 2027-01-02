"""R2908–2909. Freeze two post-verification attenuation rules on the same inputs."""

import json

import numpy as np
import rtm_carry_online_current_confirmed_frozen as primary
import torch

model = primary.model
SOURCE = primary.PATH.with_name("rtm-autoresearch-2907-shrink.json")
LOCK = "aa8039b9617300ed4507606dc37b376c38921d506d18500e69243011c7f09699"
PATH = primary.PATH.with_name("rtm-autoresearch-2909-attenuation.npz")
METHODS = ("0.8B", "gatedDirect", "relationOff")
CANDIDATES = ("common", "midpoint")
NAMES = tuple(k + suffix for k in CANDIDATES for suffix in ("", "-direct", "-off"))
SCHEDULES = primary.SCHEDULES


def rates():
    assert model.sha(SOURCE) == LOCK
    r = json.loads(SOURCE.read_text())["feasible"]
    a = np.array([r[k] for k in ("gated", "gatedDirect", "relationOff")])
    assert a[:, 0].max() <= 0.11 <= a[:, 1].min()
    return np.stack((np.full(3, 0.11), a.mean(1)))


def adjust(p, b, eligible, coeff):
    assert coeff.shape == (2, 3) and 0 <= coeff.min() <= coeff.max() <= 1
    pred = p[None] + coeff[:, :, None, None, None] * eligible * (b - p)[None]
    out = pred.reshape(6, *b.shape)
    np.testing.assert_array_equal(out[:, ~eligible], np.tile(p[:, ~eligible], (2, 1)))
    assert np.isfinite(out).all() and out.min() >= -1e-11 and out.max() <= 1 + 1e-11
    return out


def prepare(doc):
    d, j, _, _, live, _, _ = primary.evidence.load()
    h, p = np.indices((256, 9))
    coeff = rates()
    out = []
    checks = []
    for t, stop in enumerate(doc["stop"]):
        selected = j[h, p, stop]
        np.testing.assert_array_equal(selected, doc["choices"][t])
        wrong = ((d["flips"] >> selected) & 1).astype(bool)
        valid = live[h, p, stop] & wrong[..., None]
        assert not (valid & (np.arange(64) < d["steps"][h, stop, None] + 2)).any()
        raw = dict(zip(primary.NAMES, doc["forecast"][t], strict=True))
        np.testing.assert_array_equal(raw["none"], d["base"])
        y = adjust(np.stack([raw[k] for k in METHODS]), raw["none"], valid, coeff)
        count, err = primary.prior.prev.score.trial.prefix.audit(
            np.moveaxis(y, 0, -1), d["steps"], d["flips"]
        )
        assert count > 0 and err < 1e-10
        checks.append([count, err])
        out.append(y)
    return {
        "forecast": np.stack(out),
        "rates": coeff,
        "audit": np.array(checks),
        "names": np.array(NAMES),
        "source": np.array(LOCK),
        "primary": np.array(model.sha(primary.PATH)),
    }


def verify(doc):
    result = prepare(doc)
    with np.load(PATH) as f:
        assert set(f.files) == set(result)
        for k, v in result.items():
            np.testing.assert_array_equal(v, f[k])
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    with np.load(primary.PATH) as f:
        model.save(PATH, prepare(f))
