"""R2247–2248. Validate direct readers and freeze all forecasts before labels."""

import sys

import numpy as np
import rtm_carry_online_current_asymmetric as asym
import rtm_carry_online_current_explore_read as read
import torch

model = read.model
scalar = read.data.scalar
PATH = read.PATH.with_name("rtm-autoresearch-2248-explore-frozen.npz")
NAMES = (
    *read.NAMES[:-1],
    "arrivalMLPEnd",
    "asymArrivalMLP",
    "asymInternal",
    "scalar",
    "none",
)
LOCKS = (
    "b0845fab814e05182dcb65a3297c5f1a144e29726723f14185b09036f8bf9037",
    "3f2f8c47c3feef10948a72163c59d1d0c16f2e36e1105fa46c92dfb19e3a442d",
)


def strengths():
    assert model.sha(asym.PATH) == LOCKS[0] and model.sha(scalar.PATH) == LOCKS[1]
    with np.load(asym.PATH) as f, np.load(scalar.PATH) as g:
        assert str(f["source"]) == str(g["source"]) == scalar.LOCK
        assert tuple(f["names"]) == asym.NAMES and tuple(f["weights"]) == asym.LOCKS
        return f["strength"][
            [asym.NAMES.index(k) for k in ("arrivalMLP", "alignedInternal")]
        ], float(g["coefficient"])


def validate(raw, doc):
    use = doc["use"]
    assert raw.shape == (len(read.NAMES), int(use.sum()), 2) and np.isfinite(raw).all()
    index = 0
    for group, rows, w in zip(read.ARMS, read.pairs(doc), read.weights(), strict=True):
        for k in group:
            if k == "direct":
                z = model.write(rows.flatten(0, 1), torch.from_numpy(w[k]))
                prod = z[..., 0] * z[..., 1]
                d = prod[:, ::2] - prod[:, 1::2]
                ref = (d[:, 3] - d.mean(-1)).reshape(-1, 2)
                np.testing.assert_allclose(raw[index], ref.numpy(), rtol=0, atol=1e-10)
            if k == "mlp":
                v = read.base.data.fit.scores(None, rows, k, torch.from_numpy(w[k]))
                np.testing.assert_allclose(raw[index], v.numpy(), rtol=0, atol=1e-10)
            index += 1
    assert abs(raw[1]).max() < 1e-10
    d = raw[..., 0] - raw[..., 1]
    d[1] = 0
    same = doc["x"][use][:, 1, 6] == 0
    assert abs(d[:, same]).max() < 1e-10
    d[:, same] = 0
    s = np.zeros((len(d), *use.shape))
    s[:, use] = d
    return s


def predictions(doc, s, strength, constant):
    q, d = scalar.inputs(doc, "")
    original = np.clip(q + np.tanh(s[:8]) * d, 0, 1)
    sign = np.sign(s[[8, 5]])
    extra = [np.clip(q + sign[0] * d, 0, 1)]
    extra.extend(asym.apply(q, d, b, a) for b, a in zip(sign, strength, strict=True))
    extra.extend([np.clip(q + constant * d, 0, 1), doc["base"]])
    out = np.concatenate([original, np.stack(extra)])
    assert len(out) == len(NAMES)
    np.testing.assert_array_equal(out[1], q)
    idle = ~doc["use"]
    np.testing.assert_array_equal(
        out[:-1, idle], np.broadcast_to(q[idle], out[:-1, idle].shape)
    )
    return out


def prepare(lock):
    assert model.sha(read.PATH) == lock
    with np.load(read.PATH) as f:
        doc = read.load(str(f["source"]))
        assert tuple(f["weights"]) == read.LOCKS and tuple(f["names"]) == read.NAMES
        assert f["checks"].shape == (2, 6) and abs(f["checks"]).max() < 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        s = validate(f["raw"], doc)
    x = predictions(doc, s, *strengths())
    assert x.shape == (len(NAMES), 256, 9, 64) and np.isfinite(x).all()
    assert x.min() >= 0 and x.max() <= 1
    for arr in (*s, *x):
        assert (
            read.data.inputs.twin.prior.prefix.audit(arr, doc["steps"], doc["flips"])[1]
            < 1e-10
        )
    return {
        "names": np.array(NAMES),
        "source": np.array(lock),
        "calibration": np.array(LOCKS),
        "score": s[0],
        "forecast": x,
        **{k: doc[k] for k in ("choices", "start", "wrong", "flips", "use")},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    model.save(PATH, prepare(sys.argv[1]))
