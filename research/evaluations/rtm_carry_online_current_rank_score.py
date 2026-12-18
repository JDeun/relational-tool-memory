"""R2407–2408. Compare record choices at identical observation and review times."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_rank_fit as train
import torch

previous = train.previous
test = previous.test
data = train.data
model = train.model
TRAIN = "2cc1bb2572cf875584fcf2e613dfa2910c8923042d8c053de7fcc7275854e646"
REF = "0134d5ad28b11c72f65a40b37b6a8361b3a1ce7f8290a7d9eed59b3086427282"


def validate(lock, flips):
    assert model.sha(train.PATH) == lock
    live, _, e = train.load(TRAIN, True)
    assert model.sha(test.PATHS["0.8B"]) == test.LOCKS[0]
    with np.load(train.PATH) as f, np.load(test.PATHS["0.8B"]) as ref:
        assert str(f["train"]) == TRAIN and str(f["input"]) == previous.LOCK
        assert tuple(f["names"]) == train.READ
        np.testing.assert_array_equal(f["ordinary"], [6, 0])
        np.testing.assert_array_equal(f["order"], model.order().numpy())
        np.testing.assert_array_equal(f["h"], ref["mixed"])
        assert f["scale"] == ref["scale"]
        assert f["checks"].shape == (2, 6) and abs(f["checks"]).max() < 1e-8
        for k in train.FIT:
            assert f[k].shape == ((127,) if k == "mlp" else (2, 8, 8))
            assert f[k + "_loss"].shape == (256,)
            assert np.isfinite(f[k]).all() and np.isfinite(f[k + "_loss"]).all()
        s = f["scores"]
        assert s.shape == (len(train.READ), 384, 9, 10) and np.isfinite(s).all()
        data.audit(np.moveaxis(s, 0, -1), flips)
        raw = dict(zip(train.READ, s, strict=True))
        assert np.count_nonzero(raw["relationOff"]) == 0
        x, y = live.numpy()[..., 0, :], live.numpy()[..., 1, :]
        a, b = f["direct"]
        v = (x @ a) * (y @ b)
        d = v[..., ::2] - v[..., 1::2]
        other = {"direct": d[..., 3] - d.mean(-1)}
        other["mlp"] = (
            model.read(None, live.reshape(-1, 2, 8), torch.from_numpy(f["mlp"]), "mlp")
            .numpy()
            .reshape(e.shape)
        )
        for k, w in (("mixed", "mixed"), ("linearized", "internal")):
            a, b = f[w]
            matrix = a @ f["h"][3] @ b.T / f["scale"]
            np.testing.assert_allclose(matrix, f[k + "_matrix"], atol=1e-10, rtol=0)
            other[k] = ((x @ matrix) * y).sum(-1)
        for k, v in other.items():
            np.testing.assert_allclose(raw[k], v, rtol=0, atol=1e-10)
    return raw, e


def expand(packed, stop):
    out = np.zeros((*stop.shape, 4))
    for t in range(4):
        mask = stop == t
        out[mask, : t + 1] = packed[mask][:, data.T == t]
    return out


def name(k):
    return "internal" if k == "internal" else "rank_" + k


def adjusted(raw, e, stop, grid):
    a = {name(k): 2 * np.tanh(expand(v, stop)) for k, v in raw.items()}
    chosen = previous.choices(grid, stop, a)
    np.testing.assert_array_equal(chosen["rank_relationOff"], chosen["updated"])
    for k, v in raw.items():
        z = train.logits(e, torch.from_numpy(v)).numpy()
        valid = data.T == stop[..., None]
        index = 9 - np.where(valid, z, -np.inf)[..., ::-1].argmax(-1)
        np.testing.assert_array_equal(data.J[index], chosen[name(k)])
    del a["rank_relationOff"]
    return a


def baseline():
    fit = previous.prev.fit
    _, logits = fit.anchor.run.validate(test.old.prior.LOCK, **fit.OPTIONS)
    old = dict(zip(test.old.prior.NAMES, logits[..., :4], strict=True))
    out = {}
    with np.load(fit.PATH) as f:
        for i, k in enumerate(fit.fit.NAMES[:3]):
            a = 2 * np.tanh(f["scores"][i, ..., :4])
            np.testing.assert_allclose(
                a, old[k] - old["relationOff"], rtol=0, atol=1e-13
            )
            out["previous" if k == "internal" else k] = a
    return out


def report(replay, lock):
    ctx = test.prepare(replay)
    raw, e = validate(lock, ctx[2])
    with np.load(previous.memory.PATH) as f:
        np.testing.assert_array_equal(ctx[1], f["steps"])
        np.testing.assert_array_equal(ctx[2], f["flips"])
        grid = f["grid"]
    ref = train.PATH.with_name("rtm-autoresearch-2381-recall.json")
    assert model.sha(ref) == REF
    old = json.loads(ref.read_text())["profiles"]
    original = baseline()
    early = ctx[4]["internal"]
    profiles = {}
    for key, stop in (("alarm", early), ("fourth", np.full_like(early, 3))):
        adjust = {**original, **adjusted(raw, e, stop, grid)}
        p = previous.evaluate(replay, ctx, grid, stop, adjust)
        for k, v in old[key]["brier"].items():
            assert abs(v - p["brier"]["previous" if k == "internal" else k]) < 1e-13
        profiles[key] = p
    return {
        "run": 2408,
        "reference": REF,
        "input": previous.LOCK,
        "source": lock,
        "train": TRAIN,
        "draws": len(ctx[-1]),
        "profiles": profiles,
        "pass": all(p["pass"] for p in profiles.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(previous.trial.prior.replay(), sys.argv[1])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
