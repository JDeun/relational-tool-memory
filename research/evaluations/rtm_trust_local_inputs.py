"""R1365. Blind two-way evidence inputs. Only R1324 supplies training targets."""

import json

import numpy as np
import rtm_trust_compatibility_score as archive
import torch

trial, plan, b = archive.trial, archive.plan, archive.b
blind, root, digest = plan.blind, plan.root, trial.digest
PATH = root / "rtm-autoresearch-1365-local.json.gz"
TRAIN = "74b61dd0b51a6ddd7a502163f18df74aedb54d8fde7d1b43f4c93d8c25f36fd7"
HELD = "92eca9f75c507ad4dab96a90ec84c243c8689762f7fe80959a8c7b4057272ce5"


def features(d, a, c):
    assert a.shape == c.shape == d.shape and d.shape[-1] == 64
    assert (
        np.isfinite(d).all()
        and min(a.min(), c.min()) >= 0
        and max(a.max(), c.max()) <= 1
    )
    odds = np.cumsum(d, axis=-1)
    q = np.exp(-np.logaddexp(0.0, -odds))
    time = np.broadcast_to(np.arange(64) * 2 / 63 - 1, q.shape)
    x = np.stack(
        [
            np.ones_like(q),
            2 * q - 1,
            2 * a - 1,
            2 * c - 1,
            a - c,
            abs(a - c),
            np.tanh(d),
            time,
        ],
        -1,
    )
    return x, odds, q


def pack(delta, pred):
    a, c = (np.asarray(pred[k]) for k in ("force", "ignore"))
    x, odds, q = features(np.asarray(delta), a, c)
    assert x.shape == (8, 32, 64, 8)
    np.testing.assert_allclose(
        q * a + (1 - q) * c, pred["posterior"], atol=1e-12, rtol=0
    )
    return {"x": x.reshape(-1, 8).tolist(), "odds": odds.ravel().tolist()}


def ids(items):
    keys = [r for item in items for r in trial.panel.attempts(item)]
    assert len(keys) == len(set(keys)) == 16384
    return set(keys)


def prepare():
    tr = blind.trial
    train = b.fresh.read(blind.PATH)
    assert digest(train) == TRAIN and train["observations"] == blind.LOCK
    items, _, _, key = tr.load()
    ref = json.loads((root / "rtm-autoresearch-1324-trial.json").read_text())
    assert key == blind.diag.KEY == ref["commitment"]
    head = tr.verify.publication([tr.SEAL, *tr.files()], ref["publication"])
    labels = []
    for i, e in enumerate(items):
        v = e["version"]
        path = tr.target(v)
        assert tr.sha(path) == ref["targets"][str(v)]
        raw = b.fresh.read(path)
        assert raw["publication"] == head
        labels.append(tr.decode(v, e, raw, key)[0])
        np.testing.assert_array_equal(e["force"], train["predictions"]["force"][i])
        np.testing.assert_array_equal(
            e["predictions"]["ignore"], train["predictions"]["ignore"][i]
        )
    y = np.stack(labels)
    assert y.shape == (8, 32, 64) and np.isin(y, [0, 1]).all()
    print("training signatures checked", flush=True)
    obs, forecasts, held_key = trial.load()
    assert held_key == archive.BASE and digest(b.fresh.read(plan.PRED)) == HELD
    t, h = ids(items), ids(obs)
    assert t.isdisjoint(h)
    held = {
        k: [e["predictions"][k] for e in forecasts]
        for k in ("ignore", "force", "posterior")
    }
    order = np.random.default_rng(136501).permuted(
        np.tile(np.arange(y.size), (2, 1)), axis=1
    )
    return {
        "run": 1365,
        "source": [TRAIN, HELD],
        "ids": [digest(sorted(x)) for x in (t, h)],
        "train": pack(train["delta"], train["predictions"]) | {"y": y.ravel().tolist()},
        "order": order.reshape(-1, 128).tolist(),
        "held": pack([e["delta"] for e in forecasts], held),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, doc)
    assert b.fresh.read(PATH) == doc
    print(digest(doc), doc["ids"])
