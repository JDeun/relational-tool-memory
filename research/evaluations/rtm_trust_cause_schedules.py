"""R1677. Frozen two-write readers on paired histories with different checks."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_trust_adapt_score as adapt
import rtm_trust_cause_states_score as study
import torch

seal, net = study.seal, study.fit.net
PATH = seal.root / "rtm-autoresearch-1677-schedules.npz"
TIMES = seal.root / "rtm-autoresearch-1677-times.json"
LOCK = "949b6de4f7865d55280940ed1295cec509070fcd30df8bf11f5f812b1be5079e"
MODES = ("active", "cause")
TRAINING = (("old_", study.previous.fit, study.OLD), ("", study.fit, LOCK))


def inputs():
    doc = adapt.b.fresh.read(adapt.plan.PATH)
    assert adapt.plan.digest(doc) == adapt.LOCK
    data = seal.fixed.direct.data
    h, key = data.source.learn()
    train = adapt.b.fresh.read(data.PATH)
    assert seal.digest(train) == seal.fixed.direct.SOURCE and key == train["training"]
    prior = data.freq.cumulative(h[3, 0])
    xs, cuts = [], []
    for k in MODES:
        paths = [row[k] for row in doc["paths"]]
        assert all(
            len(set(v["steps"])) == len(v["steps"]) == len(v["replies"]) == 8
            for v in paths
        )
        cut = [
            adapt.plan.verify(a, c)
            for a, c in zip(paths[::2], paths[1::2], strict=True)
        ]
        assert cut == doc["firstDifference"][k]
        cuts.append(cut)
        law = np.array([v["joint"] for v in paths])
        assert law.shape == (128, 64, 4, 2)
        xs.append(data.encode(law, prior))
    x = np.stack(xs)
    assert x.shape == (2, 128, 64, 16)
    return torch.from_numpy(x.reshape(-1, 16)), np.array(cuts)


def verify(v, ref, cuts):
    assert v.shape == ref.shape == (2, 128, 64, 4, 2)
    assert v.min() >= 0 and v.max() <= 1 + 1e-12
    np.testing.assert_allclose(v.sum((-1, -2)), 1, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        v[..., 1] * ref[..., 0], v[..., 0] * ref[..., 1], atol=1e-10, rtol=0
    )
    np.testing.assert_allclose(v[:, :, 0], ref[:, :, 0], atol=1e-10, rtol=0)
    same = np.arange(64) < cuts[..., None]
    np.testing.assert_allclose(v[:, ::2][same], v[:, 1::2][same], atol=1e-9, rtol=0)


def prepare(path):
    x, cuts = inputs()
    ref = 2 * x[:, 8:].numpy().reshape(2, 128, 64, 4, 2)
    verify(ref, ref, cuts)
    start = perf_counter()
    reader = net.Reader(path)
    elapsed = {"model": perf_counter() - start, "read": {}}
    before = reader.base.net.ordinary()
    values = {"off": ref}
    checks = {}
    ids = torch.arange(16) * 1024 + torch.tensor([63, 137, 448, 671] * 4)
    for prefix, module, key in TRAINING:
        assert seal.sha(module.PATH) == key
        with np.load(module.PATH, allow_pickle=False) as f:
            assert (
                tuple(f["names"]) == module.ARMS
                and str(f["training"]) == seal.fixed.direct.SOURCE
            )
            weights = dict(zip(net.KINDS, torch.from_numpy(f["matrix"]), strict=True))
        for k in (*net.KINDS, "same_mixed"):
            label = prefix + k
            start = perf_counter()
            w = weights.get(k, weights["internal"])
            v = study.fit.fit.infer(reader, x, w, k).numpy().reshape(ref.shape)
            elapsed["read"][label] = perf_counter() - start
            verify(v, ref, cuts)
            values[label] = v
            print(label, elapsed["read"][label], flush=True)
        w = weights["internal"]
        for kind in ("no_relation", "no_episode", "internal"):
            p = study.fit.fit.infer(reader, x[ids], w, kind)
            target = values[prefix + "internal"] if kind == "internal" else ref
            np.testing.assert_allclose(
                p.numpy(), target.reshape(-1, 4, 2)[ids.numpy()], atol=1e-10, rtol=0
            )
        checks[prefix + "internal"] = reader.check(x[ids], w)
    after = reader.base.net.ordinary()
    assert before.shape == (6, 248320) and torch.equal(before, after)
    return {
        "names": np.array(list(values)),
        "joint": np.stack(list(values.values())),
        "cuts": cuts,
        "schedules": np.array(MODES),
        "source": np.array(adapt.LOCK),
        "weights": np.array([study.OLD, LOCK]),
        "checks": np.array(json.dumps(checks, sort_keys=True)),
        "ordinary": np.array([6, 248320, 0]),
    }, elapsed


if __name__ == "__main__":
    torch.set_num_threads(4)
    doc, elapsed = prepare(Path(sys.argv[1]))
    study.fit.fit.save(doc, elapsed, PATH, TIMES, 1677)
