"""R3465–3469. Equal-call ablation of the three request-time cause coordinates."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_prospective as frozen
import torch

cause = frozen.cause
fit = cause.fit
model = frozen.model
ROOT = frozen.PATH.parent
PATH = ROOT / "rtm-autoresearch-3469-centroid.npz"
TIMES = PATH.with_suffix(".json")
LOCK = "0b313c4c8c1275acd3dedb8bf8ea1e5af40c7cd9e364badf75fcd959f7476981"
STAGES = ("initial", "refresh")
ARMS = ("actual", "constant")


def centroid():
    path = cause.study.paths(ROOT)[0]
    assert model.sha(path) == cause.SOURCES[0]
    with np.load(path) as f:
        masses = f["cause"][:5, 0]
    assert masses.shape == (5, 256, 9, 3)
    w = cause.data.a.W
    np.testing.assert_allclose(w.sum(), 1.0, rtol=0, atol=1e-14)
    mean = np.average(masses, weights=w, axis=2).mean((0, 1))
    assert min(mean) > 0 and mean.sum() < 1
    return mean


def material():
    assert model.sha(frozen.PATH) == LOCK
    saved = {}
    for stage, p, sha in zip(
        STAGES, cause.study.paths(ROOT), cause.SOURCES, strict=True
    ):
        assert model.sha(p) == sha
        with np.load(p) as f:
            unique = f["unique"]
        values = []
        for path in frozen.weights():
            with np.load(path) as f:
                values.append(
                    np.stack([f[stage + "_" + k] for k in frozen.METHODS[:6]])
                )
        saved["prior_" + stage] = (unique, np.stack(values))
        with np.load(frozen.PATH) as f:
            saved["new_" + stage] = (f[stage + "_unique"], f[stage + "_scores"])
    return saved


def ablate(x, mean):
    z = x.copy()
    z[:, 4:7] = mean
    np.testing.assert_array_equal(z[:, :4], x[:, :4])
    np.testing.assert_array_equal(z[:, 7:], x[:, 7:])
    assert (z[:, 4:7] == mean).all()
    return z


def run(path, dest):
    mean = centroid()
    sets = material()
    reader = model.net.Reader(path)
    before = reader.base.net.ordinary()
    assert before.shape == (6, 248320)
    with np.load(fit.base.rank.PATH) as f:
        np.testing.assert_array_equal(reader.h[False].numpy(), f["h"])
        assert reader.scale[False] == float(f["scale"])
        h = f["h"][3] / f["scale"]
    doc = {
        "mean": mean,
        "seeds": np.array(frozen.SEEDS),
        "sources": np.array([*cause.SOURCES, LOCK]),
    }
    times = {}
    for key, (unique, reference) in sets.items():
        print(key, len(unique), flush=True)
        inputs = {"actual": unique, "constant": ablate(unique, mean)}
        outputs = {k: [] for k in ARMS}
        times[key] = {k: [] for k in ARMS}
        for i, p in enumerate(frozen.weights()):
            with np.load(p) as f:
                weights = {"w_" + k: f["w_" + k] for k in fit.base.FIT}
            for arm in ARMS if i % 2 == 0 else ARMS[::-1]:
                rows = inputs[arm]
                raw = weights.copy()
                clock = {"read": {}}
                fit.base.predict(
                    reader, raw, torch.from_numpy(rows.reshape(-1, 2, 8)), clock
                )
                assert raw["audit"].max() < 1e-8 and not raw["relationOff"].any()
                check = {
                    **weights,
                    **{"verify_" + k: raw[k] for k in frozen.METHODS[:6]},
                }
                cause.checks.validate_readers(check, "verify", rows, h)
                scores = np.stack([raw[k] for k in frozen.METHODS[:6]])
                outputs[arm].append(scores)
                times[key][arm].append(clock["read"])
                if arm == "actual":
                    np.testing.assert_allclose(scores, reference[i], rtol=0, atol=1e-9)
        for arm in ARMS:
            doc[key + "_" + arm] = np.stack(outputs[arm])
    assert torch.equal(before, reader.base.net.ordinary())
    doc["ordinary"] = np.array([6, 0])
    model.save(dest, doc)
    with dest.with_suffix(".json").open("x") as f:
        print(json.dumps(times, sort_keys=True, indent=2, allow_nan=False), file=f)


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else PATH)
