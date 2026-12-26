"""R1637/38. Export observation-only trajectories and transfer frozen direct readers."""

from time import perf_counter

import numpy as np
import rtm_carry_rollout_score as score
import rtm_timing_score as timing
import torch

trial = timing.trial
b, root = trial.b, trial.root
INPUT = root / "rtm-autoresearch-1637-held.json.gz"
DIRECT = root / "rtm-autoresearch-1638-direct.json.gz"


def export():
    preds, _ = score.load()
    with np.load(score.trial.PATH, allow_pickle=False) as f:
        before, x = f["toolInputs"].reshape(2, 12, 32, 64, 3, 2)
    original, _ = trial.read()
    rows = []
    for r, a, c in zip(original["sets"][4:], before, x, strict=True):
        rows.append({"version": r["version"], "before": a.tolist(), "x": c.tolist()})
    np.testing.assert_allclose(
        x[..., 1].sum(-1).reshape(3, 128, 64), preds[1, 4], atol=1e-12, rtol=0
    )
    for law in (x, before):
        assert law.min() >= 0
        np.testing.assert_allclose(law.sum((-1, -2)), 1, rtol=0, atol=1e-12)
    return {
        "run": 1637,
        "source": score.LOCK,
        "sets": rows,
        "bridges": original["bridges"],
    }


def transfer(data):
    assert all(set(row) == {"version", "before", "x"} for row in data["sets"])
    doc = b.fresh.read(trial.archive(1113))
    assert trial.digest(doc) == timing.LOCKS[1113] and doc["reader"] == trial.TRAIN
    update = trial.canonical.update
    a, c = update.fit.inputs(data["sets"], "cpu")
    x = torch.tensor([r["x"] for r in data["sets"]], dtype=torch.float64).reshape(
        -1, 3, 2
    )
    predictions = {"removed": x[..., 1].sum(-1).reshape(3, 128, 64).tolist()}
    assert len(c) == 24576
    outputs = {}
    for mode, fn in (
        ("Linear", trial.canonical.base.linear),
        ("Bilinear", trial.canonical.base.bilinear),
    ):
        w = torch.tensor(
            doc["training"]["canonical" + mode]["matrix"], dtype=torch.float32
        )
        start = perf_counter()
        s, u = update.read(fn, a, c, w)
        print(mode, perf_counter() - start, flush=True)
        assert not update.read(fn, c, c, w)[0].any()
        assert not update.read(fn, a, c, w * 0)[0].any()
        trial.add_modes(predictions, mode.lower(), x, s, u)
        outputs[mode.lower()] = s.tolist()
    assert len(predictions) == 7
    return {
        "run": 1638,
        "inputs": trial.digest(data),
        "training": timing.LOCKS[1113],
        "predictions": predictions,
        "scores": outputs,
    }


def store(path, data):
    if not path.exists():
        b.fresh.write(path, data)
    assert b.fresh.read(path) == data
    print(path, trial.digest(data), b.decoder.sha256_file(path), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    data = export()
    store(INPUT, data)
    store(DIRECT, transfer(data))
