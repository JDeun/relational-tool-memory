"""R1743. Commit code, observation archives, and all correction forecasts."""

import hashlib
import json
from pathlib import Path

import numpy as np
import rtm_trust_cause_stop_frozen as reader
import torch

panel, sha = reader.panel, reader.sha
SEAL = panel.root / "rtm-autoresearch-1743-commitment.json"


def target(v):
    assert v in panel.VERSIONS
    return panel.root / f"rtm-autoresearch-{v}-stop-outcomes.json.gz"


def paths():
    here = Path(__file__).resolve().parent
    extra = (
        "hidden",
        "early",
        "early_score",
        "stop",
        "stop_score",
        "stop_limit",
        "stop_fresh",
        "stop_panel",
        "stop_frozen",
        "stop_commitment",
        "stop_trial",
        "stop_trial_checks",
    )
    return (
        [p for p in reader.seal.paths() if p.suffix == ".py"]
        + [here / ("rtm_trust_cause_" + name + ".py") for name in extra]
        + [
            reader.early.PATH,
            reader.seal.hist.train.PATH,
            reader.fit.PATH,
            panel.OBS,
            panel.PATH,
            reader.PATH,
        ]
    )


def digest(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


def forecast_hash(data, choices):
    # The zero-target loss is the square of a nonnegative forecast.
    # A selected segment substitutes the original-reply forecast for that segment.
    squared, _, _ = reader.fit.study.paths(data, np.zeros((256, 64)))
    restored = data[3][0] ** 2
    assert squared.min() >= 0 and squared.max() <= 1 + 1e-10
    n = data[1][:, None, :]
    result = {}
    for k, v in choices.items():
        pred = np.where(n == v[:, :, None], restored[:, None, :], squared)
        result[k] = digest(pred)
    result["delayed"] = digest(squared)
    for i in range(8):
        result[f"at{i + 1}"] = digest(np.where(n == i, restored[:, None, :], squared))
    return result


def load(create=False):
    doc, data = reader.inputs()
    assert sha(reader.fit.PATH) == reader.WEIGHTS
    with np.load(reader.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == sha(panel.PATH) and str(
            f["archive"]
        ) == panel.digest(doc)
        assert str(f["weights"]) == reader.WEIGHTS and tuple(f["names"]) == reader.NAMES
        assert np.isfinite(f["offset"]).all() and np.abs(f["offset"]).max() <= 2
        assert f["checks"].max() <= 1e-8
        np.testing.assert_array_equal(f["ordinary"], [6, 248320, 0])
        selected = reader.choices(data, torch.from_numpy(f["offset"]))
        np.testing.assert_array_equal(f["chosen"], selected)
    choices = dict(zip(reader.NAMES, selected, strict=True))
    files = {p.name: sha(p) for p in paths()}
    assert len(files) == len(paths())
    record = {
        "run": 1743,
        "files": files,
        "primary": "internal",
        "attempts": doc["ids"],
        "prior": doc["prior"],
        "archive": panel.digest(doc),
        "priorCount": doc["priorCount"],
        "paths": digest(reader.early.BITS),
        "mass": digest(reader.early.MASS),
        "squared": forecast_hash(data, choices),
        "uniform": "equal mixture of the eight fixed-action losses",
    }
    key = panel.digest(record)
    if create:
        assert not any(target(v).exists() for v in panel.VERSIONS)
        with SEAL.open("x") as f:
            json.dump(record, f, indent=2, sort_keys=True)
            f.write("\n")
    assert json.loads(SEAL.read_bytes()) == record
    return doc["entries"], key, data, choices


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(create=not SEAL.exists())[1])
