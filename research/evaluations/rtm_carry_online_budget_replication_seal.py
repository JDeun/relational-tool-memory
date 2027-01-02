"""R3657–3660. Commit all forecasts and the scoring protocol before target access."""

import hashlib
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_replication_predict as predict
import torch

train = predict.train
old = train.factor.seal
data = predict.inputs
panels = data.panels
domains = panels.domains
REPO = old.REPO
SEAL = panels.ROOT / "rtm-autoresearch-3660-replication-commitment.json"
REGISTER = "03027f2a630fb01fa7d2757ddb0dee7d50b92c59"
sha = predict.sha
SEEDS = (366401, 366402)
NAMES = (*predict.NAMES, "calibrated", "full", "within", "nonconflict", "first")
SCHEDULES = old.SCHEDULES


def target(v):
    assert v in domains.VERSIONS
    return panels.ROOT / f"rtm-autoresearch-{v}-replication-outcomes.json.gz"


def extract(d, f, ab):
    initial, last = predict.expand(f)
    error = f["grid"][..., 5, 0]
    return {
        "initial": initial,
        "last": last,
        "one": f["one"],
        "two": f["pairs"][..., 5, :],
        "ab": ab,
        "steps": d["steps"],
        "flips": d["flips"],
        "error": error,
        "prob": old.allocation(error),
    }


def validate(i):
    paths = predict.weights()
    with (
        np.load(data.path(i)) as a,
        np.load(predict.output(i)) as b,
        np.load(predict.crossed(i)) as c,
    ):
        d, f, ab = dict(a), dict(b), c["cross"][0]
        assert str(c["source"]) == sha(data.path(i)) == str(f["input"])
        assert str(c["predictions"]) == predict.previous_hash(f)
        assert int(c["trial"]) == 3649 + i and float(c["error"]) < 1e-10
    data.verify(i, d)
    assert tuple(f["weights"]) == predict.LOCKS and tuple(f["seeds"]) == train.SEEDS
    assert f["ordinary"].tolist() == [6, 0] and str(f["crossed"]) == sha(
        predict.crossed(i)
    )
    assert f["alarmAudit"].max() < 1e-8 and f["audit"].max() < 1e-8
    assert f["scores"].shape == (5, 7, len(f["x"])) and np.isfinite(f["scores"]).all()
    stop, first, one = predict.old.old.first_review(d, f["alarm"])
    for k, x in (("stop", stop), ("first", first), ("one", one)):
        np.testing.assert_array_equal(f[k], x)
    train.factor.panel.check(f, d["steps"], d["flips"], first, one)
    for k, x in predict.compact(d, f, ab).items():
        np.testing.assert_array_equal(x, f[k])
    with np.load(train.fit.base.rank.PATH) as rank:
        h = rank["h"][3] / rank["scale"]
    for z, path in zip(f["scores"], paths, strict=True):
        with np.load(path) as w:
            check = {"w_" + k: w["w_" + k] for k in train.fit.base.FIT}
        check.update({"test_" + k: v for k, v in zip(predict.NAMES, z, strict=True)})
        train.study.prior.cause.checks.validate_readers(check, "test", f["x"], h)
    return extract(d, f, ab)


def common(doc):
    steps = doc["steps"]
    cells = train.calibration.cells(
        doc["one"],
        doc["two"],
        doc["ab"],
        steps[:, 5] + 2,
        steps[:, 6],
        (doc["flips"] >> 5) & 1,
    )
    assert sha(train.calibration.PATH) == predict.CALIBRATION
    rates = json.loads(train.calibration.PATH.read_text())["rates"]["observed"]
    return np.array(rates)[cells["observed"]], cells["conflict"]


def forecasts(doc, t, seed, shared):
    p = doc["one"][t]
    q = doc["two"][t]
    start = doc["ab"][t]
    mask = np.arange(64) >= doc["steps"][:, 6, None, None]
    ratio = np.where(
        mask, doc["last"][seed, :, t, ..., None], doc["initial"][seed, :, t, ..., None]
    )
    delta = q - start
    pred = np.concatenate(
        [
            start + ratio * delta,
            np.stack(
                [
                    start + shared[0][t] * delta,
                    q,
                    start,
                    np.where(shared[1][t], q, start),
                    p,
                ]
            ),
        ]
    )
    before = np.arange(64) < doc["steps"][:, 5, None, None] + 2
    assert not np.where(before, pred - p, 0).any()
    assert (
        pred.shape == (12, 256, 9, 64)
        and pred.min() >= -1e-12
        and pred.max() <= 1 + 1e-12
    )
    return pred


def held(doc, t, seed):
    # Endogenous changes to both basic forecasts are identical across arms.
    ab = doc["ab"][t]
    u = doc["initial"][seed, :2, t, ..., None]
    return ab + u * (doc["two"][t] - ab)


def commitment(doc):
    hashes = []
    hold_hashes = []
    audits = []
    shared = common(doc)
    for t in range(2):
        for seed in range(5):
            pred = forecasts(doc, t, seed, shared)
            keep = held(doc, t, seed)
            hold_hashes.append(
                hashlib.sha256(keep.astype("<f8", copy=False).tobytes()).hexdigest()
            )
            later = doc["steps"][:, 6] > doc["steps"][:, 5] + 2
            mask = later[:, None, None] & (
                np.arange(64) >= doc["steps"][:, 6, None, None]
            )
            assert not np.where(mask, 0.0, keep - pred[:2]).any()
            pred_all = np.concatenate([pred, keep])
            n, error = train.factor.panel.prefix.audit(
                np.moveaxis(pred_all, 0, -1), doc["steps"], doc["flips"]
            )
            assert n > 0 and error < 1e-10
            audits.append(error)
            hashes.append(
                hashlib.sha256(pred.astype("<f8", copy=False).tobytes()).hexdigest()
            )
    return {
        "hashes": hashes,
        "held": hold_hashes,
        "prefixMax": max(audits),
        "late": int((doc["steps"][:, 6] > doc["steps"][:, 5] + 2).sum()),
    }


def required():
    root = Path(__file__).resolve().parent
    deps = set(root.glob("rtm_carry_online_budget_replication*.py"))
    for stem in ("trial", "checks"):
        deps.add(root / f"rtm_carry_online_budget_replication_{stem}.py")
    deps.update(p for p in old.paths() if p.suffix == ".py")
    deps.update(
        [
            old.SEAL,
            panels.earlier.PATH,
            train.calibration.PATH,
            *predict.weights(),
            train.PATH,
            train.fit.base.rank.PATH,
            panels.b.decoder.plan.WEIGHTS,
            predict.old.old.old.prior.alarm.anchor.WEIGHTS,
            predict.old.old.old.prior.REFERENCE.PATHS["0.8B"],
        ]
    )
    for i in range(4):
        deps.update(
            [
                panels.panel(i).PATH,
                data.path(i),
                predict.output(i),
                predict.output(i).with_suffix(".json"),
                predict.crossed(i),
            ]
        )
    return {p.resolve() for p in deps}


def paths():
    files = json.loads(SEAL.read_text())["files"]
    found = {(REPO / k).resolve() for k in files}
    assert all(p.is_relative_to(REPO) and p.is_file() for p in found)
    assert required() <= found
    return sorted(found)


def load(create=False):
    if create:
        assert not SEAL.exists() and not any(
            target(v).exists() for v in domains.VERSIONS
        )
    history = panels.archive()
    initial = panels.digest(sorted(history))
    records = []
    docs = []
    entries = []
    for i in range(4):
        item = panels.b.fresh.read(panels.panel(i).PATH)
        assert item["run"] == 3641 + i
        assert tuple(x["version"] for x in item["entries"]) == domains.versions(i)
        history = panels.include(history, item)
        doc = validate(i)
        records.append({"ids": item["ids"], "prior": item["prior"], **commitment(doc)})
        entries.extend(item["entries"])
        docs.append(doc)
    assert len(history) == 553216
    deps = (
        sorted(required() | old.previous.previous.previous.loaded())
        if create
        else paths()
    )
    assert all(p.is_relative_to(REPO) and p.is_file() for p in deps)
    record = {
        "run": 3660,
        "registration": REGISTER,
        "secondary": "924032db",
        "heldOrder": ["internal", "direct"],
        "secondarySeeds": [367201, 367202],
        "predictions": records,
        "prior": initial,
        "files": {str(p.relative_to(REPO)): sha(p) for p in deps},
        "priorCount": 487680,
        "requests": 65536,
        "order": "panel, schedule, training order, method",
        "names": list(NAMES),
        "seeds": list(SEEDS),
        "draws": 20000,
        "schedules": list(SCHEDULES),
        "delay": 2,
        "assignment": "highest sixth-bit error, split ties",
        "sampling": list(data.SEEDS),
        "trainingOrders": list(train.SEEDS),
        "primary": "44 simultaneous positive lower bounds and nonnegative first-review contrasts on all 20 protected slices",
    }
    if create:
        with SEAL.open("x") as f:
            print(json.dumps(record, indent=2, sort_keys=True, allow_nan=False), file=f)
    assert record == json.loads(SEAL.read_text())
    return entries, panels.digest(record), docs


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
