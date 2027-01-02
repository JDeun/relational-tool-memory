"""R3454. Bind the fresh trust forecasts, decision rules and tests before outcome access."""

import hashlib
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_budget_joint as joint
import rtm_carry_online_budget_prospective as frozen
import rtm_carry_online_current_second_seal as previous
import torch

data = frozen.data
panel = data.panel
sha = frozen.model.sha
REPO = previous.REPO
REGISTER = "5c1c3b601e430b2889fc49bcd20ad0bd9a89a2fc"
SEAL = data.PATH.with_name("rtm-autoresearch-3454-trust-commitment.json")
SEEDS = (345601, 345602)
VERSIONS = panel.fresh.VERSIONS
NAMES = frozen.METHODS
SCHEDULES = previous.SCHEDULES


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-trust-outcomes.json.gz")


def dependencies():
    root = Path(__file__).resolve().parent
    required = set(root.glob("rtm_carry_online_budget_*.py"))
    required.update(p for p in previous.paths() if p.suffix == ".py")
    required.update(previous.previous.previous.loaded())
    required.update(
        (
            panel.PATH,
            panel.earlier.PATH,
            previous.SEAL,
            data.PATH,
            frozen.PATH,
            frozen.TIMES,
            frozen.SCORE,
            *frozen.weights(),
            frozen.fit.base.rank.PATH,
            frozen.old.old.prior.alarm.anchor.WEIGHTS,
            frozen.old.old.prior.REFERENCE.PATHS["0.8B"],
            panel.b.decoder.plan.WEIGHTS,
        )
    )
    return sorted({p.resolve() for p in required})


def paths():
    files = json.loads(SEAL.read_text())["files"]
    out = [(REPO / k).resolve() for k in files]
    assert all(p.is_relative_to(REPO) and p.is_file() for p in out)
    return sorted(out)


def allocation(error):
    w = joint.data.a.W
    assert error.shape == (2, 256, 9) and np.all((error > 0) & (error < 1))
    result = np.zeros_like(error)
    for t in range(2):
        for j in range(0, 256, 32):
            x = error[t, j : j + 32]
            diff = x[:, None, :, None] - x[None, :, None, :]
            win = (np.sign(diff) + 1) * 0.5
            win[np.arange(32), np.arange(32)] = 0
            r = (win @ w).sum(1) * w / 31
            np.testing.assert_allclose(r.sum(), 16, atol=1e-13, rtol=0)
            result[t, j : j + 32] = r
    return result


def validate(d, f):
    data.verify(d)
    assert str(f["input"]) == sha(data.PATH) and tuple(f["weights"]) == tuple(
        sha(p) for p in frozen.weights()
    )
    assert f["ordinary"].tolist() == [6, 0] and tuple(f["seeds"]) == frozen.SEEDS
    assert f["alarmAudit"].max() < 1e-8
    stop, first, one = frozen.old.first_review(d, f["alarm"])
    for name, x in (("stop", stop), ("first", first), ("one", one)):
        np.testing.assert_array_equal(f[name], x)
    frozen.old.panel.check(f, d["steps"], d["flips"], first, one)
    for name, val in frozen.compact(d, f).items():
        np.testing.assert_array_equal(f[name], val)
    with np.load(frozen.fit.base.rank.PATH) as rank:
        h = rank["h"][3] / rank["scale"]
    for stage in ("initial", "refresh"):
        assert f[stage + "_audit"].max() < 1e-8
        scores = f[stage + "_scores"]
        assert (
            scores.shape == (5, 6, len(f[stage + "_unique"]))
            and np.isfinite(scores).all()
        )
        assert not scores[:, 5].any()
        for z, path in zip(scores, frozen.weights(), strict=True):
            with np.load(path) as w:
                check = {"w_" + k: w["w_" + k] for k in frozen.fit.base.FIT}
            check.update(
                {stage + "_" + k: v for k, v in zip(NAMES[:6], z, strict=True)}
            )
            frozen.cause.checks.validate_readers(check, stage, f[stage + "_unique"], h)
    return extract(d, f)


def extract(d, f):
    first, last = frozen.rates(d, f)
    error = f["grid"][..., 5, 0]
    return {
        "first": first,
        "last": last,
        "one": f["one"],
        "two": f["pairs"][:, :, :, 5],
        "steps": d["steps"],
        "error": error,
        "prob": allocation(error),
    }


def forecasts(doc, t, initial, updated):
    one = doc["one"][t]
    late = np.arange(64) >= doc["steps"][:, 6, None, None]
    hold = np.broadcast_to(initial[0, :, :, None], one.shape)
    dynamic = np.where(late, updated[..., None], initial[..., None])
    rates = np.concatenate(
        [
            dynamic,
            np.stack(
                [
                    hold,
                    np.where(late, 1.0, hold),
                    np.ones_like(one),
                    np.full_like(one, 0.2),
                ]
            ),
        ]
    )
    pred = one + rates * (doc["two"][t] - one)
    assert np.isfinite(pred).all() and pred.min() > -1e-12 and pred.max() < 1 + 1e-12
    return pred


def commitments(d, doc):
    hashes = []
    errors = []
    for t in range(2):
        for first, last in zip(
            doc["first"][:, :, t], doc["last"][:, :, t], strict=True
        ):
            pred = forecasts(doc, t, first, last)
            n, error = frozen.old.panel.prefix.audit(
                np.moveaxis(pred, 0, -1), d["steps"], d["flips"]
            )
            assert n > 0 and error < 1e-10
            errors.append(error)
            hashes.append(
                hashlib.sha256(pred.astype("<f8", copy=False).tobytes()).hexdigest()
            )
    return {
        "order": "schedule, training seed, then all methods",
        "hashes": hashes,
        "prefixMax": max(errors),
    }


def load(create=False):
    if create:
        assert not SEAL.exists() and not any(target(v).exists() for v in VERSIONS)
    raw = panel.b.fresh.read(panel.PATH)
    items = raw["entries"]
    assert raw["run"] == 3445 and raw["priorCount"] == 471296
    assert tuple(item["version"] for item in items) == VERSIONS
    ids = [x for item in items for x in panel.prior.panel.attempts(item)]
    assert (
        len(ids) == len(set(ids)) == 16384 and panel.digest(sorted(ids)) == raw["ids"]
    )
    if create:
        past = panel.archive()
        assert past.isdisjoint(ids) and panel.digest(sorted(past)) == raw["prior"]
    with np.load(data.PATH) as d, np.load(frozen.PATH) as f:
        doc = validate(dict(d), dict(f))
        predictions = commitments(d, doc)
    deps = dependencies() if create else paths()
    assert all(p.is_relative_to(REPO) for p in deps)
    record = {
        "run": 3454,
        "predictions": predictions,
        "files": {str(p.relative_to(REPO)): sha(p) for p in deps},
        "registration": REGISTER,
        "names": list(NAMES),
        "seeds": list(SEEDS),
        "draws": 20000,
        "schedules": list(SCHEDULES),
        "delay": 2,
        "assignment": "highest sixth-bit error, split ties",
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": 471296,
        "sampling": data.SEED,
        "trainingOrders": list(frozen.SEEDS),
        "eligible": int((doc["steps"][:, 6] > doc["steps"][:, 5] + 2).sum()),
        "primary": "36 simultaneous positive lower bounds and no harm in 20 protected strata.",
    }
    if create:
        with SEAL.open("x") as f:
            print(json.dumps(record, indent=2, sort_keys=True, allow_nan=False), file=f)
    assert record == json.loads(SEAL.read_text())
    return items, panel.digest(record), doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
