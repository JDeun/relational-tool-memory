"""R3244. Commit exact decisions, signed observations and code before outcome requests."""

import hashlib
import json
from pathlib import Path

import numpy as np
import rtm_carry_online_current_increment_seal as previous
import rtm_carry_online_current_second_prospective as frozen
import torch

data = frozen.data
panel = data.panel
sha = frozen.model.sha
REPO = previous.REPO
SEAL = panel.PATH.with_name("rtm-autoresearch-3244-second-commitment.json")
SEEDS = (324601, 324602)
VERSIONS = panel.fresh.VERSIONS
a = frozen.gate.a
NAMES = a.NAMES
SCHEDULES = frozen.gate.prior.SCHEDULES
REGISTER = "32080974464d219d77149f7625f9966c053f3f3d"


def target(v):
    assert v in VERSIONS
    return SEAL.with_name(f"rtm-autoresearch-{v}-second-outcomes.json.gz")


def files():
    root = Path(__file__).resolve().parent
    result = {p for p in previous.paths() if p.suffix == ".py"}
    result.update(root.glob("rtm_carry_online_current_second_*.py"))
    result.update(
        (
            panel.PATH,
            panel.earlier.PATH,
            previous.SEAL,
            data.PATH,
            frozen.PATH,
            frozen.gate.fit.PATH,
            frozen.old.prior.alarm.anchor.WEIGHTS,
            frozen.old.prior.REFERENCE.PATHS["0.8B"],
            panel.b.decoder.plan.WEIGHTS,
        )
    )
    return {p.resolve() for p in result}


def paths():
    record = json.loads(SEAL.read_text())
    result = [(REPO / p).resolve() for p in record["files"]]
    assert all(p.is_relative_to(REPO) and p.is_file() for p in result)
    return sorted(result)


def validate(d, f):
    data.verify(d)
    assert (
        str(f["input"]) == sha(data.PATH)
        and str(f["weight"]) == sha(frozen.gate.fit.PATH) == a.data.SCORES
    )
    assert f["ordinary"].tolist() == [6, 0] and not f["off"].any()
    assert max(f["audit"].max(), f["alarmAudit"].max()) < 1e-8
    stop, first, one = frozen.first_review(d, f["alarm"])
    for k, v in (("stop", stop), ("first", first), ("one", one)):
        np.testing.assert_array_equal(f[k], v)
    frozen.panel.check(f, d["steps"], d["flips"], first, one)
    z = f["scores"]
    assert z.shape == (10, 2, 256, 9) and np.isfinite(z).all()
    np.testing.assert_array_equal(z[1], f["grid"][..., 5, 0])
    np.testing.assert_array_equal(z[2], f["grid"][..., 5, 3])
    np.testing.assert_array_equal(z[3], f["blind"][..., 5, 3])
    assert not z[0].any()
    np.testing.assert_array_equal(
        z[-1], frozen.gate.margin(z[1]) + 2 * np.tanh(z[a.TARGET])
    )
    for j in range(1, 9):
        eq = d["flips"][:, :j] % 64 == d["flips"][:, j : j + 1] % 64
        diff = abs(z[..., :j] - z[..., j : j + 1]).max((0, 1))
        assert not ((diff > 1e-10) & eq).any()
    return z


def load(create=False):
    if create:
        assert not SEAL.exists() and not any(target(v).exists() for v in VERSIONS)
    raw = panel.b.fresh.read(panel.PATH)
    items = raw["entries"]
    assert raw["run"] == 3235 and raw["priorCount"] == 454912
    assert tuple(e["version"] for e in items) == VERSIONS
    ids = [v for e in items for v in panel.prior.panel.attempts(e)]
    assert (
        len(ids) == len(set(ids)) == 16384 and panel.digest(sorted(ids)) == raw["ids"]
    )
    if create:
        prior = panel.archive()
        assert prior.isdisjoint(ids) and panel.digest(sorted(prior)) == raw["prior"]
    with np.load(data.PATH) as d, np.load(frozen.PATH) as f:
        z = validate(d, f)
        doc = {k: f[k] for k in ("scores", "one", "pairs")}
    decisions = []
    for t in range(2):
        for i in range(0, 256, 32):
            win, rate = frozen.bounded.decisions(z[:, t, i : i + 32])
            decisions.append(
                [hashlib.sha256((win * 2).astype("uint8").tobytes()).hexdigest(), rate]
            )
    deps = sorted(files() | previous.previous.loaded()) if create else paths()
    assert all(p.is_relative_to(REPO) for p in deps)
    record = {
        "run": 3244,
        "files": {str(p.relative_to(REPO)): sha(p) for p in deps},
        "registration": REGISTER,
        "names": list(NAMES),
        "seeds": list(SEEDS),
        "draws": 20000,
        "schedules": list(SCHEDULES),
        "delay": 2,
        "cap": 0.08,
        "scale": 16,
        "attempts": raw["ids"],
        "prior": raw["prior"],
        "priorCount": 454912,
        "sampling": data.SEED,
        "decisions": decisions,
        "primary": "36 simultaneous lower bounds above zero and no average harm in 20 protected strata.",
    }
    if create:
        with SEAL.open("x") as file:
            print(
                json.dumps(record, sort_keys=True, indent=2, allow_nan=False), file=file
            )
    assert json.loads(SEAL.read_text()) == record
    return items, panel.digest(record), doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(load(not SEAL.exists())[1])
