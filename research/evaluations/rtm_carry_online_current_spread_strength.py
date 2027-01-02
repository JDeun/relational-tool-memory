"""R2689–2693. Separate the value of the reader from varying its strength."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_isotonic_score as policy
import rtm_carry_online_current_spread_fault as prior
import torch

trial = prior.trial
seal = prior.seal
model = trial.frozen
names = model.CANDIDATES
prev = prior.prev
ENVS = ("usual", "shifted")
CONTROLS = ("full", "relationOff", "direct", "same", "original")


def combine(v, p, rates):
    f = v["full"]
    gate = policy.gate.conflict(v["none"], v["local"], f)
    idx = policy.fit.bins(p)
    internal = rates["internal"][idx] * gate
    direct = rates["direct"][idx] * gate
    out = {
        "none": v["none"],
        "full": f,
        "direct": policy.mix(f, v["direct"], direct),
        "same": policy.mix(f, v["direct"], internal),
    }
    for k in (*names, "relationOff"):
        out[k] = policy.mix(f, v[k], internal)
    return out, gate, internal


def predictions(lock):
    rates, _ = policy.fit.load(lock)
    record = json.loads(seal.SEAL.read_text())
    assert record["delay"] == 2 and record["schedules"] == list(model.SCHEDULES)
    for path in (model.PATH, model.data.PATH, seal.panel.PATH):
        assert (
            seal.sha(path)
            == record["files"][str(path.resolve().relative_to(seal.REPO))]
        )
    assert seal.sha(model.PATH) == prev.FROZEN
    with np.load(model.PATH) as arc, np.load(model.data.PATH) as inp:
        v = dict(zip(arc["names"], np.moveaxis(arc["forecast"], 1, 0), strict=True))
        assert tuple(v) == model.NAMES
        steps, flips = inp["steps"], inp["flips"]
        p = inp["state"][..., 1:3].sum(-1)
        stop = arc["stop"]
        when = steps[np.arange(len(steps))[None, :, None], stop]
        np.testing.assert_array_equal(
            v["none"], np.broadcast_to(inp["base"], v["none"].shape)
        )
    out, flag, strength = combine(v, p, rates)
    out.update({"original/" + n: v[n] for n in names})
    early = np.arange(64) < when[..., None] + 2
    assert not flag[early].any() and not strength[early].any()
    for pred in out.values():
        np.testing.assert_array_equal(pred[early], out["none"][early])
    audit = {}
    for j, s in enumerate(model.SCHEDULES):
        rows = np.stack(
            [p, flag[j], strength[j], *(pred[j] for pred in out.values())], -1
        )
        n, err = model.audit.audit(rows, steps, flips)
        assert n > 0 and err < 1e-10
        freq = np.average(strength[j] > 0, axis=1, weights=trial.W).reshape(2, 128, 64)
        audit[s] = {
            "prefixes": n,
            "error": err,
            "frequency": freq.mean((1, 2)).tolist(),
        }
    return out, audit, record


def targets(record):
    path = seal.SEAL.with_name("rtm-autoresearch-2654-spread.json")
    assert seal.sha(path) == prev.REF
    ref = json.loads(path.read_text())
    assert seal.panel.digest(record) == ref["seal"]
    items = seal.panel.b.fresh.read(seal.panel.PATH)["entries"]
    assert tuple(item["version"] for item in items) == seal.VERSIONS
    ids = [i for item in items for i in seal.panel.prior.panel.attempts(item)]
    assert (
        len(ids) == len(set(ids)) == 16384
        and seal.panel.digest(sorted(ids)) == record["attempts"]
    )
    truth = []
    for item in items:
        file = seal.target(item["version"])
        assert seal.sha(file) == ref["sources"][str(item["version"])]["sha256"]
        truth.append(trial.decode(item, seal.panel.b.fresh.read(file), ref["seal"]))
    y, phase = [np.concatenate(t) for t in zip(*truth, strict=True)]
    matched = np.array([e["matched"] for e in items], bool).reshape(256)
    novel = np.array([e["data"]["novel"] for e in items], bool).reshape(256)
    masks = {
        "all": np.ones_like(phase, bool),
        "matchedReturn": matched[:, None] & (phase == 3),
        "change": phase == 1,
        "fault": phase == 2,
        "returnedFault": phase == 4,
        "novel": np.broadcast_to(novel[:, None], phase.shape),
    }
    return y, masks, ref


def contrasts(risk, name):
    h = risk[name]
    d = {k: risk["original/" + name if k == "original" else k] - h for k in CONTROLS}
    np.testing.assert_allclose(
        d["direct"], (risk["direct"] - risk["same"]) + d["same"], rtol=0, atol=1e-14
    )
    return d


def report(lock):
    out, audit, record = predictions(lock)
    y, masks, ref = targets(record)
    risk = {
        k: np.average((p - y[:, None, :]) ** 2, axis=2, weights=trial.W)
        for k, p in out.items()
    }
    samples = [trial.draws(seed) for seed in seal.SEEDS]
    rows, draws, protected = {}, [], {}
    for name in names:
        for control, d in contrasts(risk, name).items():
            for phase in trial.TARGETS:
                label = f"{name}/{control}/{phase}"
                rows[label], draw = prev.collapse(d, masks[phase], samples)
                draws.append(draw)
        protected[name] = {}
        for i, e in enumerate(ENVS):
            sl = slice(i * 128, (i + 1) * 128)
            for j, s in enumerate(model.SCHEDULES):
                source = ref["rows"][e][s]
                np.testing.assert_allclose(
                    risk["original/" + name][j, sl].mean(),
                    source["brier"][name],
                    rtol=0,
                    atol=1e-13,
                )
                values = {}
                for phase in seal.PROTECT:
                    mask = masks[phase][sl]
                    assert mask.any()
                    original = (risk["none"][j, sl] - risk["original/" + name][j, sl])[
                        mask
                    ].mean()
                    np.testing.assert_allclose(
                        original,
                        source["candidates"][name]["protect"][phase]["mean"],
                        atol=1e-13,
                        rtol=0,
                    )
                    values[phase] = float(
                        (risk["none"][j, sl] - risk[name][j, sl])[mask].mean()
                    )
                protected[name][e + "/" + s] = values
    assert len(rows) == 40
    critical = prior.simultaneous(rows, draws)
    return {
        "run": 2693,
        "reference": prev.REF,
        "train": lock,
        "audit": audit,
        "rows": rows,
        "critical": critical,
        "protected": protected,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
