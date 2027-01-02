"""R1044–51. Reconstruct signed observations and freeze transfer forecasts with no targets."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_age_evidence as evidence
import rtm_age_fresh as fresh
import torch

fixed, score = evidence.fixed, evidence.score
source = score.forecast
b, digest, root = score.b, score.digest, score.root
prior, provider = source.prior, fresh.provider
PATH = root / "rtm-autoresearch-1044-observations.json.gz"
HELD = root / "rtm-autoresearch-1044-held.json.gz"
VERSIONS = fresh.VERSIONS


def history():
    ids = source.plan.history()
    old, _ = source.trial.load()
    for item in old.values():
        for group in item["data"]["groups"].values():
            ids.update(source.trial.rep.identifiers(group))
    ref = json.loads((root / "rtm-autoresearch-932-count.json").read_bytes())
    assert len(ids) == 94464 and digest(sorted(ids)) == ref["allAttempts"]
    return ids


def attempts(entry):
    data = entry["data"]
    ids = [
        s["query"]["attempt"]
        for run in (795, 796)
        for group in data["groups"][str(run)]
        for s in group["rows"]
    ]
    assert len(set(ids)) == len(ids) == 2048 and digest(ids) == data["attempts"]
    return ids


def forecast(x, s):
    flat = torch.tensor(x, dtype=torch.float64).reshape(-1, 16)
    z = fixed.direct.fit.masses(flat)
    signal = torch.tensor(s, dtype=torch.float64).reshape(-1)
    assert (
        z.shape == (len(signal), 4)
        and signal.isfinite().all()
        and signal.abs().max() <= 1
    )
    value = fixed.direct.fit.combine(z, signal).numpy()
    assert np.all((value >= 0) & (value <= 1))
    return value.reshape(x.shape[:-1])


def direct(x):
    coefficients = b.fresh.read(fixed.direct.PATH)
    assert digest(coefficients) == fixed.FROZEN
    outputs = {}
    for name, record in coefficients["outputs"].items():
        fn = (
            fixed.direct.model.linear
            if name == "time_linear"
            else fixed.direct.model.bilinear
        )
        m, d, _ = fixed.direct.fit.inputs(x, "cpu", name == "time_reverse")
        w = torch.tensor(record["matrix"], dtype=torch.float32)
        s = fn(m, d, w).sigmoid() - 0.5
        assert not s[::64].any()
        outputs[name] = forecast(x, s.numpy())
    return outputs


def predictions(z, off, h):
    fixed_time, learned = [evidence.freq.cumulative(h[i, 0]) for i in (2, 3)]
    values = score.forecasts({"panel": z})["panel"]
    values["ignore"] = off[:, 3, :, :, 1].sum(-1).clip(0, 1)
    values["legacy_ignore"] = off[:, 0, :, :, 1].sum(-1).clip(0, 1)
    current = z[:, 3]
    for name, state, f, c in (
        ("low_learned", current, learned, fixed_time[-1]),
        ("high_fixed", z[:, 2], fixed_time, learned[-1]),
    ):
        values[name] = evidence.freq.adjust(state, f, c)[..., 1].sum(-1).clip(0, 1)
    x = fixed.direct.data.encode(current, learned)
    np.testing.assert_allclose(
        forecast(x, np.zeros(x.shape[:-1])), values["age_both"], atol=1e-12, rtol=0
    )
    values.update(direct(x))
    before = current[..., 0, :].sum(-1)
    bf = evidence.ratio(before, learned)
    choices = evidence.decisions(bf, before)
    for k, v in choices.items():
        values[k] = np.where(v, values["age_both"], values["low_learned"])
    assert len(values) == 17 and all(v.shape == (32, 64) for v in values.values())
    return {
        "predictions": {k: v.tolist() for k, v in values.items()},
        "alarm": choices["first10"].tolist(),
        "x": x.tolist(),
    }


def batch(weights, data, h, i, flags):
    entry = {"data": data}
    gen = source.plan.select.initial_states(weights, entry, i, flags, 2)
    outputs = []
    for initial, rows, ledger in gen:
        model = source.plan.select.state(initial)
        assert len(ledger) == 8 and len(rows) == 64
        items = [
            (obs.numpy(), base.numpy(), point, witness)
            for obs, base, point, witness in rows
        ]
        outputs.append(
            source.age.filter_age(
                (model.fixed + model.waiting).numpy(),
                model.entry.sum(0)[0].numpy(),
                items,
                ledger,
                model.error,
                h,
            )
        )
    assert len(outputs) == 32
    return np.stack(outputs)


def prepare(v, data, weights, h):
    i = VERSIONS.index(v)
    with fresh.active(v):
        rebuilt = fresh.rep.base.study.collect(weights, data["groups"])
        assert (
            rebuilt["attempts"] == data["attempts"]
            and rebuilt["novel"] == data["novel"]
        )
        np.testing.assert_allclose(
            rebuilt["traces"], data["traces"], rtol=0, atol=1e-10
        )
        _, _, matched = source.plan.paths.audit.assignment(i, {"data": data})
        assert matched.reshape(2, 16).sum(1).tolist() == [8, 8]
        use, drop = [batch(weights, data, h, i, [flag] * 32) for flag in (True, False)]
        main = np.where(matched[:, None, None, None, None], use, drop)
    result = predictions(main, drop, h)
    result["force"] = use[:, 3, :, :, 1].sum(-1).clip(0, 1).tolist()
    return {"version": v, "matched": matched.tolist(), "data": data, **result}


def make(folder, cohorts):
    h, key = source.learn()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    for v in cohorts:
        raw = folder / f"r{v}-unlabelled.json.gz"
        path = folder / f"r{v}-predicted.json.gz"
        assert not path.exists()
        doc = prepare(v, b.fresh.read(raw), weights, h)
        assert len(attempts(doc)) == 2048
        b.fresh.write(path, doc)
        print(v, digest(doc), key, flush=True)


def consolidate(folder):
    assert not PATH.exists() and not HELD.exists()
    old = history()
    entries = {}
    ids = []
    for v in VERSIONS:
        item = b.fresh.read(folder / f"r{v}-predicted.json.gz")
        assert item["version"] == v
        ids.extend(attempts(item))
        entries[str(v)] = item
    assert len(set(ids)) == len(ids) == 16384 and old.isdisjoint(ids)
    training = b.fresh.read(fixed.direct.data.PATH)
    assert digest(training) == fixed.direct.SOURCE
    frozen = {
        "run": 1044,
        "ids": digest(sorted(ids)),
        "prior": digest(sorted(old)),
        "entries": entries,
        "training": fixed.direct.SOURCE,
        "direct": fixed.FROZEN,
    }
    x = np.stack([e["x"] for e in entries.values()])
    assert x.shape == (8, 32, 64, 16)
    held = {
        "run": 1044,
        "observations": digest(frozen),
        "held": {"x": x.reshape(-1, 64, 16).tolist()},
        "bridges": training["bridges"],
    }
    b.fresh.write(PATH, frozen)
    b.fresh.write(HELD, held)
    print(digest(frozen), digest(held), frozen["ids"], flush=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--cohorts", nargs="+", type=int, choices=VERSIONS)
    args = parser.parse_args()
    if args.cohorts:
        make(args.folder, args.cohorts)
    else:
        consolidate(args.folder)
