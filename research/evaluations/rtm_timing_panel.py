"""R1116–23. Freeze fresh HTTP/MCP histories and the direct timing controls."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_age_audit_signed as signed
import rtm_timing_fresh as fresh
import rtm_timing_limit as limit
import torch

panel = signed.plan.panel
score = limit.score
trial = score.trial
source = trial.source
b, digest, root = trial.b, trial.digest, trial.root
VERSIONS = fresh.VERSIONS
PATH = root / "rtm-autoresearch-1116-observations.json.gz"
HELD = root / "rtm-autoresearch-1116-held.json.gz"


def history():
    previous = signed.plan.history()
    pending = b.fresh.read(signed.plan.PLAN)
    assert digest(pending) == signed.LOCK
    ids = [i for entry in pending["entries"] for i in panel.attempts(entry)]
    assert len(set(ids)) == len(ids) == 16384 and previous.isdisjoint(ids)
    assert (
        digest(sorted(ids)) == pending["ids"]
        and digest(sorted(previous)) == pending["prior"]
    )
    assert len(previous) == 110848
    return previous.union(ids)


def freeze(a, c, law, s, u):
    p = (
        trial.canonical.update.forecast(torch.from_numpy(law).reshape(-1, 3, 2), s, u)
        .numpy()
        .reshape(law.shape[:-2])
    )
    assert len(a) == len(c) == len(s) == len(u)
    assert not s[::64].any()
    methods, checks = limit.limit(law, p)
    return {"raw": p, **methods}, checks


def direct(legacy, timed):
    law = np.asarray(timed["x"])
    values = {"timing": law[..., 1].sum(-1)}
    for label, reader, path, key in (
        ("legacy", legacy, trial.canonical.PATH, trial.orientation.direct.DIGEST),
        ("trained", timed, trial.archive(1113), score.LOCKS[1113]),
    ):
        doc = b.fresh.read(path)
        assert digest(doc) == key
        a, c = trial.canonical.update.fit.inputs([reader], "cpu")
        for name, fn in (
            ("linear", trial.canonical.base.linear),
            ("bilinear", trial.canonical.base.bilinear),
        ):
            rec = doc["training"]["canonical" + name.title()]
            w = torch.tensor(rec["matrix"], dtype=torch.float32)
            s, u = trial.canonical.update.read(fn, a, c, w)
            methods, _ = freeze(a, c, law, s, u)
            for mode, p in methods.items():
                values[f"{label}_{name}_{mode}"] = p
    assert len(values) == 17 and all(
        x.shape == (32, 64) and 0 <= x.min() <= x.max() <= 1 for x in values.values()
    )
    return {k: v.tolist() for k, v in values.items()}


def build(weights, data, h, v):
    with patch.object(panel, "fresh", fresh), patch.object(panel, "VERSIONS", VERSIONS):
        item = panel.prepare(v, data, weights, h)
    timing = b.fresh.read(source.timing.PATH)
    assert digest(timing) == source.TIMING
    mix = timing["fit"]["mixtures"]["prior_timing"]
    onset = source.prior.hazards(np.array([source.prior.components()[0], mix]))
    with fresh.active(v):
        g = panel.source.plan.select.initial_states(
            weights, item, VERSIONS.index(v), item["matched"], 2
        )
        rows = [source.replay(source.state.factors.factors(*row), onset) for row in g]
    assert len(rows) == 32
    before, after = [np.stack(x, axis=1) for x in zip(*rows, strict=True)]
    np.testing.assert_allclose(
        after[0, ..., 1].sum(-1), item["predictions"]["age_legacy"], atol=1e-10, rtol=0
    )
    legacy, timed = [
        {"version": v, "before": a.tolist(), "x": c.tolist()}
        for a, c in zip(before, after, strict=True)
    ]
    extra = direct(legacy, timed)
    assert not extra.keys() & item["predictions"].keys()
    return {k: item[k] for k in ("version", "matched", "data", "predictions")} | {
        "direct": extra,
        "legacy": legacy,
        "law": timed["x"],
    }


def gather(folder):
    previous = history()
    entries = [b.fresh.read(folder / f"r{v}-timing.json.gz") for v in VERSIONS]
    assert [r["version"] for r in entries] == list(VERSIONS)
    ids = [i for row in entries for i in panel.attempts(row)]
    assert len(set(ids)) == len(ids) == 16384 and previous.isdisjoint(ids)
    doc = {
        "run": 1116,
        "entries": entries,
        "prior": digest(sorted(previous)),
        "ids": digest(sorted(ids)),
        "timing": source.TIMING,
        "direct": score.LOCKS[1113],
        "epsilon": limit.EPS,
    }
    training = b.fresh.read(trial.replay.aligned.controls.bundle)
    assert digest(training) == trial.replay.aligned.INPUT
    held = {
        "run": 1116,
        "source": digest(doc),
        "sets": [e["legacy"] for e in entries],
        "bridges": training["bridges"],
    }
    assert all(set(r) == {"version", "before", "x"} for r in held["sets"])
    return doc, held


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--cohort", type=int, choices=VERSIONS)
    args = parser.parse_args()
    v = args.cohort
    if v:
        path = args.folder / f"r{v}-timing.json.gz"
        assert not path.exists()
        weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
        h, _ = panel.source.learn()
        item = build(
            weights, b.fresh.read(args.folder / f"r{v}-unlabelled.json.gz"), h, v
        )
        b.fresh.write(path, item)
        print(v, digest(item))
    else:
        doc, held = gather(args.folder)
        for p, x in ((PATH, doc), (HELD, held)):
            if not p.exists():
                b.fresh.write(p, x)
            assert b.fresh.read(p) == x
        print(digest(doc), digest(held), doc["ids"])
