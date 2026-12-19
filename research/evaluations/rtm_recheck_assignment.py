"""R936. Group-level sensitivity to repeated cause assignments across signed domains."""

import json

import numpy as np
import rtm_forecast_audit as run
import torch

audit, old, b = run.audit, run.inputs.old, run.b


def profile(entry):
    data = entry["data"]
    phase, ids = audit.phases(data)
    assert run.trial.digest(ids) == data["attempts"]
    result = []
    for i, version in enumerate((795, 796)):
        audit.provider.select_fixture(version)
        for j, s in enumerate(data["groups"][str(version)]):
            g = s["group"]
            assert (j // 8, j % 8) == (audit.provider.SPLITS.index(s["split"]), g)
            assert s["meta"]["source"] == audit.provider.source_for(s["split"], g)
            row = phase[16 * i + j]
            where = np.flatnonzero((row == 1) | (row == 2))
            if version == 795:
                assert len(where) >= 8 and np.all(np.diff(where) == 1)
                kind = int(row[where[0]])
                assert kind == 1 + int(audit.provider.faulty_channel(s["split"], g))
                result.append([kind, int(where[0]), len(where), s["meta"]["source"]])
            else:
                assert not row.any()
    a = np.asarray([v[0] for v in result]).reshape(2, 8)
    assert (a.sum(0) == 3).all()
    return result


def grouped(d):
    assert d.shape == (128, 64)
    per_group = d.reshape(4, 2, 2, 8, 64).mean((0, 1, 2, 4))
    np.testing.assert_allclose(per_group.mean(), d.mean(), rtol=0, atol=1e-14)
    ix = np.random.default_rng(93601).integers(8, size=(50000, 8))
    limits = np.quantile(per_group[ix].mean(1), [0.025, 0.975])
    leave = (per_group.sum() - per_group) / 7
    return {
        "original": run.check.compare(d),
        "groups": per_group.tolist(),
        "bounds": limits.tolist(),
        "positiveGroups": int((per_group > 0).sum()),
        "leaveOneOut": leave.tolist(),
    }


def report():
    table = {}
    for _, v, arc in audit.sources():
        with audit.active(v):
            table[v] = profile(arc["sealed"])
    frozen, meta = old.published()
    recent = b.fresh.read(run.inputs.PATH)
    assert run.trial.digest(recent) == run.observations
    for ctx, doc, versions in (
        (old.fresh.active, frozen, old.inputs.VERSIONS),
        (run.transfer.active, recent, run.versions),
    ):
        for v in versions:
            with ctx(v):
                table[v] = profile(doc["entries"][str(v)])
    assert len(table) == 20
    causes = np.array([[s[0] for s in rows] for rows in table.values()])
    windows = np.array([[s[1:3] for s in rows] for rows in table.values()])
    ids, ys = [], []
    for v in old.inputs.VERSIONS:
        y, _, t = run.decode(
            v,
            frozen["entries"][str(v)],
            b.fresh.read(old.target(v)),
            meta["commitment"],
            old.fresh.active,
        )
        ids.extend(t)
        ys.extend(y)
    assert (
        len(set(ids)) == 8192 and run.trial.digest(sorted(ids)) == meta["attemptDigest"]
    )
    y = np.asarray(ys)
    cells = old.rows(frozen)
    loss = (np.array([s["p"] for s in cells]) - y[:, None, :]) ** 2
    baseline = {
        "none": (np.array([s["none"] for s in cells]) - y) ** 2,
        "random": loss.mean(1),
    }
    selected = loss[np.arange(128), frozen["choices"]["value"]]
    sensitivity = {k: grouped(v - selected) for k, v in baseline.items()}
    prior = json.loads((run.root / "rtm-autoresearch-923-recheck.json").read_bytes())
    for k, row in sensitivity.items():
        assert all(
            row["original"][field] == prior["valueGains"][k][field]
            for field in ("bounds", "gain")
        )
    return {
        "run": 936,
        "newTargets": 0,
        "replayed": 8192,
        "versions": list(table),
        "patterns": len(np.unique(causes, axis=0)),
        "matchFirst": int((causes[1:] == causes[0]).sum()),
        "comparisons": int(causes[1:].size),
        "sameWindow": int((windows[1:] == windows[0]).all(-1).sum()),
        "assignments": {str(v): a for v, a in table.items()},
        "sensitivity": sensitivity,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
