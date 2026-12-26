"""R911. Frozen cause/outcome states and a disjoint expanded training pool."""

import argparse
from pathlib import Path

import numpy as np
import rtm_pair_gap_causes as replay
import rtm_pair_gap_geometry as diagnostic
import torch

audit, full, b, trial = replay.audit, replay.full, replay.b, replay.trial
ROOT = full.ROOT
study = audit.signed.study
TRAIN = (803, 806, 820, 825)


def select(mass, t):
    x = np.where(t[..., None, None, None], mass[..., 1, :, :], mass[..., 0, :, :])
    assert x.shape[-3:] == (64, 3, 2) and x.min() >= 0
    np.testing.assert_allclose(x.sum((-1, -2)), 1, atol=1e-12, rtol=0)
    return x


def training(weights, i, v):
    suffix = "notice" if i < 2 else "pair" if i == 2 else "probe"
    arc = b.fresh.read(ROOT / f"rtm-autoresearch-{v}-{suffix}-evidence.json.gz")
    family, entry = (
        study.check.sources(str(v))
        if i < 3
        else (study.probe, audit.signed.trial.update.read(v)["sealed"])
    )
    assert trial.digest(entry) == arc["seal"]
    flags = study.check.receipts(family, entry)
    g = np.arange(32)
    h, a = (g + i) % 4, (g // 4 + i) % 2
    t = flags[g, h, a]
    cells = []
    with family.fresh_domains():
        y = study.run.outcomes(arc)
        data = entry["data"]
        _, ids = audit.phases(data)
        assert trial.digest(ids) == data["attempts"]
        for run in replay.pilot.study.RUNS:
            audit.provider.select_fixture(run)
            scopes = data["groups"][str(run)]
            records = {
                (s["split"], s["group"]): audit.provider.calibration_masks(
                    s["meta"], s["events"] + [s["donor"]], s["split"], s["group"]
                )
                for s in scopes
            }
            for s in scopes:
                j = len(cells)
                cells.append(replay.condition(weights, s, records, h[j], a[j]))
    return np.stack(cells), t, y, ids


def indices():
    rng = np.random.default_rng(91101)
    draws = []
    for _ in range(2):
        rows = np.stack([rng.choice(64, 8, replace=False) + 64 * i for i in range(128)])
        draws.append(rng.permutation(rows.ravel()).reshape(32, 32))
    return np.concatenate(draws)


def build(folder):
    prior = b.fresh.read(ROOT / "rtm-autoresearch-903-inputs.json.gz")
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    known = []
    sets = []
    for i, v in enumerate(TRAIN):
        path = folder / f"r911-{v}.json.gz"
        if path.exists():
            item = b.fresh.read(path)
            assert item["version"] == v and item["weights"] == weights.digest
            mass, t, y = [np.array(item[k]) for k in ("mass", "t", "y")]
            ids = item["ids"]
        else:
            mass, t, y, ids = training(weights, i, v)
            item = {
                "version": v,
                "mass": mass.tolist(),
                "t": t.tolist(),
                "y": y.tolist(),
                "ids": ids,
                "weights": weights.digest,
            }
        known.extend(ids)
        chosen = select(mass, t)
        old = prior["sets"][i]
        np.testing.assert_array_equal(y[:, :8], old["y"])
        np.testing.assert_allclose(
            chosen[:, :8, :, 1].sum(-1), old["verified"], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            mass[:, :8, 0, :, 1].sum(-1), old["excluded"], rtol=0, atol=1e-10
        )
        if not path.exists():
            b.fresh.write(path, item)
        sets.append({"version": v, "x": chosen.tolist(), "y": y.tolist()})
        print(v, trial.digest(sets[-1]), flush=True)
    mass, t, _, _, _, ref = diagnostic.inputs()
    test = select(mass, t).reshape(12, 32, 64, 3, 2)
    held = []
    for i, v, arc in audit.sources():
        with audit.active(v):
            _, ids = audit.phases(arc["sealed"]["data"])
            held.extend(ids)
        sets.append({"version": v, "x": test[i].tolist()})
    assert len(known) == 8192 and len(held) == 24576 and len(set(known + held)) == 32768
    assert trial.digest(sorted(held)) == ref["attemptDigest"]
    data = {
        "run": 911,
        "sets": sets,
        "bridges": prior["bridges"],
        "steps": indices().tolist(),
        "trainIDs": trial.digest(sorted(known)),
        "heldIDs": ref["attemptDigest"],
    }
    b.fresh.write(folder / "r911.json.gz", data)
    print(trial.digest(data))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    build(parser.parse_args().folder)
