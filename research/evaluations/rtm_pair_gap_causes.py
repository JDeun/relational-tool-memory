"""R909. Recover the joint conditional law for two experiences and competing causes."""

import argparse
from pathlib import Path

import numpy as np
import rtm_cause_credit as causes
import rtm_pair_gap_full as full
import rtm_pair_gap_stream as stream
import torch

pilot, audit = stream.pilot, stream.audit
pair, ret = pilot.pair, pilot.study.regime.ret
b, trial = full.b, full.trial


def condition(weights, s, records, h, position):
    source, inputs, _ = ret.rel.checks.causes.primary(weights, s, blind=True)
    ledger = {
        i: ret.rel.checks.read(source, i, "degraded") for i in ret.rel.schedule(inputs)
    }
    assert len(source.visible) == 32 and len(ledger) == 8
    assert set(ledger) == {i for i, r in enumerate(s["rows"]) if "degraded" in r}
    split, g = s["split"], s["group"]
    u, v = pair.PAIRS[h]
    a = records[split, (g + 3 * u) % 8][0]
    c = records[split, (g + 5 * v) % 8][1]
    pa, pb, pab = [weights.posterior(e)[0] for e in ([a], [c], [a, c])]
    priors = [weights.prior, pa, pb, pab]
    evidence = np.array([0.0, 0.0, 0.0, np.log(float((pa * pb / weights.prior).sum()))])
    paths, normalizers = [], []
    for start in priors:
        m = ret.rel.learn.FIXED(start, weights.prior)
        joint, z = [], []
        for i, row in enumerate(inputs[2]):
            joint.append(causes.factor(m, *row, ledger.get(i)).numpy())
            z.append(float(m.normalizer))
        paths.append(joint)
        normalizers.append(z)
    logw = np.log(np.array(normalizers).T).cumsum(0) + evidence
    _, w = pair.mix(np.ones_like(logw), logw)
    mass = np.stack(paths, axis=1) * w[..., None, None]
    if position:
        mass = mass[:, [0, 2, 1, 3]]
    # Keep both alternatives for the inspected record; sum over its partner.
    mass = mass.reshape(64, 2, 2, 3, 2).sum(1)
    return mass / mass.sum((-1, -2), keepdims=True)


def build(folder):
    x, key = full.phases.stream(full.PREFIX)
    _, off, on, _ = trial.choice.decode(x)
    ref = np.stack([off, on], -1).reshape(12, 32, 64, 2)
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    rows = []
    for i, v, arc in audit.sources():
        path = folder / f"r909-{v}.json.gz"
        signature = trial.digest((arc["seal"], weights.digest, key))
        if path.exists():
            cached = b.fresh.read(path)
            assert cached["source"] == signature
            mass = np.asarray(cached["mass"])
        else:
            data = arc["sealed"]["data"]
            cells = []
            with audit.active(v):
                for run in pilot.study.RUNS:
                    audit.provider.select_fixture(run)
                    scopes = data["groups"][str(run)]
                    records = {
                        (s["split"], s["group"]): audit.provider.calibration_masks(
                            s["meta"],
                            s["events"] + [s["donor"]],
                            s["split"],
                            s["group"],
                        )
                        for s in scopes
                    }
                    for s in scopes:
                        g = len(cells)
                        cells.append(
                            condition(
                                weights,
                                s,
                                records,
                                (g + i + 4) % 4,
                                (g // 4 + i + 4) % 2,
                            )
                        )
            mass = np.stack(cells)
        assert mass.shape == (32, 64, 2, 3, 2) and mass.min() >= 0
        np.testing.assert_allclose(mass.sum((-1, -2)), 1, atol=1e-12, rtol=0)
        np.testing.assert_allclose(mass[..., 1].sum(-1), ref[i], atol=1e-10, rtol=0)
        cell = {"version": v, "source": signature, "mass": mass.tolist()}
        if not path.exists():
            b.fresh.write(path, cell)
        rows.append(cell)
        print(v, trial.digest(cell), flush=True)
    archive = {"run": 909, "inputDigest": key, "sets": rows}
    b.fresh.write(folder / "r909.json.gz", archive)
    print(trial.digest(archive))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    build(parser.parse_args().folder)
