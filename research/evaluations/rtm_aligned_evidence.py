"""R981. Separate within-query evidence updates from replacing the target."""

import argparse
from pathlib import Path

import numpy as np
import rtm_budget_trial as observed
import rtm_cause_credit as credit
import rtm_cause_mixture_score as direct
import rtm_twin_selection as states
import torch

source, b, trial = direct.source, direct.b, direct.trial
audit, study, root = source.audit, source.study, source.ROOT
versions = (*source.TRAIN, *audit.VERSIONS)
path = root / "rtm-autoresearch-981-aligned.json.gz"


def before(model, base):
    # Neither current survey masks nor the extra probe and confirmation are used.
    prior = torch.stack(
        [
            model.fixed + model.waiting,
            model.active[0].sum((0, 1)),
            model.active[1].sum((0, 2)),
        ]
    )
    joint = (prior @ base).reshape(3, 8, 2).sum(1)
    return joint / joint.sum()


def replay(initial, rows, ledger):
    model = states.state(initial)
    prior, current = [], []
    for k, row in enumerate(rows):
        prior.append(before(model, row[1]))
        current.append(credit.factor(model, *row, ledger.get(k)))
    return torch.stack(prior).numpy(), torch.stack(current).numpy()


def entries(first, last):
    for i, v in enumerate(source.TRAIN):
        if first <= i < last:
            family, entry = (
                study.check.sources(str(v))
                if i < 3
                else (study.probe, audit.signed.trial.update.read(v)["sealed"])
            )
            flags = study.check.receipts(family, entry)
            g = np.arange(32)
            with family.fresh_domains():
                yield i, v, entry, flags[g, (g + i) % 4, (g // 4 + i) % 2]
    if last > 4:
        for j, v, arc in audit.sources():
            if first <= j + 4 < last:
                with audit.active(v):
                    entry = arc["sealed"]
                    yield j + 4, v, entry, audit.assignment(j, entry)[2]


def original():
    data = b.fresh.read(root / "rtm-autoresearch-911-inputs.json.gz")
    assert direct.trial.digest(data) == direct.DIGEST
    assert [r["version"] for r in data["sets"]] == list(versions)
    assert all(set(r) == {"version", "x"} for r in data["sets"][4:])
    return data


def build(folder, first, last):
    data = original()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    for i, v, entry, flags in entries(first, last):
        file = folder / f"aligned-{v}.json.gz"
        assert not file.exists()
        contexts = []
        for run in source.replay.pilot.study.RUNS:
            audit.provider.select_fixture(run)
            for s in entry["data"]["groups"][str(run)]:
                ctx = observed.Inspections(s, None)
                contexts.append([list(r[:3]) for r in ctx.surveys])
        rows = states.initial_states(weights, entry, i, flags, 2)
        prior, current = map(np.stack, zip(*(replay(*r) for r in rows), strict=True))
        assert prior.shape == current.shape == (32, 64, 3, 2)
        assert np.isfinite(prior).all() and prior.min() >= 0
        drift = float(abs(current - np.asarray(data["sets"][i]["x"])).max())
        assert drift <= 1e-10
        b.fresh.write(
            file,
            {
                "version": v,
                "before": prior.tolist(),
                "drift": drift,
                "context": contexts,
                "source": direct.DIGEST,
            },
        )
        print(v, drift, flush=True)


def energy(x, prior, contexts):
    same = (contexts[:, 1:] == contexts[:, :-1]).all(-1)
    update = x[:, 1:] - prior[:, 1:]
    shift = prior[:, 1:] - x[:, :-1]
    delta = x[:, 1:] - x[:, :-1]

    def dot(a, c):
        return (a * c).sum((-2, -1))

    np.testing.assert_allclose(delta, shift + update, rtol=0, atol=1e-12)
    terms = {
        "total": dot(delta, delta),
        "evidence": dot(update, update),
        "switch": dot(shift, shift),
        "cross": 2 * dot(shift, update),
    }
    np.testing.assert_allclose(
        terms["total"],
        sum(terms[n] for n in ("evidence", "switch", "cross")),
        atol=1e-12,
        rtol=0,
    )
    return {
        k: {
            "steps": int(m.sum()),
            **{name: float(t[m].mean()) for name, t in terms.items() if m.any()},
        }
        for k, m in (("same", same), ("different", ~same), ("all", np.ones_like(same)))
    }


def merge(folder):
    assert not path.exists()
    data = original()
    cells = []
    for v, r in zip(versions, data["sets"], strict=True):
        item = b.fresh.read(folder / f"aligned-{v}.json.gz")
        assert (
            item["version"] == v
            and item["source"] == direct.DIGEST
            and item["drift"] <= 1e-10
        )
        cells.append(item)
    x, p, c = [
        np.asarray(z)
        for z in (
            [s["x"] for s in data["sets"]],
            [s["before"] for s in cells],
            [s["context"] for s in cells],
        )
    ]
    assert c.shape == (16, 32, 64, 3)
    np.testing.assert_allclose(p.sum((-1, -2)), 1, atol=1e-12, rtol=0)
    report = {}
    for i, k in enumerate(("train", *direct.phases.IDS)):
        group = slice(4 * i, 4 * i + 4)
        report[str(k)] = energy(
            *(z[group].reshape(128, 64, *z.shape[3:]) for z in (x, p, c))
        )
    doc = {"run": 981, "source": direct.DIGEST, "sets": cells}
    b.fresh.write(path, doc)
    summary = {
        "run": 981,
        "newTargets": 0,
        "inputs": trial.digest(doc),
        "source": direct.DIGEST,
        "maxDrift": max(s["drift"] for s in cells),
        "energy": report,
    }
    b.decoder.print_report(summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--range", nargs=2, type=int)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.range:
        build(args.folder, *args.range)
    else:
        merge(args.folder)
