"""R907. Audit the overlap of the early panel with controlled temporary changes and recoveries."""

from contextlib import contextmanager

import numpy as np
import rtm_pair_gap_score as score
import torch

trial, b, ROOT = score.trial, score.b, score.ROOT
signed, rep = trial.signed, trial.blind.rep
provider = rep.trial
VERSIONS = (*rep.families, *signed.trial.COHORTS, *trial.inputs.VERSIONS)


@contextmanager
def active(v):
    if v in VERSIONS[:4]:
        context = rep.activate(v)
    elif v in VERSIONS[4:8]:
        context = signed.trial.active(v)
    else:
        context = trial.blind.active(v)
    with context:
        yield


def sources():
    previous, current = signed.published(), trial.published()
    for i, v in enumerate(VERSIONS):
        if i < 4:
            arc = signed.trial.update.read(v)
        else:
            data, key = previous if i < 8 else current
            path = signed.outcome_path(v) if i < 8 else trial.outcome_path(v)
            arc = b.fresh.read(path)
            assert arc["seal"] == key and arc["run"] == v
            arc["sealed"] = data["entries"][str(v)]
        yield i, v, arc


def assignment(i, entry):
    flags = signed.study.check.receipts(signed.study.probe, entry)
    g = np.arange(32)
    h, a = (g + i + 4) % 4, (g // 4 + i + 4) % 2
    return h, a, flags[g, h, a]


def phases(data):
    phase, attempts = [], []
    for run in signed.study.study.RUNS:
        provider.select_fixture(run)
        assert run in (795, 796)
        for group in data["groups"][str(run)]:
            row = np.zeros(64, dtype=int)
            if run == 795:
                split, g = group["split"], group["group"]
                start, end, _ = provider.excursion(provider.domain(split), g)
                assert 4 <= start <= 36 and 8 <= end - start <= 20
                kind = 2 if provider.faulty_channel(split, g) else 1
                row[start:end] = kind
                row[end:] = kind + 2
            phase.append(row)
            for j, packet in enumerate(group["rows"]):
                assert provider.experiment.coordinates(packet["episode"])[2] == j
                attempts.append(packet["query"]["attempt"])
    assert len(attempts) == 2048
    return np.asarray(phase), attempts


def load():
    trues, outcomes, conditions, unseen = [], [], [], []
    ids = []
    for i, v, arc in sources():
        with active(v):
            data = arc["sealed"]["data"]
            phase, attempts = phases(data)
            assert trial.digest(attempts) == data["attempts"]
            _, _, t = assignment(i, arc["sealed"])
            y = signed.study.run.outcomes(arc)
            assert phase.shape == y.shape == (32, 64)
            trues.append(t)
            outcomes.append(y)
            conditions.append(phase)
            unseen.append(data["novel"])
            ids.extend(attempts)
    assert len(ids) == len(set(ids)) == 24576
    t, y, phase, novel = (
        np.asarray(rows).reshape(3, 128, -1)
        for rows in (trues, outcomes, conditions, unseen)
    )
    return t[..., 0], y, phase, novel[..., 0].astype(bool), trial.digest(sorted(ids))


def counts(phase, t):
    names = (
        "stableOrBefore",
        "changedRule",
        "inspectionFault",
        "returnedRule",
        "returnedInspection",
    )
    return {
        k: {
            "requests": int((phase == i).sum()),
            "environments": int((phase == i).any(-1).sum()),
            "matchedRequests": int((phase[t] == i).sum()),
            "matchedEnvironments": int((phase[t] == i).any(-1).sum()),
        }
        for i, k in enumerate(names)
    }


def report():
    t, y, phase, novel, key = load()
    _, earlier, labels, old_novel, _ = score.base.wait.history()
    np.testing.assert_array_equal(t, earlier)
    np.testing.assert_array_equal(y[..., :8], labels)
    np.testing.assert_array_equal(novel, old_novel)
    return {
        "run": 907,
        "newTargets": 0,
        "distinctReplayed": y.size,
        "attemptDigest": key,
        "early": counts(phase[..., :8], t),
        "all": counts(phase, t),
        "panels": {
            k: {"early": counts(phase[i, :, :8], t[i]), "all": counts(phase[i], t[i])}
            for i, k in enumerate(score.PANELS)
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
