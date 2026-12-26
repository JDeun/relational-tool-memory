"""R1016–1017. Measure return calibration and reuse after checking public commitments."""

import re
import subprocess
from pathlib import Path

import numpy as np
import rtm_record_return_transfer as study
import torch

b, audit, digest = study.b, study.audit, study.digest
FORECAST = "5f042324f29a522be6f5de6dc496a1d1ec177ba0246bb7f235832e436a563e40"


def publication(head):
    repo = Path(__file__).resolve().parents[2]

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()

    assert re.fullmatch(r"[a-f0-9]{40}", head)
    files = [
        study.PATH,
        Path(study.__file__),
        Path(__file__),
        Path(study.data.__file__),
        Path(study.cal.__file__),
    ]
    names = [str(f.resolve().relative_to(repo)) for f in files]
    commit = git("log", "-1", "--format=%H", "--diff-filter=A", "--", names[0])
    assert re.fullmatch(r"[a-f0-9]{40}", commit)
    git("merge-base", "--is-ancestor", commit, head)
    for p in names:
        assert (
            git("rev-parse", commit + ":" + p)
            == git("rev-parse", head + ":" + p)
            == git("hash-object", p)
        )
    return commit


def draws(n):
    rng = np.random.default_rng(101601)
    for _ in range(100):
        yield np.arange(4)[None, :, None], rng.integers(n, size=(500, 4, n))


def identify(probs, truth):
    assert truth.shape[0] == 4 and truth.shape[-1] == 64
    p = probs["calibrated"]
    losses = {k: float(((v - truth) ** 2).mean()) for k, v in probs.items()}

    def oracle(y):
        r = y.mean(-2)
        return (r * (1 - r)).mean(-1)

    base = float(oracle(truth.reshape(-1, 64)))
    loss = ((p - truth) ** 2).mean(-1)
    by = oracle(truth) - loss.mean(-1)
    diff = []
    for idx in draws(truth.shape[1]):
        t = truth[idx].reshape(500, -1, 64)
        diff.extend(oracle(t) - loss[idx].mean((1, 2)))
    bounds = np.quantile(diff, [0.025, 0.975]).tolist()
    order = study.cal.reuse.rank(p, truth)
    return {
        "brier": losses,
        "oracle": base,
        "gain": base - losses["calibrated"],
        "bounds": bounds,
        "families": by.tolist(),
        "rank": order,
        "pass": bool(
            bounds[0] > 0
            and by.min() > 0
            and order["auc"] > 0.5
            and all(
                losses["calibrated"] < v for k, v in losses.items() if k != "calibrated"
            )
        ),
    }


def evaluate(row, y, phase):
    assert phase.shape == y.shape == (4, 2, 8, 64) and np.isin(y, [0, 1]).all()
    assert not phase[:, 1].any() and (phase[:, 0] >= 3).any(-1).all()
    assert set(np.unique(phase)) == set(range(5))

    def predictions(field):
        values = {k: np.asarray(v) for k, v in row[field].items()}
        assert all(
            v.shape == y.shape and 0 <= v.min() <= v.max() <= 1 for v in values.values()
        )
        return values

    r = predictions("forecasts")
    assert set(r) == {"original", "calibrated", "evidence", "time", "shuffled"}
    event = phase >= 3
    main = identify({k: v[:, 0] for k, v in r.items()}, event[:, 0])
    both = identify(
        {k: v.reshape(4, 16, 64) for k, v in r.items()}, event.reshape(4, 16, 64)
    )
    stable = {
        k: {
            "brier": float((v[:, 1] ** 2).mean()),
            "late": float(v[:, 1, :, -16:].mean()),
            "aboveHalf": int((v[:, 1] > 0.5).sum()),
        }
        for k, v in r.items()
    }
    p = predictions("outcome")
    assert set(p) == {
        "apply",
        "ignore",
        "bilinear",
        "soft",
        "reuse",
        "calibrated",
        "time",
        "evidence",
        "shuffled",
    }
    losses = {k: (v - y) ** 2 for k, v in p.items()}

    def compare(gain, mask):
        count = mask.sum(-1).reshape(4, 16)
        total = (gain * mask).sum(-1).reshape(4, 16)
        assert count.sum() > 0
        # An empty phase in a resample cannot establish a positive lower bound.
        sums = total.sum(1)
        n = count.sum(1)
        values = []
        empty = 0
        for idx in draws(16):
            counts = count[idx].sum((1, 2))
            empty += int((counts == 0).sum())
            values.extend(
                np.divide(
                    total[idx].sum((1, 2)),
                    counts,
                    out=np.full(len(counts), -1.0),
                    where=counts > 0,
                )
            )
        return {
            "gain": float(total.sum() / count.sum()),
            "bounds": np.quantile(values, [0.025, 0.975]).tolist(),
            "families": np.divide(sums, n, out=np.zeros(4), where=n > 0).tolist(),
            "empty": empty,
        }

    d = losses["apply"] - losses["calibrated"]
    by = {k: compare(d, phase == i) for i, k in enumerate(audit.check.phases.NAMES)}
    vs = {
        k: compare(v - losses["calibrated"], np.ones_like(y, bool))
        for k, v in losses.items()
        if k != "calibrated"
    }
    passed = all(
        item["gain"] >= 0.0005 and item["bounds"][0] > 0 and min(item["families"]) > 0
        for item in vs.values()
    )
    passed = (
        passed
        and min(d[:, 0].mean(), d[:, 1].mean()) >= 0
        and by["changedRule"]["bounds"][0] > 0
        and all(
            by[n]["gain"] >= 0
            for n in ("inspectionFault", "returnedRule", "returnedInspection")
        )
    )
    return {
        "identification": {
            "run": 1016,
            "dynamic": main,
            "combined": both,
            "stable": stable,
            "pass": main["pass"],
        },
        "brier": {k: float(v.mean()) for k, v in losses.items()},
        "vs": vs,
        "phases": by,
        "changing": float(d[:, 0].mean()),
        "stable": float(d[:, 1].mean()),
        "pass": bool(passed),
    }


def report():
    row = b.fresh.read(study.PATH)
    assert digest(row) == FORECAST and row == study.prepare()
    doc, _, key = audit.verified()
    assert row["attempts"] == doc["attemptDigest"]
    labels, phases, attempts, commits, hashes = [], [], [], set(), {}
    for v in audit.versions:
        path = audit.target(v)
        arc = b.fresh.read(path)
        commits.add(publication(arc["publication"]))
        entry = doc["entries"][str(v)]
        y, state, ids = audit.decode(v, entry, arc, key)
        labels.append(y[entry["matched"]])
        phases.append(state[entry["matched"]])
        attempts.extend(ids)
        hashes[str(v)] = b.decoder.sha256_file(path)
    assert (
        len(commits) == 1
        and len(attempts) == len(set(attempts)) == 8192
        and digest(sorted(attempts)) == row["attempts"]
    )
    result = evaluate(
        row,
        np.asarray(labels).reshape(4, 2, 8, 64),
        np.asarray(phases).reshape(4, 2, 8, 64),
    )
    return {
        "run": 1017,
        "commit": commits.pop(),
        "forecasts": FORECAST,
        "source": key,
        "outcomes": hashes,
        "sharedWith": list(audit.versions),
        "heldTargets": 4096,
        "newTargets": 0,
        **result,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    b.decoder.print_report(report())
