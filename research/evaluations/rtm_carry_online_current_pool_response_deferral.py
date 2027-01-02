"""R2981–2986. Isolate gains before the next observation and test deferrals."""

import json
import sys

import numpy as np
import rtm_carry_online_current_pool_response_routing_bound as route
import torch

prev = route.prev
PARTS = ("pre", "earlyMatch", "earlyWrong", "liveMatch", "liveWrong", "variable")
POLICIES = ("keep", "wait", "waitMatch")
COLUMNS = (*POLICIES, *PARTS, *(p + "Mass" for p in PARTS))


def timing(n):
    d, stops, pair, live, _, _ = prev.read.load(n)
    h, p = np.indices((256, 9))
    times = []
    for stop in stops:
        pos = h, p, stop
        wrong = pair[pos][..., 0, 1, 3].astype(bool)[..., None]
        active = np.arange(64) >= d["steps"][h, stop, None] + 2
        times.append((active, wrong, live[pos]))
    return tuple(
        np.stack(q, axis=1)[:, :, :, None, :] for q in zip(*times, strict=True)
    )


def partition(variable, active, wrong, live):
    assert not (live & ~active).any()
    assert not (variable & (~live | wrong)).any()
    early = active & ~live
    fixed = ~variable
    parts = np.stack(
        [
            fixed & ~active,
            fixed & early & ~wrong,
            fixed & early & wrong,
            fixed & live & ~wrong,
            fixed & live & wrong,
            variable,
        ],
        -2,
    )
    assert (parts.sum(-2) == 1).all()
    return parts


def decide(original, b, active, wrong, live):
    early = active & ~live
    return np.stack(
        [original, np.where(early, b, original), np.where(early & ~wrong, b, original)],
        -2,
    )


def variable_mask(n, row, weights, earlier):
    original = row[0][1][0]
    z = route.costs.signed.signals(n, row)
    changed = (
        prev.predict(row, np.array(earlier["folds"][str(n)]["all"]["theta"]), "all")
        != original
    )
    for k in route.costs.COSTS:
        theta = np.array(weights["fits"][str(n)]["weights"][str(k)]["theta"])
        changed |= (
            route.costs.signed.calculate(row, z, theta)[1][:, :, :, :6] != original
        )
    return changed


def evaluate(n, row, weights, earlier):
    original, b, y, masks, steps, flips = row[0][1]
    base = b[:, None, :, None]
    times = timing(n)
    out = decide(original, base, *times)
    checks = []
    for t in range(2):
        v = out[:, t].transpose(0, 1, 4, 2, 3).reshape(256, 9, 64, -1)
        count, err = prev.prev.prev.score.trial.prefix.audit(v, steps, flips)
        assert count > 0 and err < 1e-10
        checks.append((count, err))
    parts = partition(variable_mask(n, row, weights, earlier), *times)
    target = y[:, None, None, None, None, :]
    gain = (base[..., None, :] - target) ** 2 - (out - target) ** 2
    pieces = gain[..., :1, :] * parts
    np.testing.assert_allclose(
        gain[..., 1, :], pieces[..., 3:, :].sum(-2), rtol=0, atol=1e-14
    )
    np.testing.assert_allclose(
        gain[..., 2, :], pieces[..., 2:, :].sum(-2), rtol=0, atol=1e-14
    )
    score = np.einsum(
        "hspmkt,p->hsmkt", np.concatenate((gain, pieces, parts), -2), prev.old.W
    )
    return (np.einsum("hsmkt,lht->hslmk", score, masks), masks.sum(-1)), checks


def summarize(scores, src):
    num, den = (np.stack(q) for q in zip(*scores, strict=True))
    rows = {}
    for i, env in enumerate(("usual", "shifted")):
        sl = slice(i * 128, (i + 1) * 128)
        for t, schedule in enumerate(prev.old.cohorts.SCHEDULES):
            for r, phase in enumerate(prev.bounds.PHASES):
                key = f"{env}/{schedule}/{phase}"
                count = den[:, r, sl].sum(-1)
                ref = src["rows"][key]
                np.testing.assert_array_equal(count, ref["counts"])
                a = num[:, sl, t, r].sum(1)
                by = a / count[:, None, None]
                m = a.sum(0) / count.sum()
                prior = np.array(ref["byTrial"])
                for got, expected in (
                    (by[:, :, 0], prior[:, :, 0]),
                    (by[:, :, 3:8].sum(-1), prior[:, :, 6]),
                    (by[:, :, 3:9].sum(-1), by[:, :, 0]),
                    (by[:, :, -1], prior[:, :, 8]),
                    (by[:, :, 9:].sum(-1), 1),
                ):
                    np.testing.assert_allclose(got, expected, atol=1e-13, rtol=0)
                rows[key] = {
                    "counts": count.tolist(),
                    "byTrial": by.tolist(),
                    "means": dict(zip(prev.MODELS, m.tolist(), strict=True)),
                }
    return rows


def sources(lock):
    out = []
    for run in (
        "2980-routing-bound",
        "2975-paired-cost",
        "2968-dispersion",
        "2962-signed",
        "2950-reconsider",
    ):
        path = prev.ROOT / f"rtm-autoresearch-{run}.json"
        assert prev.fit.model.sha(path) == lock
        data = json.loads(path.read_text())
        out.append(data)
        lock = data["source"]
    return out


def report(lock):
    src, weights, _, _, earlier = sources(lock)
    scores = []
    checks = {}
    for n, row in zip(prev.TRIALS, prev.load(), strict=True):
        a, checks[n] = evaluate(n, row, weights, earlier)
        scores.append(a)
    return {
        "run": 2986,
        "source": lock,
        "columns": COLUMNS,
        "trials": prev.TRIALS,
        "models": prev.MODELS,
        "checks": checks,
        "rows": summarize(scores, src),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
