"""R2319–2320. Remove exactly those delta alarms that overrule a unanimous vote."""

import json
import sys
from contextlib import redirect_stdout

import numpy as np
import rtm_carry_online_current_alarm_change_score as run
import torch

test = run.test
old = test.old


def restore(z, direct, changed):
    votes = np.stack([z[0], z[1], z[3], direct]) >= 0
    unanimous = (votes == votes[0]).all(0)
    forced = np.where(unanimous, direct, changed)
    a, b = old.decisions(changed), old.decisions(forced)
    broke = unanimous & ((changed >= 0) != votes[0]) & test.reach(a)
    np.testing.assert_array_equal(a != b, broke.any(-1))
    first = np.where(a == b, 3, broke.argmax(-1))
    np.testing.assert_array_equal(first[a != b], np.minimum(a, b)[a != b])
    return a, b, first


def decompose(q, steps, flips, y, z, direct, changed, draws, masks):
    a, b, first = restore(z, direct, changed)
    alarms = {"change": a, "restored": b, "original": old.decisions(z[0])}
    forecasts, _, audit = test.dev.select_all(q, steps, flips, alarms)
    u, v, w = [(forecasts[k] - y) ** 2 for k in alarms]
    pieces = {"override": v - u, "remaining": w - v, "total": w - u}
    np.testing.assert_allclose(
        pieces["override"] + pieces["remaining"], pieces["total"], rtol=0, atol=1e-13
    )
    assert not pieces["override"][a == b].any()
    values = {}
    for k, d in pieces.items():
        risk = np.einsum("hpt,p->ht", d, test.W).reshape(3, 128, 64)
        values[k] = {
            ph: test.trial.compare(risk, masks[ph], draws) for ph in test.dev.PHASES
        }
    rate = float(((a != b) @ test.W).mean())
    stats = run.disagreement(z, direct, changed)
    assert rate == stats["fraction"]
    return {
        "audit": audit,
        "effects": values,
        "fraction": rate,
        "histories": stats["histories"],
        "first": test.counts(first[..., None] == np.arange(3)),
    }


def report(replay, locks):
    assert old.model.sha(run.change.PATH) == run.LOCK
    x = run.change.export()["x"]
    with np.load(run.change.PATH) as f:
        np.testing.assert_array_equal(x, f["x"])
    ctx = test.prepare(replay)
    q = replay[1]
    review = test.trial.review
    y = review.previous.score.prior.prev.source.direct.load()[3].reshape(384, 1, 64)
    _, masks = review.previous.risks(replay[0][None])
    profiles = {}
    for key, base, tag, lock in zip(
        test.PATHS, test.LOCKS, run.TAGS, locks, strict=True
    ):
        z, _ = old.verified(test.PATHS[key], key, base, ctx[0])
        path = run.change.PATH.with_name(f"rtm-autoresearch-{tag}.npz")
        s, _, _ = run.verify(path, key, lock, x)
        variants = {
            "internal": z[1] + 2 * np.tanh(s[0]),
            "direct": run.direct_scores(x, z[1])["direct"],
        }
        profiles[key] = {
            k: decompose(q, ctx[1], ctx[2], y, z, ctx[5]["direct"], v, ctx[-1], masks)
            for k, v in variants.items()
        }
    return {
        "run": 2320,
        "source": run.LOCK,
        "locks": list(locks),
        "draws": len(ctx[-1]),
        "profiles": profiles,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    with redirect_stdout(sys.stderr):
        result = report(test.trial.prior.replay(), sys.argv[1:])
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
