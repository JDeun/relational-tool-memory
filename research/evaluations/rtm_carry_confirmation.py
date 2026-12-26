"""R1627. Reopen rule memories only with support from subsequent checks."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_carry_rule_score as previous
import torch

trial = previous.trial
study, b = trial.study, trial.b
timed = study.timed
PATH = trial.PATH.with_name("rtm-autoresearch-1627-confirmation.npz")
MODES = ("support", "oppose", "scheduled", "latest", "past")
TOL = 1e-12


def evidence(row, mix, law):
    first, prior, blank, obs, fault, same = row
    checks = np.flatnonzero(same != 1)
    assert len(checks) == 8 and np.all(np.isin(same[checks], [0.01, 0.99]))
    zeros = np.zeros((1, len(same), 3))
    onset = timed.timing.prior.hazards(mix[None])
    e = np.zeros(len(same))
    for k in checks:
        deleted = fault.copy()
        deleted[k] = blank[k]
        agreement = same.copy()
        agreement[k] = 1
        alt = (first, prior, blank, obs, deleted, agreement)
        result = timed.timing.state.kernel(alt, zeros, onset=onset)[2][0]
        np.testing.assert_allclose(result[:k], law[:k], atol=1e-12, rtol=0)
        mass = np.stack([law[k], result[k]]).sum(-1)
        a = mass[:, 0] + mass[:, 2]
        c = mass[:, 1]
        if np.all((a > 0) & (c > 0)):
            odds = np.log(c) - np.log(a)
            e[k] = odds[0] - odds[1]
    return e, same != 1


def policy(d, e, checked):
    n = len(e)
    assert d.shape[-1] == n and not e[~checked].any()
    j = np.arange(n)
    history = j[:, None] > j
    current = j[:, None] == j
    cumul = e.cumsum()
    change = cumul[:, None] - cumul
    order = np.maximum.accumulate(np.where(checked, j, -1))
    seen = order[:, None] > j
    latest = e[order.clip(min=0)][:, None]
    sign = np.sign(d[:, None, :])
    support = (change * sign > TOL) & history
    oppose = (change * sign < -TOL) & history
    last = (latest * sign > TOL) & seen
    scheduled = np.broadcast_to(seen, support.shape)
    decisions = np.stack(
        (
            support | current,
            oppose | current,
            scheduled | current,
            last | current,
            support,
        ),
        1,
    )
    assert not (support & ~seen).any()
    return decisions


def forecast(law, live, d, decisions):
    # At time t each possible active start i takes exactly its approved writes j>=i.
    credit = decisions * d[:, None, None, :]
    log = np.flip(np.cumsum(np.flip(credit, -1), axis=-1), -1)
    assert abs(log).max() < 300
    retained = law[:, 0] + law[:, 2]
    joint = retained + np.einsum("akti,tiy->akty", np.exp(log), live)
    return joint[..., 1] / joint.sum(-1)


def prepare(folder):
    prev = previous.load()
    with np.load(trial.PATH, allow_pickle=False) as f:
        scores = f["contrast"]
    _, x = trial.timing.read()
    law = x.numpy().reshape(384, 64, 3, 2)
    mix, base = timed.inputs()
    weights = timed.ratios(mix)
    signals = np.zeros((384, 64))
    checks = np.zeros_like(signals, bool)
    out = np.empty((5, 5, 384, 64))
    counts = np.zeros((5, 3), int)
    seconds = 0.0
    for g, row in enumerate(timed.timing.prior.records(folder, 4, 16)):
        start = perf_counter()
        e, checked = evidence(row, mix, law[g])
        seconds += perf_counter() - start
        checks[g] = checked
        signals[g] = e
        idle, paths, _ = study.split.review.spans(row)
        live = trial.active(timed.adjust(idle, paths, weights)[1])
        d = scores[:, g]
        keep = policy(d, e, checked)
        out[:, :, g] = forecast(law[g], live, d, keep)
        # Count positive support, withdrawal and re-admission of past writes.
        used = keep[:, 4]
        first = np.maximum.accumulate(used, axis=1)
        counts[:, 0] += used.any(axis=1).sum(-1)
        counts[:, 1] += (used[:, :-1] & ~used[:, 1:]).sum((1, 2))
        counts[:, 2] += (first[:, :-1] & ~used[:, :-1] & used[:, 1:]).sum((1, 2))
        if g % 32 == 0:
            original = np.broadcast_to(np.tri(64, dtype=bool), keep[:, 0:1].shape)
            ref = forecast(law[g], live, d, original)[:, 0]
            for i, m in enumerate(trial.READERS):
                np.testing.assert_allclose(
                    ref[i], prev[m]["live"].reshape(384, 64)[g], rtol=0, atol=1e-12
                )
            zero = forecast(law[g], live, d * 0, keep)
            np.testing.assert_allclose(
                zero,
                np.broadcast_to(base.reshape(384, 64)[g], zero.shape),
                rtol=0,
                atol=1e-12,
            )
            undo = d.copy()
            undo[:, 31] = 0
            revoked = forecast(law[g], live, undo, policy(undo, e, checked))
            np.testing.assert_array_equal(revoked[:, :, :31], out[:, :, g, :31])
            np.testing.assert_allclose(
                revoked[:, 0, 31], out[:, 4, g, 31], atol=1e-12, rtol=0
            )
            undo[:, 31] = d[:, 31]
            np.testing.assert_array_equal(
                forecast(law[g], live, undo, policy(undo, e, checked)), out[:, :, g]
            )
        if g % 96 == 95:
            print(g + 1, seconds, flush=True)
    assert g == 383 and 0 <= out.min() <= out.max() <= 1
    return {
        "predictions": out.reshape(5, 5, *base.shape),
        "evidence": signals,
        "checked": checks,
        "counts": counts,
        "names": np.array(MODES),
        "readers": np.array(trial.READERS),
        "source": np.array(previous.LOCK),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    values = prepare(parser.parse_args().folder)
    trial.prior.trial.freeze(PATH, values)
    print(values["counts"])
