"""R1625. Only live changes use the temporary rule. Expire their score at return."""

import argparse
from pathlib import Path

import numpy as np
import rtm_carry_fault_score as prior
import torch

study, b = prior.study, prior.b
timing = study.timing.trial
PATH = prior.trial.PATH.with_name("rtm-autoresearch-1625-rule.npz")
MODES = ("live", "current", "history", "average", "retain")
READERS = study.READERS[:-1]


def signals():
    data, x = timing.read()
    prev, now = timing.canonical.update.fit.inputs(data["sets"][4:], "cpu")
    u = timing.canonical.update.direction(prev, now)
    frozen = b.fresh.read(timing.archive(1114))
    ref = b.fresh.read(timing.archive(1113))
    assert (
        timing.digest(frozen) == study.prior.LOCK
        and timing.digest(ref) == study.timing.LOCKS[1113]
    )
    _, base = study.timed.inputs()
    check = study.temporary(base)
    scores = []
    for m in study.split.MODELS:
        path = timing.root / f"rtm-autoresearch-1114-{m}.json.gz"
        assert b.decoder.sha256_file(path) == frozen["proofs"][m]["sha256"]
        raw = b.fresh.read(path)
        expected = b.fresh.read(timing.root / f"rtm-autoresearch-903-{m}.json.gz")[
            "report"
        ]
        s, valid, ordinary = timing.engine.validate(raw, m, expected, run=1114)
        assert valid and ordinary and raw["orientation"] == u.tolist()
        scores.append(torch.from_numpy(s).reshape(-1, 3))
    for key, fn in (
        ("Linear", timing.canonical.base.linear),
        ("Bilinear", timing.canonical.base.bilinear),
    ):
        w = torch.tensor(
            ref["training"]["canonical" + key]["matrix"], dtype=torch.float32
        )
        s, v = timing.canonical.update.read(fn, prev, now, w)
        assert torch.equal(v, u)
        scores.append(s)
    values = []
    for j, s in enumerate(scores):
        np.testing.assert_allclose(
            timing.orientation.oriented(x, s, u, "cause"), check[j], rtol=0, atol=1e-12
        )
        values.append(timing.canonical.update.axes(s, u)[0].numpy())
    return x.numpy().reshape(384, 64, 3, 2), np.stack(values).reshape(5, 384, 64, 3)


def contrast(law, s):
    mass = law.sum(-1)
    a = mass[..., 0] + mass[..., 2]
    weights = np.divide(mass[..., 0], a, out=np.zeros_like(a), where=a > 0)
    assert abs(s).max() < 300
    score_a = np.log(weights * np.exp(s[..., 0]) + (1 - weights) * np.exp(s[..., 2]))
    return np.where(a > 0, s[..., 1] - score_a, 0.0)


def active(paths):
    n = len(paths)
    t = np.arange(n)
    # In a prefix ending at t all active intervals have right endpoint t.
    return paths[t, 0, :, t, :]


def predict(law, live, d):
    n = law.shape[0]
    t = np.arange(n)
    np.testing.assert_allclose(live.sum(1), law[:, 1], rtol=0, atol=1e-12)
    length = np.maximum(1, t[:, None] - t + 1)
    prefix = np.cumsum(d, axis=-1)
    sums = prefix[:, :, None] - np.pad(prefix[:, :-1], ((0, 0), (1, 0)))[:, None, :]
    current = np.broadcast_to(d[:, :, None], sums.shape)
    values = np.stack((sums, current, sums - current, sums / length), 1)
    assert abs(values).max() < 300
    retained = law[:, 0] + law[:, 2]
    joint = retained + np.einsum("akti,tiy->akty", np.exp(values), live)
    return joint[..., 1] / joint.sum(-1)


def prepare(folder):
    law, s = signals()
    d = contrast(law, s)
    assert not d[:, :, 0].any()
    mix, base = study.timed.inputs()
    weights = study.timed.ratios(mix)
    out = np.empty((5, 5, 384, 64))
    changed = np.zeros(5, int)
    for g, row in enumerate(study.timed.timing.prior.records(folder, 4, 16)):
        none, paths, _ = study.split.review.spans(row)
        idle, cells, _ = study.timed.adjust(none, paths, weights)
        live = active(cells)
        raw = d[:, g]
        z = predict(law[g], live, raw)
        out[:, :4, g] = z
        logs = np.zeros((len(raw), 64, 3))
        logs[..., 1] = raw
        out[:, 4, g] = study.timed.reference(row, mix, logs)
        removed = raw.copy()
        removed[:, 31] = 0
        rev = predict(law[g], live, removed)
        np.testing.assert_allclose(rev[:, :, :31], z[:, :, :31], rtol=0, atol=1e-12)
        np.testing.assert_allclose(rev[:, 0, 31], z[:, 2, 31], rtol=0, atol=1e-12)
        changed += abs(rev[:, 0, 31] - z[:, 0, 31]) > 1e-12
        removed[:, 31] = raw[:, 31]
        np.testing.assert_array_equal(predict(law[g], live, removed), z)
        if g % 32 == 0:
            ref = np.broadcast_to(base.reshape(384, 64)[g], z.shape)
            np.testing.assert_allclose(
                predict(law[g], live, raw * 0), ref, rtol=0, atol=1e-12
            )
            # An independent full-path computation checks expired-score retention.
            stream = np.zeros((5, 64, 2, 64))
            stream[:, :, 0, :] = raw[:, None, :] * np.tri(64)
            ref = study.split.review.predict(idle, cells, stream)
            np.testing.assert_allclose(ref, out[:, 4, g], rtol=0, atol=1e-12)
            modified = raw.copy()
            modified[:, 31:] = 0
            np.testing.assert_allclose(
                predict(law[g], live, modified)[:, :, :31],
                z[:, :, :31],
                rtol=0,
                atol=1e-12,
            )
        if g % 96 == 95:
            print(g + 1, flush=True)
    assert g == 383 and changed.min() > 0 and 0 <= out.min() <= out.max() <= 1
    np.testing.assert_allclose(
        out[..., 0],
        np.broadcast_to(base.reshape(384, 64)[:, 0], out[..., 0].shape),
        rtol=0,
        atol=1e-12,
    )
    return {
        "predictions": out.reshape(5, 5, *base.shape),
        "contrast": d,
        "names": np.array(MODES),
        "readers": np.array(READERS),
        "revoked": changed,
        "source": np.array(study.prior.LOCK),
        "direct": np.array(study.timing.LOCKS[1113]),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    values = prepare(parser.parse_args().folder)
    prior.trial.freeze(PATH, values)
    print(values["revoked"])
