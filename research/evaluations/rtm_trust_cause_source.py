"""R1752. Refit no parameters. Distinguish upstream check noise from transmission."""

from unittest.mock import patch

import numpy as np
import rtm_trust_cause_stop_frozen as reader
import torch

panel = reader.panel
engine = panel.prev.panel
age = engine.source.age
PATH = reader.root / "rtm-autoresearch-1752-source.npz"
ORIGINAL = 0.01
REVISED = 0.05


def transform(q, z, rate=REVISED):
    assert ORIGINAL <= rate <= 0.5
    a = (rate - ORIGINAL) / (1 - 2 * ORIGINAL)
    w = (1 - a) * q + a * q[::-1]
    num = q[..., None, None] * z[:2]
    out = z.copy()
    np.divide(
        (1 - a) * num + a * num[::-1],
        w[..., None, None],
        out=out[:2],
        where=w[..., None, None] > 0,
    )
    return w, out


def replay(args, ledger, h, mode):
    first, prior, rows = args
    steps = sorted(ledger)
    assert len(steps) == 8 and len(rows) == 64

    def run(end, answers):
        ev = np.empty((1, end))
        v = age.filter_age(
            first, prior, rows[:end], answers, REVISED, h, evidence_out=ev
        )[0]
        return v, ev[0]

    ref, _ = run(64, {})
    z = np.stack([ref] * 3)
    q = np.zeros((2, 64))
    decode = age.decode
    for t, end in zip(steps, steps[1:] + [64], strict=True):
        prefix = {s: ledger[s] for s in steps if s < t}

        def channel(row, confirmed, error, t=t):
            return decode(
                row, confirmed, error if mode == "all" or row is rows[t] else ORIGINAL
            )

        with patch.object(age, "decode", channel):
            states, ev = zip(
                *(
                    run(end, a)
                    for a in (
                        prefix | {t: ledger[t]},
                        prefix | {t: 1 - ledger[t]},
                        prefix,
                    )
                ),
                strict=True,
            )
        z[:, t:end] = np.stack(states)[:, t:end]
        q[:, t:end] = panel.prev.pairs.mixture(np.stack(ev)[:, t:end], z[:, t:end])
    return q, z


def prepare():
    source, data = reader.inputs()
    assert (
        reader.sha(panel.PATH)
        == "208afe780e21a0aecdd4b0cf48dc5cc4c646ddac7f58c27f64ace853ffa01e76"
    )
    h, key = engine.source.learn()
    assert key == panel.b.fresh.read(engine.fixed.direct.data.PATH)["training"]
    weights = panel.b.decoder.RevisionWeights.load(panel.b.decoder.plan.WEIGHTS)
    select = engine.source.plan.select
    q, z = transform(data[2], data[4])
    errors = np.zeros(2)
    full = []
    for i, item in enumerate(source["entries"]):
        with panel.fresh.active(item["version"]):
            gen = select.initial_states(weights, item, i, item["matched"], 2)
            for initial, obs, ledger in gen:
                j = len(full)
                model = select.state(initial)
                assert model.error == ORIGINAL
                assert sorted(ledger) == np.flatnonzero(data[0][j]).tolist()
                args = (
                    (model.fixed + model.waiting).numpy(),
                    model.entry.sum(0)[0].numpy(),
                    [(a.numpy(), b.numpy(), p, r) for a, b, p, r in obs],
                )
                w, v = replay(args, ledger, h[3:4], "latest")
                errors = np.maximum(
                    errors, [abs(w - q[:, j]).max(), abs(v - z[:, j]).max()]
                )
                assert max(errors) < 1e-10, errors
                full.append(replay(args, ledger, h[3:4], "all"))
        assert len(full) == (i + 1) * 32
        print(item["version"], errors, flush=True)
    w, v = [np.stack(seq, axis=1) for seq in zip(*full, strict=True)]
    before = np.cumsum(data[0], axis=1) <= 1
    np.testing.assert_allclose(z[:, before], v[:, before], rtol=0, atol=1e-10)
    return {
        "source": np.array(reader.sha(panel.PATH)),
        "rate": np.array([ORIGINAL, REVISED]),
        "error": errors,
        "names": np.array(["latest", "all"]),
        "weight": np.stack([q, w]),
        "joint": np.stack([z, v]),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    reader.early.seal.hist.noise.pairs.base.save(prepare(), PATH)
