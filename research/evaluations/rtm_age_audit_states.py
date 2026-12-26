"""R1554. Reconstruct four causal states on both receipt paths, with no target labels."""

import numpy as np
import rtm_age_audit_trust as train
import torch

seal, channel = train.seal, train.channel
full = channel.full
PATH = seal.root / "rtm-autoresearch-1554-states.json.gz"


def state(args, t, bit):
    first, prior, rows, ledger, h = args
    observed = list(rows)
    observed[t] = channel.study.condition(rows[t], bit, 0.001)
    states, logs = [], []
    assert len(ledger) == 8 and t in ledger
    for omit in (None, *sorted(ledger)):
        visible = {i: v for i, v in ledger.items() if i != omit and v is not None}
        z = np.empty((1, len(rows)))
        states.append(
            full.age.filter_age(
                first, prior, observed, visible, 0.01, h, evidence_out=z
            )[0]
        )
        if omit is not None and ledger[omit] is not None:
            z[0, omit] *= 0.5
        logs.append(np.log(z[0]).cumsum())
    prior = np.r_[1 - 8 * full.RATE, np.full(8, full.RATE)]
    log = np.stack(logs) + np.log(prior)[:, None]
    norm = np.logaddexp.reduce(log, axis=0)
    weight = np.exp(log - norm)
    return np.einsum("kt,ktij->tij", weight, np.stack(states)), norm


def mix(states, pi):
    q = channel.reliability(pi)[..., None, None]
    return q * states + (1 - q) * np.flip(states, axis=-3)


def verify(states, pi, block):
    assert states.shape == (*pi.shape, 4, 2)
    assert states.min() >= 0 and np.isfinite(states).all()
    assert (pi > 0).all() and (pi < 1).all()
    np.testing.assert_allclose(states.sum((-1, -2)), 1, rtol=0, atol=1e-10)
    answers = states[..., 1].sum(-1)
    steps = np.asarray(block["steps"])
    pre = np.arange(64)[None, :] < steps[:, None]
    np.testing.assert_array_equal(states[:, :, 0][pre], states[:, :, 1][pre])
    revised = mix(states, pi)[..., 1].sum(-1)
    reference = channel.policies(
        np.asarray(block["baseline"]),
        np.asarray(block["answers"]),
        np.asarray(block["pi"]),
        steps,
    )["revised"]
    errors = {
        "pi": float(abs(pi - block["pi"]).max()),
        "answers": float(abs(answers - block["answers"]).max()),
        "revised": float(abs(revised - reference).max()),
        "baseline": float(abs((answers * pi).sum(-1) - block["baseline"]).max()),
    }
    assert max(errors.values()) < 1e-9, errors
    return errors


def prepare(block, training):
    rows, probs = [], []
    for (args, t), step in zip(channel.examples(training), block["steps"], strict=True):
        assert t == step
        pair, logs = (
            np.stack(x, axis=1)
            for x in zip(*(state(args, t, b) for b in range(2)), strict=True)
        )
        pi = np.exp(logs - np.logaddexp.reduce(logs, axis=1)[:, None])
        rows.append(pair)
        probs.append(pi)
        if len(rows) % 32 == 0:
            print(training, len(rows), flush=True)
    states, pi = np.stack(rows), np.stack(probs)
    errors = verify(states, pi, block)
    print(errors, flush=True)
    return {"states": states.tolist(), "pi": pi.tolist(), "errors": errors}


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    data = train.score.stress.study.read(channel.PATH, train.SOURCE)
    doc = {
        "run": 1554,
        "source": train.SOURCE,
        "train": prepare(data["train"], True),
        "held": prepare(data["held"], False),
    }
    seal.b.fresh.write(PATH, doc)
    assert seal.b.fresh.read(PATH) == doc
    print(seal.sha(PATH))
