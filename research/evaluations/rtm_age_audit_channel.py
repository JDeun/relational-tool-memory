"""R1545. Evaluate both received bits before consulting the original confirmation."""

import numpy as np
import rtm_age_audit_seal as seal
import torch

f = seal.forecasts
study = f.study
full = study.full
PATH = seal.root / "rtm-autoresearch-1545-channel.json.gz"
EPS = 1 / 16


def reliability(pi, error=EPS):
    true = (1 - error) * pi
    return true / (true + error * (1 - pi))


def mixture(yes, weight):
    return yes * weight + yes[..., ::-1] * (1 - weight)


def policies(p, answers, pi, t):
    assert answers.shape == pi.shape == (*p.shape, 2)
    q = reliability(pi)
    prior = np.broadcast_to(p[..., None], q.shape)
    arrival = q[np.arange(len(q)), t][:, None]
    live = np.arange(p.shape[1])[None, :, None] >= t[:, None, None]
    out = {
        "revised": mixture(answers, q),
        "noCheck": prior,
        "received": answers,
        "opposite": answers[..., ::-1],
        "fixed": mixture(answers, 1 - EPS),
        "arrival": mixture(answers, arrival),
        "ignoreLow": np.where(q < 0.5, prior, answers),
        "reverseLow": np.where(q < 0.5, answers[..., ::-1], answers),
        "rare": mixture(answers, reliability(pi, 0.01)),
        "frequent": mixture(answers, reliability(pi, 0.2)),
    }
    return {k: np.where(live, v, prior) for k, v in out.items()}


def marginal(args):
    steps = sorted(args[3])
    paths = [full.single(args, omit=u) for u in (None, *steps)]
    prior = np.r_[1 - full.RATE * len(steps), np.full(len(steps), full.RATE)]
    pred, log = map(np.stack, zip(*paths, strict=True))
    log = log + np.log(prior)[:, None]
    norm = np.logaddexp.reduce(log, axis=0)
    return (np.exp(log - norm) * pred).sum(0), norm


def episode(args, t):
    first, prior, rows, ledger, h = args
    assert t in ledger and len(ledger) == 8
    p = study.compact(args)[0].clip(0, 1)
    logs, ys, independent = [], [], []
    for bit in range(2):
        observed = list(rows)
        observed[t] = study.condition(rows[t], bit, 0.001)
        v, log = marginal((first, prior, observed, ledger, h))
        logs.append(log)
        ys.append(v)
        independent.append(study.update(args, t, bit, 0.001 + 0.998 * EPS))
    logs = np.stack(logs, 1)
    pi = np.exp(logs - np.logaddexp.reduce(logs, axis=1)[:, None])
    answers = np.stack(ys, 1).clip(0, 1)
    np.testing.assert_allclose(pi[:t], 0.5, rtol=0, atol=1e-12)
    np.testing.assert_allclose((pi * answers).sum(1), p, rtol=0, atol=1e-9)
    gap = np.max(abs(mixture(answers, reliability(pi)) - np.stack(independent, 1)))
    assert gap < 1e-9, gap
    answers[:t] = p[:t, None]
    pi[:t] = 0.5
    return p, answers, pi, t, gap


def examples(training):
    if training:
        # The first panel interleaves two versions of each history.
        order = np.arange(128).reshape(2, 2, 4, 8).transpose(0, 2, 3, 1).flatten()
        examples = list(full.cases(range(20)))
        for i in np.r_[order, np.arange(128, 192)]:
            args = examples[i][1]
            yield args, seal.plan.choice(0, args)["step"]
    else:
        h, _ = seal.plan.panel.source.learn()
        weights = seal.b.decoder.RevisionWeights.load(seal.b.decoder.plan.WEIGHTS)
        doc = seal.b.fresh.read(seal.plan.PLAN)
        assert seal.digest(doc) == seal.signed.LOCK
        for item in doc["entries"]:
            for (j, args), c in zip(
                seal.plan.cases(weights, item, h), item["choices"], strict=True
            ):
                assert c == seal.plan.choice(j, args)
                yield args, c["step"]


def prepare(training):
    rows = []
    for args, t in examples(training):
        rows.append(episode(args, t))
        if len(rows) % 32 == 0:
            print("training" if training else "evaluation", len(rows), flush=True)
    assert len(rows) == (192 if training else 128)
    p, answers, pi, t, gap = map(np.stack, zip(*rows, strict=True))
    out = {
        "baseline": p.tolist(),
        "answers": answers.tolist(),
        "pi": pi.tolist(),
        "steps": t.tolist(),
        "maxError": float(gap.max()),
    }
    if not training:
        out["predictions"] = {
            k: v.tolist() for k, v in policies(p, answers, pi, t).items()
        }
    return out


def run():
    return {
        "run": 1545,
        "plan": seal.signed.LOCK,
        "trainingSource": seal.review.INPUTS,
        "held": prepare(False),
        "train": prepare(True),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    result = run()
    seal.b.fresh.write(PATH, result)
    print(seal.sha(PATH))
