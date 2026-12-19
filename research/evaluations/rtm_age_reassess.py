"""R1071. Reappraise a noisy individual confirmation using later non-target evidence."""

import numpy as np
import rtm_age_filter as age
import rtm_age_subsets as replay
import torch

b, source, score = replay.b, replay.source, replay.score
ROOT = score.root
PATH = ROOT / "rtm-autoresearch-1071-forecasts.json.gz"
EVAL = "4345922310fc892eb88159e672c29d3c2b3282ee63f0655e996c9a365083894e"
LOCK = "c029c32524cb7c44b715a93a27752eeee7ccd126d410a2ca06aae5ffdc249518"
RATE = 4 / 49


def single(args, error=0.01, omit=None):
    first, prior, rows, ledger, h = args
    visible = {t: r for t, r in ledger.items() if t != omit and r is not None}
    normal = np.empty((1, len(rows)))
    z = age.filter_age(first, prior, rows, visible, error, h, evidence_out=normal)
    if omit is not None and ledger[omit] is not None:
        normal[0, omit] *= 0.5
    return z[0, :, :, 1].sum(-1).clip(0, 1), np.cumsum(np.log(normal[0]))


def paths(args, rate=RATE):
    ledger = args[3]
    steps = sorted(ledger)
    assert 0 <= rate * len(steps) < 1
    p, logs = map(
        np.stack, zip(*(single(args, omit=t) for t in [None, *steps]), strict=True)
    )
    prior = np.r_[1 - rate * len(steps), np.full(len(steps), rate)]
    w = prior[:, None] * np.exp(logs - logs.max(0))
    w /= w.sum(0)
    for i, t in enumerate(steps, 1):
        assert np.array_equal(logs[i, :t], logs[0, :t])
        assert np.array_equal(p[i, :t], p[0, :t])
    return prior, p, w


def cases(indices):
    h, _ = source.learn()
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    items, key = replay.trial.load()
    proof = b.fresh.read(source.PATH)
    assert score.digest(proof) == score.SOURCE and key == proof["pairedSource"]
    np.testing.assert_array_equal(h, proof["rates"])
    raw = b.fresh.read(replay.audit.inputs.PATH)
    assert score.digest(raw) == proof["mixedSource"] == replay.audit.observations
    for i in indices:
        if i < 16:
            v = replay.trial.versions[i]
            entry = items[str(v)]
            j, n, active = i % 4, 1, replay.trial.rep.active
        else:
            v = replay.audit.versions[i - 16]
            entry = raw["entries"][str(v)]
            j, n, active = i - 12, 2, replay.audit.transfer.active
        with active(v):
            gen = source.plan.select.initial_states(
                weights, entry, j, [True] * (16 * n), n
            )
            count = 0
            for g, (initial, rows, ledger) in enumerate(gen):
                if not entry["matched"][g]:
                    continue
                state = source.plan.select.state(initial)
                assert state.error == 0.01 and len(ledger) == 8 and len(rows) == 64
                first = (state.fixed + state.waiting).numpy()
                prior = state.entry.sum(0)[0].numpy()
                data = [
                    (o.numpy(), base.numpy(), point, r) for o, base, point, r in rows
                ]
                yield (i, count), (first, prior, data, ledger, h[3:])
                count += 1
            assert count == 8 * n


def prepare():
    assert b.decoder.sha256_file(replay.PATH) == EVAL
    with np.load(replay.PATH, allow_pickle=False) as raw:
        ref, steps = raw["p"], raw["steps"]
        assert str(raw["source"]) == score.SOURCE
    predictions = []
    posterior = []
    maxgap = 0.0
    for j, ((i, count), args) in enumerate(cases(range(20))):
        assert j == (8 * i if i < 16 else 128 + 16 * (i - 16)) + count
        np.testing.assert_array_equal(sorted(args[3]), steps[j])
        prior, p, w = paths(args)
        outputs = {
            "reassess": (w * p).sum(0),
            "fixedTrust": prior @ p,
            "lagTrust": (np.c_[prior, w[:, :-1]] * p).sum(0),
        }
        for k, r in (("noise05", 0.05), ("noise125", 0.125), ("ignoreAll", 0.5)):
            outputs[k] = single(args, r)[0]
        table = np.vstack([p, outputs["ignoreAll"]])
        maxgap = max(
            maxgap,
            float(abs(table - ref[j, np.r_[255, 255 - (1 << np.arange(8)), 0]]).max()),
        )
        assert maxgap < 1e-10
        predictions.append(np.stack(list(outputs.values())).clip(0, 1))
        posterior.append(w)
    assert len(predictions) == 192
    return {
        "run": 1071,
        "source": EVAL,
        "maxGap": maxgap,
        "steps": steps.tolist(),
        "posterior": np.stack(posterior).tolist(),
        "forecasts": {
            k: v.tolist()
            for k, v in zip(
                outputs, np.stack(predictions).transpose(1, 0, 2), strict=True
            )
        },
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(score.digest(doc), doc["maxGap"])
