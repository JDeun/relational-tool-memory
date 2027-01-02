"""R1073. Preserve both margins and expose only dependence on the suspect reply."""

import numpy as np
import rtm_age_compact as compact
import rtm_recheck_curve as previous
import torch

full, source = compact.full, compact.full.source
b, digest, root = full.b, full.score.digest, full.ROOT
LOCK = "e88b2c6c5dc88807f7437925f400e1d9a9e2ec2308ecc2160adccccf0dd1861d"
PATH = root / "rtm-autoresearch-1073-inputs.json.gz"


def pack(z):
    # U, F, Y. The R1055 readout places its positive group at indices 1 and 2.
    return z.reshape(-1, 4, 2)[:, [0, 2, 3, 1]].reshape(-1, 8)


def encode(z):
    suspect = z.sum((2, 3), keepdims=True)
    independent = suspect * z.sum(1, keepdims=True)
    independent[0] = z[0]
    independent[suspect[:, 1, 0, 0] == 0] = z[suspect[:, 1, 0, 0] == 0]
    for axes in (1, (2, 3)):
        np.testing.assert_allclose(
            independent.sum(axes), z.sum(axes), rtol=0, atol=1e-12
        )
    return np.concatenate([pack(independent), pack(z)], axis=1) / 2


def one(args):
    z = np.empty((64, 2, 2, 2))
    pred, u = compact.compact(args, joint_out=z)
    assert z.min() >= 0 and np.isfinite(z).all()
    np.testing.assert_allclose(z[..., 1].sum((1, 2)), pred, rtol=0, atol=1e-12)
    np.testing.assert_allclose(z[:, 1].sum((1, 2)), u, rtol=0, atol=1e-12)
    x = encode(z)
    np.testing.assert_array_equal(x[: min(args[3]), :8], x[: min(args[3]), 8:])
    return x


def training(base):
    run = source.plan.run
    archive, key = run.published()
    visible, phase, k = source.prior.teacher.pairing()
    assert k == key == base["training"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    train = np.empty((2, 8, 8, 64, 16))
    for i, v in enumerate(run.versions):
        rates = previous.data.schedule(phase, i % 4)
        assert digest(rates.tolist()) == base["folds"][i]["schedule"]
        entry = archive["entries"][str(v)]
        j = 0
        with run.twins.active(v):
            for g, (initial, rows, ledger) in enumerate(
                source.plan.select.initial_states(weights, entry, i, [True] * 32, 2)
            ):
                if not entry["matched"][g]:
                    continue
                state = source.plan.select.state(initial)
                assert state.error == 0.01 and len(ledger) == 8
                first = (state.fixed + state.waiting).numpy()
                prior = state.entry.sum(0)[0].numpy()
                data = [(o.numpy(), a.numpy(), bit, r) for o, a, bit, r in rows]
                train[j // 8, i, j % 8] = one((first, prior, data, ledger, rates[3:]))
                j += 1
        assert j == 16
    pair = train.reshape(2, 2, 4, 8, 64, 16)
    np.testing.assert_allclose(
        pair[:, 0][~visible], pair[:, 1][~visible], atol=1e-12, rtol=0
    )
    return train.reshape(128, 64, 16)


def prepare():
    base = previous.earlier()
    old = b.fresh.read(full.PATH)
    assert digest(old) == full.LOCK
    train = training(base)
    raw = np.stack([one(args) for _, args in full.cases(range(20))])
    np.testing.assert_allclose(
        2 * raw[..., 9::2].sum(-1), old["forecasts"]["reassess"], atol=1e-10, rtol=0
    )
    mask = np.arange(64)[None, None, :] >= np.asarray(old["steps"])[..., None]
    u = (np.asarray(old["posterior"])[:, 1:] * mask).sum(1)
    np.testing.assert_allclose(2 * raw[..., 10:14].sum(-1), u, atol=1e-10, rtol=0)
    pair = raw[:128].reshape(2, 2, 4, 8, 64, 16).transpose(0, 2, 3, 1, 4, 5)
    held = np.concatenate([pair.reshape(128, 64, 16), raw[128:]])
    return {
        "run": 1073,
        "source": full.LOCK,
        "training": previous.direct.old.SOURCE,
        "order": base["order"],
        "bridges": base["bridges"],
        "train": {"x": train.tolist(), "y": base["train"]["y"]},
        "held": {"x": held.tolist()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    assert not PATH.exists()
    doc = prepare()
    b.fresh.write(PATH, doc)
    print(digest(doc))
