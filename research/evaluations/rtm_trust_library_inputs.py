"""R1294. Cross-fit transition tables, keeping the original signed evidence fixed."""

import sys

import numpy as np
import rtm_age_direct as old
import rtm_trust_library_read as read
import torch

lib, b, digest = read.lib, read.b, read.digest
source = lib.source
LOCK = "94215b238dfff04bde718b76243f656645ef49006e9fbb24e583b5d9b9ad6cc6"
PATH = old.root / "rtm-autoresearch-1294-inputs.json.gz"


def paired(frozen, linked):
    assert frozen.shape == linked.shape and frozen.shape[-3:] == (64, 4, 2)
    np.testing.assert_array_equal(frozen[..., 0, :, :], linked[..., 0, :, :])
    z = np.stack([frozen, linked], -3)
    assert z.min() >= 0
    np.testing.assert_allclose(z.sum((-2, -1)), 1, atol=1e-10, rtol=0)
    return z.reshape(-1, 64, 16) / 2


def tables(doc, i):
    a, l, p = (np.asarray(doc[k]) for k in ("a", "likelihood", "prior"))
    keep = np.arange(32) // 8 != i
    t, _ = lib.learn(a[keep], l[keep], p)
    return {k: t[k] for k in ("frozen", "linked")}


def prepare():
    baseline = b.fresh.read(old.data.PATH)
    doc = b.fresh.read(lib.PATH)
    ref = b.fresh.read(read.PATH)
    assert (
        digest(baseline) == old.SOURCE
        and digest(doc) == read.LOCK
        and digest(ref) == LOCK
    )
    run = source.plan.run
    archive, key = run.published()
    visible, phase, check = source.prior.teacher.pairing()
    assert key == check == baseline["training"] == doc["source"]
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    select = source.plan.select
    folds = [tables(doc, i) for i in range(4)]
    train = np.empty((2, 8, 8, 64, 16))
    for i, v in enumerate(run.versions):
        item = archive["entries"][str(v)]
        h = old.data.schedule(phase, i % 4)
        assert digest(h.tolist()) == baseline["folds"][i]["schedule"]
        at = []
        with run.twins.active(v):
            for g, (initial, rows, ledger) in enumerate(
                select.initial_states(weights, item, i, [True] * 32, 2)
            ):
                if not item["matched"][g]:
                    continue
                state = select.state(initial)
                assert len(rows) == 64 and len(ledger) == 8 and state.error == 0.01
                first = (state.fixed + state.waiting).numpy()
                prior = state.entry.sum(0)[0].numpy()
                obs = [(o.numpy(), c.numpy(), p, w) for o, c, p, w in rows]
                mass, _ = read.read((first, prior, obs, ledger, h[3:]), folds[i % 4])
                at.append(paired(**mass)[0])
        train[:, i] = np.stack(at).reshape(2, 8, 64, 16)
        print(v, file=sys.stderr, flush=True)
    twins = train.reshape(2, 2, 4, 8, 64, 16)
    np.testing.assert_allclose(
        twins[:, 0][~visible], twins[:, 1][~visible], atol=1e-12, rtol=0
    )
    train = train.reshape(128, 64, 16)
    z = ref["states"]
    raw = paired(np.array(z["frozen"]), np.array(z["linked"]))
    x = (
        raw[:128]
        .reshape(2, 2, 4, 8, 64, 16)
        .transpose(0, 2, 3, 1, 4, 5)
        .reshape(128, 64, 16)
    )
    test = np.concatenate([x, raw[128:]])
    for k, a in (("train", train), ("held", test)):
        np.testing.assert_allclose(
            a[..., :8], np.array(baseline[k]["x"])[..., 8:], atol=1e-10, rtol=0
        )
        np.testing.assert_array_equal(a[:, 0, :8], a[:, 0, 8:])
    return {
        "run": 1294,
        "source": LOCK,
        "training": read.LOCK,
        "baseline": old.SOURCE,
        "tables": [digest(t["linked"].tolist()) for t in folds],
        "bridges": baseline["bridges"],
        "order": baseline["order"],
        "train": {"x": train.tolist(), "y": baseline["train"]["y"]},
        "held": {"x": test.tolist()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    record = prepare()
    if not PATH.exists():
        b.fresh.write(PATH, record)
    assert b.fresh.read(PATH) == record
    print(digest(record))
