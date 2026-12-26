"""R1791. Construct paired transmission labels at the first seven distinct receipts."""

import numpy as np
import rtm_age_panel_seal as seal
import rtm_trust_cause_early as early
import rtm_trust_cause_reply_pairs as pairs
import torch

root, b, panel = seal.root, seal.b, seal.panel
PATH = root / "rtm-autoresearch-1791-receipts.npz"


def first_panel():
    doc, items, _, base = seal.inputs()
    h, train = panel.source.learn()
    training = b.fresh.read(panel.fixed.direct.data.PATH)
    assert doc["training"] == seal.digest(training) == panel.fixed.direct.SOURCE
    assert training["training"] == train
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    select = panel.source.plan.select
    records = []
    for i, item in enumerate(items):
        with panel.fresh.active(item["version"]):
            gen = select.initial_states(weights, item, i, item["matched"], 2)
            for j, (initial, obs, ledger) in enumerate(gen):
                state = select.state(initial)
                args = (
                    (state.fixed + state.waiting).numpy(),
                    state.entry.sum(0)[0].numpy(),
                    [(v.numpy(), c.numpy(), p, w) for v, c, p, w in obs],
                    state.error,
                )
                records.append(pairs.replay(args, ledger, h[3:4], base[i, j]))
        assert len(records) == 32 * (i + 1)
        print(item["version"], len(records), flush=True)
    latest, z, q = map(np.stack, zip(*records, strict=True))
    return latest, z.swapaxes(0, 1), q.swapaxes(0, 1), items


def extract(latest, z, q):
    n, t = latest.shape
    assert t == 64 and z.shape == (3, n, t, 4, 2) and q.shape == (2, n, t)
    check = latest == np.arange(t)
    assert (check.sum(-1) == 8).all()
    step = np.nonzero(check)[1].reshape(n, 8)[:, :7]
    assert (np.diff(step, axis=1) > 0).all()
    rows = np.arange(n)[:, None]
    joint = z[:, rows, step].reshape(3, n, 7, 8)
    weight = q[:, rows, step]
    np.testing.assert_allclose(weight.sum(0), 1, rtol=0, atol=1e-10)
    np.testing.assert_allclose(
        (weight[..., None] * joint[:2]).sum(0), joint[2], rtol=0, atol=1e-10
    )
    assert min(weight.min(), joint.min()) >= 0
    np.testing.assert_allclose(joint.sum(-1), 1, atol=1e-10, rtol=0)
    return step, joint, weight


def encode(received, masked):
    assert received.shape == masked.shape and received.shape[-1] == 8
    d = received - masked
    norm = np.linalg.norm(d, axis=-1, keepdims=True)
    return np.concatenate(
        [
            np.sign(d) * np.sqrt(abs(d)),
            np.log(np.maximum(norm, 1e-12)) / 8,
            np.ones_like(norm),
            masked,
        ],
        -1,
    )


def prepare():
    train = early.read(True)
    latest = np.maximum.accumulate(np.where(train[0], np.arange(64), -1), axis=1)
    steps, z, w = extract(latest, train[4], train[2])
    doc = {"trainSteps": steps, "train": z, "trainWeight": w}
    sources = []
    first = first_panel()
    current = early.read()
    recent = np.maximum.accumulate(np.where(current[0], np.arange(64), -1), axis=1)
    new = b.fresh.read(early.seal.panel.OBS)
    with np.load(early.seal.panel.PATH, allow_pickle=False) as f:
        assert str(f["source"]) == seal.digest(new)
    seen = set()
    for key, (latest, z, q, items) in zip(
        ("old", "new"),
        (first, (recent, current[4], current[2], new["entries"])),
        strict=True,
    ):
        ids = [a for item in items for a in panel.attempts(item)]
        assert len(set(ids)) == len(ids) == 16384 and seen.isdisjoint(ids)
        seen.update(ids)
        sources.append(seal.digest(sorted(ids)))
        steps, joint, weights = extract(latest, z, q)
        matched = np.array([v["matched"] for v in items], dtype=bool)
        assert (
            matched.shape == (8, 32) and (matched.reshape(8, 2, 16).sum(-1) == 8).all()
        )
        doc[key + "Steps"] = steps
        doc[key] = joint
        doc[key + "Weight"] = weights
        doc[key + "Matched"] = matched.ravel()
    doc["sources"] = np.array(sources)
    return doc


if __name__ == "__main__":
    torch.set_num_threads(1)
    pairs.base.save(prepare(), PATH)
