"""R3163–3167. Two delayed verified bits on the R3086 signed observation histories."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_delivery_mixture as mix
import rtm_carry_online_current_increment_trial as trial
import rtm_carry_online_current_prefix as prefix
import torch

seal = trial.seal
frozen = seal.frozen
panel = seal.panel
ref = frozen.evidence.ref
SOURCE = "bc2f0754aad4d825475ecb7f949b9e4661f9a14d24ea29c4615b3cdcc002db1a"
PATH = seal.SEAL.with_name("rtm-autoresearch-3167-second.npz")
N = 6
DEPTH = 2
IDS = np.arange(N)
WEIGHTS = mix.priors()[-1]


def objective(w, probs, errors, skip):
    # One row per received prefix. No future probabilities or second answers.
    norm = w / w.sum(-1, keepdims=True)
    wrong = (errors[:, None, :] >> IDS[None, :, None]) & 1
    branches = np.stack((1 - wrong, wrong), axis=2) * norm[:, None, None, :]
    mass = branches.sum(-1)
    hit = branches @ probs
    valid = IDS[None, :] != skip[:, None]
    assert mass[valid].min() > 0
    q = np.divide(hit, mass, out=np.zeros_like(hit), where=mass > 0)
    e = mass[:, :, 1]
    reduction = e * (1 - e) * (q[:, :, 1] - q[:, :, 0]) ** 2
    mean = norm @ probs
    alt = (mass * (q - mean[:, None, None]) ** 2).sum(-1)
    assert abs(reduction - alt).max() < 1e-12
    packed = np.stack((e, q[:, :, 0], q[:, :, 1], reduction), -1)
    return np.where(valid[..., None], packed, 0.0)


def row(raw, steps, received, flips, first, b, one):
    # All six interventions are replayed for evaluation, including a no-op
    # duplicate to check that conditioning on the same record is idempotent.
    assert first.shape == (2, 9) and first.min() >= 0 and first.max() < 4
    counts = 1 << np.searchsorted(steps, np.arange(64), side="right")
    starts = counts.cumsum() - counts
    out = np.broadcast_to(one[:, :, None, :], (2, 9, N, 64)).copy()
    which = first.ravel()
    first_error = (np.tile(flips, 2) >> which) & 1
    audit = []
    for seen in range(N, 9):
        k = 1 << seen
        t = np.flatnonzero(counts == k)
        ids = np.arange(k)
        log, probs = raw[:, starts[t] + ids[:, None]]
        mass = np.exp(log - log.max(0))
        hit = mass * probs
        errors = (np.tile(received, 2)[:, None] % k) ^ ids
        prior = WEIGHTS.reshape(-1, k).sum(0)[errors]
        match = ((errors >> which[:, None]) & 1) == first_error[:, None]
        w = prior * match
        base = (prior @ hit) / (prior @ mass)
        early = (w @ hit) / (w @ mass)
        audit.extend(
            [
                abs(base - np.tile(b[:, t], (2, 1))).max(),
                abs(early - one[..., t].reshape(18, -1)).max(),
            ]
        )
        if seen == N:
            assert t[0] == steps[N - 1]
            grid = objective(w * mass[:, 0], probs[:, 0], errors, which)
            blind = objective(prior * mass[:, 0], probs[:, 0], errors, which)
        # The only additional information admitted after arrival is one bit.
        late = t >= steps[N - 1] + DEPTH
        if not late.any():
            continue
        second = (errors[:, None, :] >> IDS[None, :, None]) & 1
        truth = (np.tile(flips, 2)[:, None] >> IDS) & 1
        pair = w[:, None, :] * (second == truth[:, :, None])
        den = pair @ mass[:, late]
        assert den.min() > 0
        pred = (pair @ hit[:, late]) / den
        out[..., t[late]] = pred.reshape(2, 9, N, -1)
        audit.append(abs(pred[np.arange(18), which] - early[:, late]).max())
    assert max(audit) < 1e-11 and np.isfinite(out).all()
    return grid.reshape(2, 9, N, 4), blind.reshape(2, 9, N, 4), out, max(audit)


def inputs():
    assert seal.sha(seal.SEAL) == SOURCE
    manifest = json.loads(seal.SEAL.read_text())
    for path in (
        panel.PATH,
        frozen.data.PATH,
        frozen.PATH,
        panel.b.decoder.plan.WEIGHTS,
    ):
        assert (
            seal.sha(path)
            == manifest["files"][str(path.resolve().relative_to(seal.REPO))]
        )
    with np.load(frozen.data.PATH) as d, np.load(frozen.PATH) as f:
        frozen.data.verify(d)
        steps, flips, base = d["steps"], d["flips"], d["base"]
        stop, first = f["stop"], f["choices"]
        h, p = np.indices(flips.shape)
        when = steps[h, stop] + DEPTH
        assert (when <= steps[None, :, N - 1, None]).all()
        one = np.where(
            np.arange(64) >= when[..., None], d["verified"][h, p, first], base
        )
        np.testing.assert_array_equal(base, f["forecast"][:, -1][0])
    return steps, flips, base, stop, first, one


def collect(source, steps, flips, base, first, one):
    result = []
    for i, (args, slots, bits) in enumerate(source):
        np.testing.assert_array_equal(steps[i], args[3])
        raw = mix.tree.tree(args, slots)
        original = int(bits @ (1 << np.arange(8)))
        result.append(
            row(
                raw,
                steps[i],
                original ^ flips[i],
                flips[i],
                first[:, i],
                base[i],
                one[:, i],
            )
        )
        if (i + 1) % 32 == 0:
            print(i + 1, flush=True)
    assert len(result) == len(steps)
    a, b, v, e = zip(*result, strict=True)
    return {
        "grid": np.stack(a, 1),
        "blind": np.stack(b, 1),
        "pairs": np.stack(v, 1),
        "error": np.array(e),
    }


def check(doc, steps, flips, first, one):
    h, p = np.indices(flips.shape)
    assert doc["pairs"].shape == (2, len(steps), 9, N, 64)
    for t in range(2):
        a = doc["pairs"][t]
        np.testing.assert_allclose(a[h, p, first[t]], one[t], atol=1e-11, rtol=0)
        assert a.min() >= -1e-12 and a.max() <= 1 + 1e-12
        n, error = prefix.audit(a.swapaxes(2, 3), steps, flips)
        assert n > 0 and error < 1e-10
        before = np.arange(64) < steps[:, N - 1, None, None] + DEPTH
        assert not np.where(before[:, :, None, :], a - one[t, :, :, None], 0).any()
        for key in ("grid", "blind"):
            values = doc[key][t]
            assert values.shape == (len(steps), 9, N, 4)
            assert not values[h, p, first[t]].any()
            for i in range(1, 9):
                equal = flips[:, :i] % (1 << N) == flips[:, i : i + 1] % (1 << N)
                assert not (
                    (values[:, :i] != values[:, i : i + 1]) & equal[:, :, None, None]
                ).any()


def prepare():
    steps, flips, base, _, first, one = inputs()
    with patch.object(ref, "panel", panel):
        doc = collect(ref.rows(), steps, flips, base, first, one)
    check(doc, steps, flips, first, one)
    return {**doc, "source": np.array(SOURCE)}


if __name__ == "__main__":
    torch.set_num_threads(1)
    frozen.model.save(PATH, prepare())
