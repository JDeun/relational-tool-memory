"""R5561. Separate the causes under the other possible verification answer."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_support_audit as audit
import torch

m, on, source = audit.m, audit.on, audit.source
mix = m.mix
REG = "26ec6d2c745b1b6fc913d0938b72471ce75aeea8"
LOCK = "4dd2f23b54e6cc5fb6ddd19a17f262045f0f799b9e6de6d94f68c3c3ee47c770"
DEST = source.ROOT / "rtm-autoresearch-5561-confirmation-alternative-causes.npz"


def complete(x):
    if x.shape[-1] != 3 or not np.isfinite(x).all():
        raise ValueError("Expected finite three-cause vectors")
    return np.concatenate([1 - x.sum(-1, keepdims=True), x], axis=-1)


def opposite(before, actual, prob):
    if (
        before.shape != actual.shape
        or before.shape != (*prob.shape, 3)
        or not ((prob > 0) & (prob < 1)).all()
    ):
        raise ValueError("Undefined opposite branch")
    b, c = complete(before), complete(actual)
    w = prob[..., None]
    raw = (b - w * c) / (1 - w)
    err = max(float(np.max(np.abs(z.sum(-1) - 1))) for z in (b, c, raw))
    if (
        min(z.min() for z in (b, c, raw)) <= -1e-10
        or max(z.max() for z in (b, c, raw)) >= 1 + 1e-10
    ):
        raise ValueError("Invalid cause probabilities")
    valid = np.clip(raw, 0, 1)
    valid /= valid.sum(-1, keepdims=True)
    d = valid[..., 1:]
    correction = float(abs(raw - complete(d)).max())
    restore = float(abs(b - w * c - (1 - w) * complete(d)).max())
    if max(err, correction, restore) >= 1e-10:
        raise ValueError("Posterior does not reconstruct")
    return d, np.array([err, correction, restore])


def independent(args, slots, bits, flips, which, at):
    uniform, _ = on.flatten(args[-1])
    trees = np.stack([on.factor.tree(a, slots) for a in (args, (*args[:-1], uniform))])
    steps = args[3]
    count = 1 << np.searchsorted(steps, np.arange(64), side="right")
    offset = count.cumsum() - count
    received = np.tile(flips, 2)
    confirmed = (received >> which) & 1
    alternative = 1 - ((received >> 5) & 1)
    rows = []
    for k in at:
        n = count[k]
        seen = np.searchsorted(steps, k, side="right")
        response = bits[:seen] @ (1 << np.arange(seen))
        err = (response ^ (received % n))[:, None] ^ np.arange(n)
        eligible = ((err >> which[:, None]) & 1) == confirmed[:, None]
        eligible &= ((err >> 5) & 1) == alternative[:, None]
        w = on.factor.panel.WEIGHTS.reshape(-1, n).sum(0)[err] * eligible
        likelihood = trees[:, 0, offset[k] : offset[k] + n]
        joint = np.exp(likelihood - likelihood.max())
        # Tree rows 2,4,6,8 are disjoint joint masses conditional on true responses.
        states = trees[:, 2::2, offset[k] : offset[k] + n]
        num = w @ np.einsum("an,acn->nc", joint, states)
        den = w @ joint.sum(0)
        assert (den > 0).all()
        rows.append((num / den[:, None]).reshape(2, 9, 4))
    return np.stack(rows)


def verify_prefix(d, at, steps, flips):
    worst = 0.0
    comparisons = 0
    for j in (0, 1):
        length = (steps <= at[j, :, None]).sum(1)
        seen = flips & ((1 << length[:, None]) - 1)
        for b in range(1, 9):
            mask = seen[:, :b] == seen[:, b : b + 1]
            if mask.any():
                h, i = np.where(mask)
                x = d[j].transpose(1, 2, 0, 3)
                worst = max(worst, float(abs(x[h, i] - x[h, b]).max()))
                comparisons += len(h)
    if worst >= 1e-10:
        raise ValueError("Diverging equal prefixes")
    return comparisons, worst


def panel(j, ref):
    module, i = (on.evidence.held if j < 4 else on.second), j % 4
    assert source.sha(module.path(i)) == on.LOCKS[j]
    read = audit.check.r.pool.fixed.transfer.read if j >= 4 else source.read
    with read(f"{5247 + i}-variance-value") as val:
        p = val["values"][0]
    obs, doc, _, _ = module.value.archive.load(i)
    with np.load(mix.path(j)) as f:
        assert (
            str(f["source"]) == source.sha(on.path(j))
            and str(f["registration"]) == mix.REG
        )
        at = f["at"]
        np.testing.assert_array_equal(at, mix.times(obs["steps"]))
        b, c = f["mixed"]
        first, both = f["log"]
    bit = ((obs["flips"][None, :, :, None] >> 5) & 1).astype(bool)
    qold = mix.sample(np.where(bit, p, 1 - p)[None], at)[0]
    q = qold * np.exp(np.logaddexp(0, both) - np.logaddexp(0, first))
    d, errors = opposite(b, c, q)
    dup = at[0] == at[1]
    np.testing.assert_array_equal(d[0, :, dup], d[1, :, dup])
    count, gap = verify_prefix(d, at, obs["steps"], obs["flips"])
    selected = audit.select(obs["steps"])
    assert [r[0] for r in ref["rows"]] == selected.tolist()
    src = module.value.pred.inputs.panels.panel(i)
    actual = []
    with patch.object(on.factor.panel.ref, "panel", src):
        for h, (args, slots, bits) in enumerate(on.factor.panel.ref.rows()):
            if h not in selected:
                continue
            np.testing.assert_array_equal(args[3], obs["steps"][h])
            alt = independent(
                args, slots, bits, obs["flips"][h], doc["first"][:, h].ravel(), at[:, h]
            )
            diff = float(abs(alt - complete(d[:, :, h])).max())
            assert diff < 1e-10, diff
            actual.append(diff)
    assert len(actual) == len(selected)
    print(
        j,
        len(selected),
        count,
        q.min(),
        q.max(),
        errors.tolist(),
        gap,
        max(actual),
        flush=True,
    )
    return {
        "opposite": d,
        "probability": q,
        "rows": selected,
        "errors": np.r_[errors, gap, max(actual)],
        "direct": np.array(actual),
        "prefixCount": count,
        "source": source.sha(mix.path(j)),
    }


def report():
    assert source.sha(audit.DEST) == LOCK
    ref = json.loads(audit.DEST.read_text())
    data = {
        "run": 5561,
        "registration": REG,
        "prior": LOCK,
        "axes": "write schedule history path cause",
        "checks": "normalization rounding reconstruction prefix direct",
    }
    for j in range(8):
        data.update(
            {f"{key}{j}": value for key, value in panel(j, ref["panels"][j]).items()}
        )
    if not DEST.exists():
        with DEST.open("xb") as f:
            np.savez_compressed(f, **data)
    with np.load(DEST) as f:
        assert set(f.files) == set(data)
        for key, val in data.items():
            np.testing.assert_array_equal(f[key], val)
    print(source.sha(DEST), flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    report()
