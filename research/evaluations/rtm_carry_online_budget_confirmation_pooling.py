"""R5503. Test blind pooling of evidence from eight parallel history streams."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_confirmation_secondary as secondary
import torch

from research.runtime.rtm_history_pool import completed, pool

fixed, trial = secondary.fixed, secondary.trial
base, prev, source = fixed.base, fixed.prev, fixed.source
REG = "c5d1f4abcf6fa6e7cd1434aea13ea328e3234c0ce3d4b135ca8d89e09198e3e9"
NAMES = ("pool", "own", "others", "shared", "zero", "half", "random", "sameEnvironment")
DEST = source.ROOT / "rtm-autoresearch-5503-confirmation-pooling.json"


def policies(log):
    total = completed(log)
    own, prior, joint = pool(total)
    shared = np.exp(-np.logaddexp(0, -total.sum(0)))
    common = np.stack(
        [
            joint,
            own,
            prior,
            np.broadcast_to(shared, own.shape),
            np.zeros_like(own),
            np.full_like(own, 0.5),
        ]
    )

    def moment(power):
        p = own**power
        other = (p.sum(0) - p) / 7
        groups = p.reshape(2, 4, *p.shape[1:])
        same = ((groups.sum(1, keepdims=True) - groups) / 3).reshape(p.shape)
        return np.concatenate([common**power, other[None], same[None]])

    return np.stack([moment(1), moment(2)])


def compress(w, h, b, rates):
    if rates.shape != (2, 8, *w.shape) or not np.isfinite(rates).all():
        raise ValueError("Unexpected policy moments")
    ids = (9 * h + b).ravel()

    def merge(x):
        return (
            np.bincount(ids, (w * x).ravel(), minlength=256 * 9).reshape(256, 9)
            / h.shape[1]
        )

    return merge(1), *(np.stack([merge(r) for r in mat]) for mat in rates)


def targets(ref):
    entries = []
    for i in range(4):
        path = fixed.transfer.verify(trial.panel.panel(i).PATH)
        entries.extend(trial.panel.b.fresh.read(path)["entries"])
    with trial.context():
        head, files, labels = trial.prior.outcomes(entries, secondary.KEY)
    assert (
        head == secondary.PUBLICATION
        and {str(k): v for k, v in files.items()} == ref["sources"]
    )
    return [
        {"y": y, "windows": np.stack([masks[n] for n in trial.score.WINDOWS])}
        for y, masks in labels
    ]


def aggregate(out, labs, ref, new):
    n = fixed.N
    den = sum(l["windows"].reshape(6, 2, -1).sum(-1).T for l in labs)
    blocks = out[..., :8, :, :].reshape(4, 2, 2, 2, 4, n, 8).transpose(
        0, 3, 1, 2, 4, 5, 6
    ) / (32 * 64)
    guards = (
        out[..., 8:, :, :].sum(0).reshape(2, 2, 2, 6, n, 8).transpose(2, 0, 1, 3, 4, 5)
        / den[:, None, None, :, None, None]
    )
    env = blocks.mean((0, 2, 3, 4))
    np.testing.assert_allclose(env, guards[:, :, :, 0].mean((1, 2)), atol=1e-12, rtol=0)
    means = env.mean(0)
    harm = (guards[:, :, :, 1:] < -1e-12).sum((0, 1, 2, 3))
    oldb, oldg = (np.array(ref[k]) for k in ("blocks", "guards"))
    if new:
        oldb = oldb.transpose(1, 0, 3, 4, 2, 5, 6)
        oldg = oldg.transpose(0, 2, 3, 1, 4, 5)
    errors = {}
    for k, x, y in (("blocks", blocks, oldb), ("guards", guards, oldg)):
        errors[k] = float(abs(x[..., [1, 4, 5, 7]] - y[..., [0, 4, 5, 7]]).max())
        if errors[k] >= 1e-12:
            raise ValueError("Reference drift")
    return {
        "means": means.tolist(),
        "harm": harm.tolist(),
        "byEnvironment": env.tolist(),
        "errors": errors,
        "blocks": blocks.tolist(),
        "guards": guards.tolist(),
        "pass": bool(
            means[0, 0] > max(means[:, :7].ravel()[1:].max(), ref["target"])
            and not harm[0, 0]
        ),
    }


@torch.no_grad()
def replay(new, root, dest, measure=None):
    path = dest / (secondary.DEST.name if new else prev.DEST.name)
    ref = json.loads(path.read_text())
    assert source.sha(dest / base.DEST.name) == prev.LOCK
    beta = json.loads((dest / base.DEST.name).read_text())["beta"]
    if new:
        assert source.sha(secondary.TRIAL) == ref["trial"]
        labs = targets(json.loads(secondary.TRIAL.read_text()))
        gemma = fixed.m.binding.verify()
        baseline, _ = fixed.m.binding.export.verify()
        params = base.src.setup()
        files = [dest / fixed.transfer.INPUT, dest / fixed.transfer.OUTPUT]
        assert [source.sha(p) for p in files] == ref["inputs"][:2]
    else:
        assert source.sha(path) == fixed.LOCK
        files = [source.DEST, base.src.refresh.DEST]
        assert source.sha(files[0]) == base.src.refresh.LOCK
        assert source.sha(files[1]) == json.loads(base.src.DEST.read_text())["reads"]
        _, _, _, labs, load = base.src.side.dataset(root)
    pooling = measure is None
    if pooling:
        out = np.zeros((4, 2, 2, 20, fixed.N, 8))
    with (
        np.load(files[0]) as z,
        np.load(files[1]) as f,
        patch.multiple(prev, past=policies, compress=compress)
        if pooling
        else nullcontext(),
    ):
        for i in range(4):
            heads = [
                base.PairedRevision(
                    torch.tensor(
                        np.mean(c, axis=0) if new else c[i], dtype=torch.float64
                    )
                )
                for c in beta
            ]
            if new:
                data = fixed.m.inputs(i, baseline[i])
                values = data[1]
                with np.load(fixed.transfer.verify(fixed.m.path(i))) as pack:
                    mass = pack["mass"]
                schedule = fixed.allocation(i, z[f"steps{i}"])
            else:
                with source.read(f"{5251 + i}-variance-duration") as r:
                    values = r["values"]
                schedule = prev.allocation(i)
            for t, stats in enumerate(schedule if pooling else (None, None)):
                d = (
                    fixed.fixed(i, t, data, params, gemma[0][i], mass)
                    if new
                    else load(i, t)
                )
                context = base.prev.current(
                    z[f"index{i}"], z[f"gate{i}"], z[f"steps{i}"], t, d
                )
                streams = base.inputs(
                    d, values, t, context, f[f"scores{i}"], z[f"table{i}"]
                )
                if pooling:
                    out[i, t] = prev.evaluate(d, labs[i], streams, heads, stats)
                else:
                    measure(i, t, d, labs[i], streams, heads, values)
            print(new, i, flush=True)
    if not pooling:
        return labs, ref
    return {
        "source": source.sha(path),
        "target": ref["target"],
        **aggregate(out, labs, ref, new),
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    data = {
        key: replay(j, args.root, source.ROOT)
        for j, key in enumerate(("R5264", "R5473"))
    }
    doc = {
        "run": 5503,
        "registrationSha256": REG,
        "policies": NAMES,
        "names": base.NAMES,
        "axes": {
            "blocks": "panel environment schedule error family name policy",
            "guards": "environment schedule error window name policy",
            "means": "name policy",
        },
        "windows": trial.score.WINDOWS,
        "pass": all(row["pass"] for row in data.values()),
        **data,
    }
    prev.cache.write(DEST, doc)
    for key, row in data.items():
        print(key, np.array(row["means"]) * 1e6)
