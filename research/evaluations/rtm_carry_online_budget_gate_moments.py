"""R5040–5048. Preserve per-read action losses and audit the gate's chronology."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_causal_actions as base
import torch
from rtm_revision_gate import RevisionGate

s = base.s
t = base.t
REG = "b76273960ae21d84750bc94f8bbc81bcf15c1732"
LOCK = "780731e49d204bf0b5ea7731bfe9a39ba260e4478c99ba873a4590c6aee29cbd"
PARENT = "026a10062f807fc2555cc9542f4e934dcb61bbf054d38c872170d49746f1bafa"
METHODS = t.METHODS[:6]
audit = s.head.protocol.duration.factor.panel.prefix.audit


def path(n, folder=t.ROOT):
    return t.path(f"{5040 + n}-gate-moments.npz", folder)


def references():
    p = t.path("5038-branch-step.json")
    assert t.sha(p) == LOCK and t.sha(t.path("5028-causal-ceiling.json")) == PARENT
    ref = json.loads(p.read_text())
    assert t.sha(t.path("5017-paired-guards.json")) == ref["source"]
    return json.loads(t.path("5017-paired-guards.json").read_text())


def clock(doc, reply, j):
    a = doc["steps"]
    due = a[:, 5] + 2
    late = a[:, 6]
    i = np.arange(256)
    first, last = doc["indices"][:, j]
    hit = (doc["flips"] & 32) != 0
    p = np.where(hit[..., None], reply, 1 - reply)
    p0 = p[i, :, due]
    p1 = p[i, :, late]
    change = late > due
    phase = np.zeros((256, 9, 64, 6))
    for k in range(64):
        live = due <= k
        fresh = change & (late <= k)
        seen = ((a > due[:, None]) & (a <= k)).any(1)
        prob = np.where(fresh[:, None], p1, p0)
        phase[live, :, k, 0] = 1
        phase[live, :, k, 1] = hit[live]
        phase[live, :, k, 2] = seen[live, None]
        phase[live, :, k, 3] = fresh[live, None]
        phase[live, :, k, 4] = 2 * prob[live] - 1
        phase[live, :, k, 5] = (prob - p0)[live]
    count, err = audit(phase, a, doc["flips"])
    assert count > 0 and err < 1e-9
    # All stored reader coordinates must agree whenever the observed flip prefixes do.
    reads = np.tanh(doc["signals"]).transpose(3, 0, 1, 2, 4).reshape(-1, 180)
    for step, index, use in ((due, first, np.ones(256, bool)), (late, last, change)):
        mask = doc["flips"] & ((1 << (a <= step[:, None]).sum(1)) - 1)[:, None]
        for u in range(9):
            for v in range(u):
                same = use & (mask[:, u] == mask[:, v])
                if same.any():
                    err = max(
                        err,
                        float(abs(reads[index[same, u]] - reads[index[same, v]]).max()),
                    )
    assert err < 1e-8
    return phase, count, err


def verify(raw, group, ix, b, c, common, indices, reads):
    p, d, y, w = map(torch.from_numpy, raw)
    X = torch.from_numpy(common)
    start, end = (torch.from_numpy(reads[0, 0, 0, index]) for index in indices.T)
    gate = RevisionGate()
    with torch.no_grad():
        gate.weight.copy_(
            torch.linspace(-0.4, 0.5, 66, dtype=torch.float64).reshape(11, 6)
        )
    A = gate.features(X, start, end)
    dist = gate.probabilities(A, gate.weight)[:, 1:]
    bt, ct = torch.from_numpy(b), torch.from_numpy(c)
    peak = 0.0
    for fixed in (True, False):
        if fixed:
            z = (torch.arange(1, 7, dtype=torch.float64) / 28).expand(len(common), 6)
            after = p + (d * z[group]).sum(-1)
        else:
            z = dist
            after = gate(X[group], start[group], end[group], p, p[:, None] + d)
        actual = w @ ((p - y).square() - (after - y).square())
        q = z[ix[:, 0]]
        pieces = (q * (bt - (ct @ q[..., None]).squeeze(-1))).sum(-1)
        predicted = torch.zeros_like(actual).index_add(
            0, torch.from_numpy(ix[:, 1]), pieces
        )
        peak = max(peak, float((actual - predicted).abs().max().detach()))
        if not fixed:
            coeff = torch.arange(1, len(w) + 1, dtype=torch.float64) / len(w)
            g, h = [
                torch.autograd.grad(a @ coeff, gate.weight)[0]
                for a in (actual, predicted)
            ]
            peak = max(peak, float(abs(g - h).max()))
    assert peak < 1e-12
    return peak


def schedule(doc, truth, masks, values, reply, j, keys, reads):
    phase, count, prefix = clock(doc, reply, j)
    h, f, k, flags, d, e = base.events(doc, values, reply, j)
    prefix = max(prefix, e)
    obs = phase[h, f, k]
    assert (obs[:, 0] == 1).all()
    common = np.column_stack((obs[:, :4], flags < 4, obs[:, 4:]))
    first, last = doc["indices"][:, j, h, f]
    idx = np.column_stack([first, np.where(obs[:, 3] > 0, last, first)])
    # Include no outcomes or environment keys in the read index.
    _, keep, group = np.unique(
        np.column_stack([h, f, flags, obs[:, 3]]),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    group = group.ravel()
    np.testing.assert_array_equal(common[keep][group], common)
    np.testing.assert_array_equal(idx[keep][group], idx)
    common, idx = common[keep], idx[keep]
    p = doc["one"][j, h, f, k]
    y = truth[h, k]
    weights = np.zeros((24, len(k)))
    for r, env in enumerate(s.old.ENVS):
        for key, mask in masks.items():
            number = keys.index(f"{env}/{s.old.forecast.SCHEDULES[j]}/{key}")
            weights[number] = (
                doc["prob"][j, h, f]
                * (h // 128 == r)
                * mask[h, k]
                / mask[128 * r : 128 * (r + 1)].sum()
            )
    row, col = np.where(weights > 0)
    ix, index = np.unique(
        np.column_stack((group[col], row)), axis=0, return_inverse=True
    )
    mass = weights[row, col]
    b = np.zeros((len(ix), 6))
    c = np.zeros((len(ix), 6, 6))
    np.add.at(b, index.ravel(), (2 * mass * (y[col] - p[col]))[:, None] * d[col])
    np.add.at(c, index.ravel(), mass[:, None, None] * d[col, :, None] * d[col, None, :])
    error = verify((p, d, y, weights), group, ix, b, c, common, idx, reads)
    return common, idx, ix, b, c, [count, prefix, error, len(k)]


def collect(i, doc, y, masks, check, folder, held=False):
    n = i + 4 * int(held)
    dest = path(n, folder)
    assert not dest.exists()
    source = s.transfer.duration.path(i) if held else s.head.protocol.duration.path(i)
    assert t.sha(source) == check["hash"]
    with np.load(source) as z:
        values = z["values"]
    reply, _ = (s.transfer.trial.forecast if held else s.old).inputs(i, doc)
    refs = json.loads(t.path("5028-causal-ceiling.json").read_text())
    assert t.sha(base.path(n)) == refs["files"][n]
    keys = refs["keys"]
    reads = np.tanh(doc["signals"])
    assert reads.shape[:3] == (3, 5, 6) and not reads[:, :, 2].any()
    data = [schedule(doc, y, masks, values, reply[j], j, keys, reads) for j in range(2)]
    data[1][2][:, 0] += len(data[0][0])
    X, I, M, B, C = [np.concatenate([r[j] for r in data]) for j in range(5)]
    info = np.array([r[5] for r in data])
    gain = np.zeros((24, 6))
    np.add.at(gain, M[:, 1], B - C.diagonal(axis1=-2, axis2=-1))
    with np.load(base.path(n)) as z:
        deviation = float(abs(gain - z["actual"]).max())
    assert deviation < 1e-12
    np.savez_compressed(
        dest,
        registration=REG,
        run=5040 + n,
        source=refs["files"][n],
        keys=keys,
        read=reads,
        arms=t.ARMS,
        methods=METHODS,
        actions=base.ACTIONS,
        common=X,
        indices=I,
        group=M,
        b=B,
        c=C,
        audit=info,
        error=deviation,
        gains=gain,
    )
    print(n, X.shape, len(B), info.max(0), deviation, file=sys.stderr, flush=True)


def build(folder):
    references()
    with patch.object(s.origin, "collect", collect):
        s.origin.build(folder)
    docs, labels = s.transfer.archive()
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        collect(i, doc, y, masks, s.transfer.duration.check(i, t.ROOT), folder, True)


def report(folder):
    ref = references()
    source = json.loads(t.path("5028-causal-ceiling.json").read_text())
    items = []
    fixed = []
    for i in range(8):
        p = path(i, folder)
        with np.load(p) as z:
            assert str(z["registration"]) == REG and int(z["run"]) == 5040 + i
            assert (
                str(z["source"]) == source["files"][i]
                and z["keys"].tolist() == source["keys"]
            )
            assert (
                tuple(z["methods"]) == METHODS
                and tuple(z["actions"]) == base.ACTIONS
                and tuple(z["arms"]) == t.ARMS
            )
            x, idx, m, b, c = z["common"], z["indices"], z["group"], z["b"], z["c"]
            assert (
                x.shape == (len(idx), 7)
                and m.shape == (len(b), 2)
                and c.shape == (len(b), 6, 6)
            )
            assert m.min() == 0 and m[:, 0].max() < len(idx) and m[:, 1].max() == 23
            assert (idx[x[:, 3] == 0, 0] == idx[x[:, 3] == 0, 1]).all()
            assert np.linalg.eigvalsh(c).min() > -1e-12
            assert (
                z["audit"][:, 1].max() < 1e-8
                and max(z["audit"][:, 2].max(), z["error"]) < 1e-12
            )
            fixed.append(z["gains"][:, 4 + int(i >= 4)])
            items.append(
                {
                    "hash": t.sha(p),
                    "groups": len(idx),
                    "rows": len(m),
                    "audit": z["audit"].tolist(),
                    "replay": float(z["error"]),
                }
            )
    error = float(
        abs(np.stack(fixed).reshape(2, 4, 24).mean(1).ravel() - ref["fixed"]).max()
    )
    assert error < 1e-12
    return {
        "run": 5048,
        "registration": REG,
        "items": items,
        "fixedError": error,
        "source": PARENT,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--folder", type=Path, default=t.ROOT)
    p.add_argument("--build", action="store_true")
    if not __debug__:
        p.error("Assertions required")
    torch.set_num_threads(1)
    args = p.parse_args()
    if args.build:
        build(args.folder)
    print(json.dumps(report(args.folder), sort_keys=True, indent=2, allow_nan=False))
