"""R5162. Separate losses by elapsed requests using the original frozen forecasts."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_gate_coupled as coupled
import rtm_carry_online_budget_gate_timing as timing
import torch

REG = "b10cc20da568a09a387f592d91d82070277abe8f"
LOCK = "a385e6f40937b8cb7ec3dd76b12f9c680149a0bea04566051f26913f5a0f72a8"
confidence = coupled.confidence
basis = confidence.basis
archive = basis.archive
data = archive.data
s = data.s


def split(doc, truth, masks, values, reply, j, keys):
    h, f, k, flags, delta, e = data.base.events(doc, values, reply, j)
    assert e < 1e-8
    age = k - (doc["steps"][h, 5] + 2)
    assert age.min() >= 0
    live = (age >= 2).astype(int)
    phase, _, _ = data.clock(doc, reply, j)
    observed = phase[h, f, k]
    common = np.column_stack((observed[:, :4], flags < 4, observed[:, 4:]))
    first, last = doc["indices"][:, j, h, f]
    idx = np.column_stack((first, np.where(observed[:, 3] > 0, last, first)))
    _, keep, group = np.unique(
        np.column_stack((h, f, flags, observed[:, 3])),
        axis=0,
        return_index=True,
        return_inverse=True,
    )
    group = group.ravel()
    np.testing.assert_array_equal(common[keep][group], common)
    np.testing.assert_array_equal(idx[keep][group], idx)
    weights = np.zeros((24, len(h)))
    for env, name in enumerate(s.old.ENVS):
        for key, mask in masks.items():
            loc = keys.index(f"{name}/{s.old.forecast.SCHEDULES[j]}/{key}")
            weights[loc] = (
                doc["prob"][j, h, f]
                * (h // 128 == env)
                * mask[h, k]
                / mask[128 * env : 128 * (env + 1)].sum()
            )
    row, col = np.where(weights > 0)
    key, inv = np.unique(
        np.column_stack((group[col], row)), axis=0, return_inverse=True
    )
    mass = weights[row, col]
    b = np.zeros((2, len(key), 6))
    c = np.zeros((2, len(key), 6, 6))
    error = truth[h, k] - doc["one"][j, h, f, k]
    target = (live[col], inv.ravel())
    np.add.at(b, target, (2 * mass * error[col])[:, None] * delta[col])
    np.add.at(
        c, target, mass[:, None, None] * delta[col, :, None] * delta[col, None, :]
    )
    assert set(live.tolist()) == {0, 1}
    return common[keep], idx[keep], key, b, c


def build(folder, meta, panels):
    checks = []

    def process(n, doc, y, masks, values, reply):
        print("split", n, file=sys.stderr, flush=True)
        assert len(checks) == n
        common, idx, read, group, b, c = panels[n]
        np.testing.assert_array_equal(np.tanh(doc["signals"]), read.numpy())
        x = [split(doc, y, masks, values, reply[j], j, meta["keys"]) for j in range(2)]
        x[1][2][:, 0] += len(x[0][0])
        for i, ref in enumerate((common, idx, group)):
            np.testing.assert_array_equal(
                np.concatenate([part[i] for part in x]), ref.numpy()
            )
        pair = [
            torch.from_numpy(np.concatenate([part[i] for part in x], axis=1))
            for i in (3, 4)
        ]
        errors = [
            float((u.sum(0) - v).abs().max()) for u, v in zip(pair, (b, c), strict=True)
        ]
        assert max(errors) < 1e-12
        with (folder / f"part{n}.npz").open("xb") as f:
            np.savez_compressed(f, b=pair[0].numpy(), c=pair[1].numpy())
        checks.append(
            {
                "hashes": [basis.digest(v) for v in pair],
                "errors": errors,
            }
        )

    def earlier(i, doc, y, masks, check, folder, held=False):
        source = (
            s.transfer.duration.path(i) if held else s.head.protocol.duration.path(i)
        )
        assert basis.t.sha(source) == check["hash"]
        with np.load(source) as z:
            values = z["values"]
        reply, _ = (s.transfer.trial.forecast if held else s.old).inputs(i, doc)
        process(i + 4 * int(held), doc, y, masks, values, reply)

    with patch.object(s.origin, "collect", earlier):
        s.origin.build(folder)
    docs, labels = s.transfer.archive()
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        earlier(
            i, doc, y, masks, s.transfer.duration.check(i, basis.t.ROOT), folder, True
        )
    ref = archive.primary()
    items, key, docs = archive.seal.load()
    assert key == ref["seal"]
    with archive.trial.trial_context():
        head, sources, labels = archive.trial.prior.outcomes(items, key)
    assert (
        head == ref["publication"]
        and {str(k): v for k, v in sources.items()} == ref["sources"]
    )
    for i, (doc, (y, masks)) in enumerate(zip(docs, labels, strict=True)):
        reply, _ = archive.forecast.inputs(i, doc)
        process(i + 8, doc, y, masks, archive.forecast.duration.verify(i), reply)
    assert len(checks) == 12
    return checks


def load(folder, checks, i):
    with np.load(folder / f"part{i}.npz") as z:
        pair = [torch.from_numpy(z[k]) for k in ("b", "c")]
    assert [basis.digest(v) for v in pair] == checks[i]["hashes"]
    return pair


def report(folder, replay=False):
    p = basis.t.path("5161-gate-coupled.json")
    assert basis.t.sha(p) == LOCK
    ref = json.loads(p.read_text())
    meta, panels = confidence.fit.ternary.load()
    if replay:
        checks = []
        for i, (_, _, _, _, b, c) in enumerate(panels):
            with np.load(folder / f"part{i}.npz") as z:
                pair = [torch.from_numpy(z[k]) for k in ("b", "c")]
            errors = [
                float((u.sum(0) - v).abs().max())
                for u, v in zip(pair, (b, c), strict=True)
            ]
            assert max(errors) < 1e-12
            checks.append({"hashes": [basis.digest(v) for v in pair], "errors": errors})
    else:
        folder.mkdir(exist_ok=False)
        checks = build(folder, meta, panels)
    return evaluate(folder, ref, meta, panels, checks)


@torch.no_grad()
def evaluate(folder, ref, meta, panels, checks):
    inputs = [load(folder, checks, i) for i in range(12)]
    keys = ref["keys"]
    assert keys == [f"R{j}/{k}" for j in meta["series"] for k in meta["keys"]]
    results = {}
    for a, arm in enumerate(basis.ARMS):
        rec = ref["results"][arm]
        errors = []
        raw = {}
        for mode in timing.MODES:
            source = "internal" if mode == "off" else mode
            pieces = []
            for i, panel in enumerate(panels):
                b, c = inputs[i]
                w = None if mode == "odds" else rec["weights"][source][i // 4]
                if w is not None:
                    assert i in w["held"] and i not in w["train"]
                values = []
                for j in range(2):
                    part = (*panel[:4], b[j], c[j])
                    x = timing.decompose(
                        part, a, mode, confidence.ConfidencePhaseTrust, w
                    )
                    values.append(x.sum((-1, -2)))
                pieces.append(torch.stack(values, -1))
            arr = torch.stack(pieces)
            means = arr.reshape(3, 4, 24, 2).mean(1).reshape(72, 2)
            for k, t in (("panels", arr), ("means", means)):
                errors.append(
                    float(
                        (t.sum(-1) - torch.tensor(rec[k][mode], dtype=t.dtype))
                        .abs()
                        .max()
                    )
                )
            raw[mode] = means.tolist()
        assert max(errors) < 1e-12
        early, late = raw["internal"][keys.index(timing.FAULT)]
        results[arm] = {
            "means": raw,
            "fault": [early, late],
            "lateWorse": late < early - 1e-14,
            "error": max(errors),
        }
        print(arm, early, late, file=sys.stderr, flush=True)
    return {
        "run": 5162,
        "registration": REG,
        "source": LOCK,
        "keys": keys,
        "checks": checks,
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument(
        "--replay",
        action="store_true",
        help="Re-score an existing split and compare output with the published manifest",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(json.dumps(report(args.folder, args.replay), sort_keys=True, allow_nan=False))
