"""R937–944. Audit common evidence and detect the first informative intervention."""

import argparse
from pathlib import Path

import numpy as np
import rtm_causal_twins as twins
import rtm_recheck_transfer_inputs as prior
import torch

b, trial, provider = twins.b, twins.trial, twins.provider
p, inputs, audit = prior.p, twins.inputs, twins.inputs.audit
versions = twins.VERSIONS
archive = prior.ROOT / "rtm-autoresearch-937-paths.json.gz"


def history_ids():
    pending = b.fresh.read(prior.PATH)
    assert (
        trial.digest(pending)
        == "8576e4f05cbb7ed7ea9fbb84fb48b5660f5da857facf5568cdb0059ddcf6041b"
    )
    ids = prior.historical()
    for v in prior.VERSIONS:
        with prior.transfer.active(v):
            _, new = audit.phases(pending["entries"][str(v)]["data"])
        ids.update(new)
    assert len(ids) == 61696
    return ids


def inspect_entry(weights, v, entry):
    evidence = []
    assert entry["version"] == v and len(entry["cells"]) == 32
    with twins.active(v):
        h, a, flags = audit.assignment(versions.index(v), entry)
        np.testing.assert_array_equal(flags, entry["matched"])
        phase, ids = audit.phases(entry["data"])
        assert trial.digest(ids) == entry["data"]["attempts"]
        for run in audit.signed.study.study.RUNS:
            provider.select_fixture(run)
            scopes = entry["data"]["groups"][str(run)]
            records = {
                (s["split"], s["group"]): provider.calibration_masks(
                    s["meta"], s["events"] + [s["donor"]], s["split"], s["group"]
                )
                for s in scopes
            }
            for s in scopes:
                i = len(evidence)
                steps = entry["cells"][i]["steps"]
                assert steps == [
                    k for k, row in enumerate(s["rows"]) if "degraded" in row
                ]
                initial, params, ledger = p.budget.history.initialize(
                    weights, s, records, h[i], a[i], flags[i], steps
                )
                assert len(ledger) == 8
                states, w = initial
                signature = trial.digest(
                    [
                        s["meta"]["source"],
                        int(h[i]),
                        int(a[i]),
                        bool(flags[i]),
                        [m.fixed.tolist() for m in states],
                        w.tolist(),
                        [
                            [
                                x.tolist(),
                                y.tolist(),
                                int(k),
                                None if val is None else int(val),
                            ]
                            for x, y, k, val in params[2]
                        ],
                    ]
                )
                evidence.append(
                    {
                        "history": signature,
                        "replies": [int(ledger[k]) for k in steps],
                        "phase": phase[i].tolist(),
                    }
                )
    return evidence, ids


def divergence(a, c):
    # Return the first reached differing response, or 64 for an indistinguishable history.
    common = np.asarray(a["steps"])
    np.testing.assert_array_equal(common, c["steps"])
    mismatch = np.asarray(a["replies"]) != c["replies"]
    assert mismatch.shape == (8,) and common.shape == (8,)
    assert np.all(np.diff(common) > 0) and common.min() >= 0 and common.max() < 64
    return np.where(mismatch, common, 64)


def pair_check(left, right, first, second):
    assert first["history"] == second["history"]
    a, c = np.array(first["phase"]), np.array(second["phase"])
    np.testing.assert_array_equal(c, np.array([0, 2, 1, 4, 3])[a])
    diff = divergence(left | first, right | second)
    assert np.isin(a[diff[diff < 64]], [1, 2]).all()
    np.testing.assert_array_equal(left["none"], right["none"])
    cut = int(diff.min())
    np.testing.assert_array_equal(left["all"][:cut], right["all"][:cut])
    for j, (i, k) in enumerate(p.PAIRS):
        until = min(diff[i], diff[k])
        np.testing.assert_array_equal(left["p"][j][:until], right["p"][j][:until])
    for node, (i, _) in enumerate(p.NODES):
        if i < 0 or diff[i] == 64:
            np.testing.assert_array_equal(left["x"][node], right["x"][node])
    return diff


def choices(entries):
    cells = [s for v in versions for s in entries[str(v)]["cells"]]
    x = np.asarray([c["x"] for c in cells])
    prices = {
        k: np.asarray(v)
        for k, v in b.fresh.read(inputs.learn.LOCK)["training"]["prices"].items()
    }
    selected = p.rank(p.margins(x, prices)["value"])
    assert len(selected) == 256
    return selected.tolist()


def paired(data):
    rows = []
    for i, v in enumerate(versions[:4]):
        l, r = (data["entries"][str(z)] for z in (v, v + 4))
        assert l["matched"] == r["matched"] and l["data"]["novel"] == r["data"]["novel"]
        for j, (a, c) in enumerate(zip(l["cells"], r["cells"], strict=True)):
            s, t = (data["audit"][str(z)][j] for z in (v, v + 4))
            diff = pair_check(a, c, s, t)
            ia, ic = (data["selected"][32 * n + j] for n in (i, i + 4))
            x, y = p.PAIRS[ia], p.PAIRS[ic]
            assert x[0] == y[0] and (diff[x[0]] != 64 or x[1] == y[1])
            visible = min(diff[x[0]], diff[x[1]])
            assert visible == min(diff[y[0]], diff[y[1]])
            rows.append([int(visible), int(diff.min()), int((diff < 64).sum())])
    return np.asarray(rows).reshape(4, 32, 3)


def prepare(folder):
    assert not archive.exists()
    entries = {}
    for v in versions:
        item = b.fresh.read(folder / f"r{v}-tree.json.gz")
        assert item["data"] == b.fresh.read(folder / f"r{v}-unlabelled.json.gz")
        entries[str(v)] = item
    weights = b.decoder.RevisionWeights.load(b.decoder.plan.WEIGHTS)
    info, ids = {}, []
    for v in versions:
        info[str(v)], recent = inspect_entry(weights, v, entries[str(v)])
        ids.extend(recent)
        print(v, "checked", flush=True)
    assert len(ids) == len(set(ids)) == 16384 and history_ids().isdisjoint(ids)
    data = {
        "runs": list(versions),
        "entries": entries,
        "audit": info,
        "selected": choices(entries),
        "ids": trial.digest(sorted(ids)),
    }
    at = paired(data)
    assert (at[:, 16:, :2] == 64).all() and not at[:, 16:, 2].any()
    b.fresh.write(archive, data)
    print(
        trial.digest(data), data["ids"], (at[:, :16, :2] < 64).sum((0, 1)), flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    torch.set_num_threads(1)
    prepare(parser.parse_args().folder)
