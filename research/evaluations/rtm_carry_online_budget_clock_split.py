"""R4974–4978. Fit correction mixtures conditional on verified delivery status."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_clock_head_score as score

head = score.head
REG = "3989d803f2e97b33deb58fb5cdf7982afa04f409"
GROUPS = ("unchanged", "corrected")
REF = head.ROOT / "rtm-autoresearch-4973-clock-score.json"


def reference():
    assert (
        head.sha(REF)
        == "b64061c280225c142ff86539e1c8f4812e2b50c0556e2f48dca11ed8d042b685"
    )
    return json.loads(REF.read_text())


def path(folder, i):
    return folder / f"rtm-autoresearch-{4974 + i}-split-head.npz"


def build(folder):
    prev = reference()
    original = head.moment
    for i in range(4):
        assert not path(folder, i).exists()
        assert head.sha(head.path(i)) == prev["inputs"][i]

    def branch(corrected):
        def masked(delta, resid, z, q):
            flag = z[0, 7]
            assert (np.abs(flag) == 1).all() and (z[:, 7] == flag).all()
            assert not z[:, 2].any()
            # Preserve the original denominator even when no record needs repair.
            return original(delta, resid, z, q * ((flag > 0) == corrected))

        return masked

    with TemporaryDirectory() as temp:
        dirs = [Path(temp) / g for g in GROUPS]
        for i, d in enumerate(dirs):
            d.mkdir()
            with patch.object(head, "moment", branch(bool(i))):
                head.prepare(d)
        for i in range(4):
            values = []
            errors = []
            prefixes = []
            for d in dirs:
                with np.load(head.path(i, d)) as part:
                    assert part["keys"].tolist() == prev["keys"]
                    values.append(part["gains"])
                    errors.append(float(part["error"]))
                    prefixes.append(float(part["prefix"]))
            with np.load(head.path(i)) as origin:
                error = float(abs(np.sum(values, axis=0) - origin["gains"]).max())
            assert error < 1e-14
            np.savez_compressed(
                path(folder, i),
                run=4974 + i,
                registration=REG,
                parent=prev["inputs"][i],
                groups=GROUPS,
                methods=head.METHODS,
                arms=score.simplex.ARMS,
                keys=prev["keys"],
                actions=head.ACTIONS,
                gains=values,
                partitionError=error,
                errors=errors,
                prefix=prefixes,
            )
            print(i, head.sha(path(folder, i)), error, flush=True)


def report(folder):
    prev = reference()
    keys = prev["keys"]
    main = np.array([k.endswith("/all") for k in keys])
    parts = []
    files = []
    for i in range(4):
        p = path(folder, i)
        files.append(head.sha(p))
        assert head.sha(head.path(i)) == prev["inputs"][i]
        with np.load(p) as z, np.load(head.path(i)) as origin:
            assert int(z["run"]) == 4974 + i and str(z["registration"]) == REG
            assert str(z["parent"]) == prev["inputs"][i] and z["keys"].tolist() == keys
            assert (
                tuple(z["groups"]) == GROUPS and tuple(z["arms"]) == score.simplex.ARMS
            )
            assert (
                tuple(z["methods"]) == head.METHODS
                and tuple(z["actions"]) == head.ACTIONS
            )
            assert max(z["errors"]) < 1e-14 and max(z["prefix"]) < 1e-8
            g = z["gains"]
            assert g.shape == (2, 24, 3, 8, 9, 9) and np.isfinite(g).all()
            assert (
                abs(g.sum(0) - origin["gains"]).max()
                == float(z["partitionError"])
                < 1e-14
            )
            parts.append(g)
    data = np.stack(parts, axis=1)
    results = {}
    for a, arm in enumerate(score.simplex.ARMS):
        old = prev["results"][arm]
        fits = [score.estimate(group[:, :, a], keys) for group in data]
        methods = {}
        for m in head.METHODS:
            f = [fit[m] for fit in fits]
            rows = np.sum([[fold["rows"] for fold in r["crossfit"]] for r in f], axis=0)
            avg = rows.mean(0)
            assert abs(avg - np.sum([r["means"] for r in f], axis=0)).max() < 1e-14
            gain = float(avg[main].mean())
            methods[m] = {
                "groups": dict(zip(GROUPS, f, strict=True)),
                "means": avg.tolist(),
                "main": avg[main].tolist(),
                "gain": gain,
                "change": gain - old[m]["gain"],
                "losses": [
                    k
                    for k, v in zip(keys, avg, strict=True)
                    if not k.endswith("/all") and v < 0
                ],
            }
            if m in ("relationOff", "corrected"):
                ref = old["corrected"]["crossfit"]
                train = np.sum(
                    [[w["trainGain"] for w in r["crossfit"]] for r in f], axis=0
                )
                error = float(abs(train - [w["trainGain"] for w in ref]).max())
                assert error < 1e-12
                methods[m].update(
                    maxTrainError=error,
                    maxHeldDifference=float(abs(rows - [w["rows"] for w in ref]).max()),
                )
        control = np.array([methods[n]["main"] for n in ("direct", "relationOff")])
        win = (np.array(methods["internal"]["main"]) > control).all(0)
        results[arm] = {
            "methods": methods,
            "jointWins": int(win.sum()),
            "passes": bool(win.all() and not methods["internal"]["losses"]),
        }
    return {
        "run": 4978,
        "registration": REG,
        "reference": head.sha(REF),
        "inputs": files,
        "keys": keys,
        "results": results,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--build", type=Path)
    p.add_argument("--folder", type=Path, default=head.ROOT)
    if not __debug__:
        p.error("Assertions required")
    args = p.parse_args()
    head.torch.set_num_threads(1)
    if args.build:
        build(args.build)
    else:
        print(
            json.dumps(report(args.folder), sort_keys=True, indent=2, allow_nan=False)
        )
