"""Retired-panel stress test for replacing one bilingual source situation."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_relay_exit as relay
import rtm_repair_memodaydory_witness as fit
from rtm_repair_memodaydory_revise_check import verify
from rtm_repair_memodaydory_revise_fitcheck import verify as verify_fit

META = {
    "registration": "ab7aec451aa56b26d7714cdad30af912b8a71278",
    "baseline": "b0dc86b7f56804bec0badc8d4086f543806627f632f1e20d66dd2127f4605b15",
    "witness": relay.META["witness"],
    "variants": "unchanged then ascending groups each delete then code 0..15",
    "bit": "kind*2+endpoint, positive if set",
    "threshold": 0.25,
    "policies": ["transfer", "everyDecision", "sourceSign"],
    "primary": 1,
    "continuations": [2, 8],
}


def replacements(yes, group, kind):
    if (
        yes.dtype != bool
        or yes.ndim != 2
        or yes.shape[1] != 2
        or group.shape != (len(yes),)
        or not len(yes)
        or kind.shape != group.shape
        or group.dtype != np.int64
        or kind.dtype != np.int64
        or (group < 0).any()
        or not np.isin(kind, (0, 1)).all()
    ):
        raise ValueError("Expected bilingual binary training labels")
    for situation in np.unique(group):
        use = group == situation
        if not np.array_equal(np.bincount(kind[use], minlength=2), [2, 2]):
            raise ValueError("One situation must have two translations per question")
        shifts = kind[use, None] * 2 + np.arange(2)
        options = np.repeat(yes[None], 16, axis=0)
        options[:, use] = ((np.arange(16)[:, None, None] >> shifts) & 1).astype(bool)
        original = np.flatnonzero((options == yes).all((1, 2)))
        if len(original) != 1:
            raise ValueError("Translations had different labels")
        yield situation, use, options, int(original[0])


def stress(train, test, yes, group, kind):
    """Hold test inputs constant and recompute rounded coefficients after each intervention."""
    base = fit.labels(yes)
    w = [fit.solve(x, y) for x, y in zip(train, base, strict=True)]
    baseline = [a @ b.astype(float) for a, b in zip(test, w, strict=True)]
    predictions = [[b] for b in baseline]
    matrices = [x.reshape(-1, x.shape[-1]) for x in train]
    grams = [x @ x.T + np.eye(len(x)) for x in matrices]
    manifest = [[-1, -2]]
    for g, mask, options, original in replacements(yes, group, kind):
        manifest.extend([int(g), k] for k in range(-1, 16))
        target = [fit.labels(y) for y in options]
        for j, x in enumerate(train):
            removed = fit.solve(x[~mask], base[j][~mask])
            predictions[j].append(test[j] @ removed.astype(float))
            for k, y in enumerate(target):
                b = np.linalg.solve(grams[j], y[j].ravel())
                new = (matrices[j].T @ b).astype(np.float32)
                pred = test[j] @ new.astype(float)
                if k == original and (
                    w[j].tobytes() != new.tobytes()
                    or pred.tobytes() != baseline[j].tobytes()
                ):
                    raise ArithmeticError("Restored coefficients or scores changed")
                predictions[j].append(pred)
    return (
        np.stack(predictions[0]),
        np.stack(predictions[1]),
        np.array(manifest, np.int64),
    )


def decisions(z, o):
    if (
        z.ndim != 2
        or not z.size
        or o.shape != (*z.shape, 2)
        or o.dtype != np.float64
        or z.dtype != np.float64
        or not np.isfinite(z).all()
        or not np.isfinite(o).all()
    ):
        raise ValueError("Invalid predictions")
    strong = np.abs(o) >= 0.25
    transfer = ~strong & strong[:, :, ::-1] & (np.abs(z[:, :, None]) >= 0.25)
    active = strong | transfer
    own = o > 0
    conflict = z[:, :, None] > 0
    bit = np.where(transfer, own[:, :, ::-1] ^ conflict, own)
    stay = (active & (bit == bit[0])).all(0)
    same = (own == own[0]).all(0)
    source = np.where(
        transfer[0], same[:, ::-1] & (conflict == conflict[0]).all(0), same
    )
    exits = np.stack([active[0], stay, active[0] & source])
    return exits, active, bit, transfer


def folds(rows, yes, ref):
    for j in range(3):
        held = ref[:, 0] == j
        groups = ref[~held, 3]
        if (
            held.sum() != 32
            or len(np.unique(groups)) != 16
            or np.intersect1d(groups, ref[held, 3]).size
        ):
            raise ValueError("Train and evaluation groups overlap")
        yield (
            held,
            (
                tuple(a[~held] for a in rows),
                tuple(a[held] for a in rows),
                yes[~held],
                groups,
                ref[~held, 4],
            ),
        )


def capture():
    rows, yes, ref, _, full, widths = fit.data()
    old = io.load(io.ROOT / "rtm-dory2-witness-4a0b9b96e/witness.json", META["witness"])
    z = np.empty((273, 96))
    o = np.empty((273, 96, 2))
    manifests = []
    for held, entries in folds(rows, yes, ref):
        z[:, held], o[:, held], desc = stress(*entries)
        manifests.append(desc)
    if (
        not np.array_equal(ref, old["ref"])
        or not np.array_equal(z[0], old["z"])
        or not np.array_equal(o[0], old["orientation"])
    ):
        raise ArithmeticError("Changed unperturbed baseline")
    stop, _, bit, _ = decisions(z, o)
    pred = np.where(stop[None], bit[0], full[:, None] > 0)
    work = (43 * 8 + 9 * (~stop).reshape(3, -1, 8).sum(-1)) * widths.max(axis=1)
    return {
        "ref": ref,
        "manifest": np.stack(manifests),
        "z": z,
        "o": o,
        "stop": stop,
        "pred": pred,
        "work": work,
    }


def risks(active, bit, transfer, variants, mask):
    prior = active[0] & mask
    used = active[variants]
    opposite = used & (bit[variants] != bit[0])
    change = used & (transfer[variants] != transfer[0])
    drops = ~used

    def count(a):
        return int((prior & a.any(axis=0)).sum())

    return {
        "initial": int(prior.sum()),
        "anyOpposite": count(opposite),
        "anyAbstention": count(drops),
        "anySourceChange": count(change),
        "unchangedDecision": int(prior.sum()) - count(drops | opposite),
        "oppositeInstances": int((prior & opposite).sum()),
        "abstentionInstances": int((prior & drops).sum()),
    }


def score(path, digest):
    raw = io.load(path, digest)
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in META.items()):
        raise ValueError("Invalid metadata")
    rows, yes, ref, _, full, widths = fit.data()
    baseline = io.load(
        io.ROOT / "rtm-dory2-relay-fc6e69e0f/relay.json", META["baseline"]
    )
    z, o, stop, pred, work = (raw[k] for k in ("z", "o", "stop", "pred", "work"))
    if (
        not np.array_equal(ref, raw["ref"])
        or not np.array_equal(baseline["pred"][:, 1], pred[:, 0])
        or not np.array_equal(baseline["exitmask"][1], stop[0])
        or not verify(z, o, stop, pred, full)
    ):
        raise ValueError("Incorrect policy")
    for j, (held, entries) in enumerate(folds(rows, yes, ref)):
        manifest = [[-1, -2]] + [
            [g, k] for g in sorted(set(entries[3])) for k in range(-1, 16)
        ]
        if not np.array_equal(raw["manifest"][j], manifest) or not verify_fit(
            *entries, z[:, held], o[:, held]
        ):
            raise ValueError("Unverified corrections")
    kept = (~stop).reshape(3, -1, 8).sum(-1)
    relay.check_work(stop, kept, work, widths)
    _, active, bit, transfer = decisions(z, o)
    drop = np.arange(1, len(z), 17)
    change = np.setdiff1d(np.arange(1, len(z)), drop)
    risk = {}
    for tag, vs in (
        ("delete", drop),
        ("replace", change),
        ("either", np.arange(1, len(z))),
    ):
        risk[tag] = {
            k: risks(active, bit, transfer, vs, m)
            for k, m in (
                ("direct", ~transfer[0]),
                ("transfer", transfer[0]),
                ("all", np.ones_like(transfer[0])),
            )
        }
    report = relay.early.metrics(pred, yes, ref[:, 3] >= 0)
    return {
        "seal": digest,
        "metrics": report,
        "risk": risk,
        "exitCount": stop.sum((1, 2)).tolist(),
        "transferCount": (stop & transfer[0]).sum((1, 2)).tolist(),
        "panels": [relay.early.metrics(pred, yes, ref[:, 0] == j) for j in range(3)],
        "work": work.sum(1).tolist(),
        "restored": 48,
        "pass": bool(
            stop[1].sum() >= 96 and not np.asarray(report["lost"])[:, 1].any()
        ),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--seal")
    args = p.parse_args()
    path = args.folder / "revise.json"
    if args.seal:
        print(json.dumps(score(path, args.seal), allow_nan=False, sort_keys=True))
    else:
        io.save(path, META, capture())
