"""Grade public forecasts and optionally validate private, held-out traces."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_repair_memodaydory_switch_pass as job
import rtm_repair_memodaydory_weave_study as weave
from rtm_repair_memodaydory_ladder_metrics import score
from rtm_repair_memodaydory_ladder_pass import ARMS as PRIOR
from rtm_repair_memodaydory_ladder_public import read_seal
from rtm_repair_memodaydory_ladder_train import labels
from rtm_repair_memodaydory_switch_route import ARMS

WEAVE = "rtm-dory2-weave-1d3707d11"
LADDER = "rtm-dory2-ladder-f86cbe711"


def read(folder):
    digests = {
        s.split()[1]: s.split()[0]
        for s in (folder / "outputs.sha256").read_text().splitlines()
    }
    path = folder / "decisions.json"
    if job.io.sha(path) != digests["decisions.json"]:
        raise ValueError("Unsealed predictions")
    doc = json.loads(path.read_text())
    bits = np.asarray(doc["bits"])
    if (
        bits.dtype != np.bool_
        or bits.shape != (8, len(ARMS), 24)
        or doc != job.discrete(bits, digests["trace.json"])
    ):
        raise ValueError("Unexpected public panel")
    return bits, digests


def armset(folder, bits):
    arms = {name: bits[:, j].reshape(8, 6, 2, 2) for j, name in enumerate(ARMS)}
    past, _ = read_seal(folder.parent / LADDER)
    for j, k in enumerate(PRIOR):
        if k not in ("bad", "restored"):
            arms["ladder_" + k] = past[:, j].reshape(8, 6, 2, 2)
    previous, _ = weave.read(folder.parent / WEAVE)
    for j, k in enumerate(weave.trial.ARMS):
        if k in ("edited", "restore"):
            continue
        for i, seed in enumerate(weave.trial.SEEDS):
            arms[str(seed) + "_" + k] = previous[i, :, j].reshape(8, 6, 2, 2)
    return arms


def scalar(values, y, report):
    ref = values["positive"]
    for name, a in values.items():
        expected = report["arms"][name]
        hits = [0] * 8
        pair = win = loss = 0
        for t in range(8):
            for c in range(6):
                for l in range(2):
                    complete = True
                    for s in range(2):
                        ok = bool(a[t, c, l, s] == y[t, c, s])
                        good = bool(ref[t, c, l, s] == y[t, c, s])
                        hits[t] += int(ok)
                        win += int(good and not ok)
                        loss += int(ok and not good)
                        complete &= ok
                    pair += int(complete)
        if [sum(hits), hits, pair, win, loss] != [
            expected[k] for k in ("hits", "byTool", "both", "gains", "losses")
        ]:
            raise ArithmeticError("Public count disagreement")


def public(folder):
    bits, _ = read(folder)
    y = labels(folder.parent)
    values = armset(folder, bits)
    controls = tuple(
        k for k in values if k not in ("positive", "edited", "withdrawn", "restored")
    )
    metrics = score(values, y, controls)
    scalar(values, y, metrics)
    a = metrics["arms"]
    return {
        "registration": job.REGISTER,
        "trainingOnly": True,
        "observations": int(y.size),
        "metrics": metrics,
        "jointGateGain": a["positive"]["hits"]
        > max(a[k]["hits"] for k in ("common", "zero")),
        "sameDecisionsAsFolded": bool(
            np.array_equal(values["positive"], values["folded"])
        ),
        "activationFilesPublished": False,
    }


def differences(a, b):
    change = np.abs(a.astype(float) - b.astype(float)).reshape(192, -1).max(axis=1)
    return {
        "changed": int((change > 0).sum()),
        "max": float(change.max()),
        "median": float(np.median(change)),
    }


def measure(z, heads):
    bits = z["bits"]

    def flips(k):
        return bits[:, 0] != bits[:, ARMS.index(k)]

    def rank_shift(key):
        return z["positive_weights"].argmax(-1) != z[key + "_weights"].argmax(-1)

    changes = {}
    for k in (
        "fixedQ",
        "fixedK",
        "fixedBoth",
        "zero",
        "folded",
        "edited",
        "withdrawn",
        "restored",
    ):
        ranks = rank_shift(k)
        shifts = ranks.any(-1)
        changes[k] = {
            "byHead": int(ranks.sum()),
            "rows": int(shifts.sum()),
            "both": int((shifts & flips(k)).sum()),
            "maxAttention": differences(z["positive_weights"], z[k + "_weights"]),
        }
    bank = z["bank_indices"]
    overlap = [
        [
            len(set(f[0]) & set(f[1])),
            len(set(f[0]) & set(f[2])),
            len(set(f[1]) & set(f[2])),
        ]
        for f in bank
    ]
    direction = {}
    for name in ("zero", "edited", "withdrawn", "restored"):
        direction[name] = {
            k: differences(z["positive_" + k], z[name + "_" + k])
            for k in ("choice", "slots", "h6", "middle", "query", "key", "h12", "h13")
            # Zero changes only displacement. Its input slots are shared, not saved twice.
            if (name, k) != ("zero", "slots")
        }
    for mode in ("edited", "withdrawn", "restored"):
        direction[mode]["changedPosteriors"] = int(
            (heads["active_mass"] != heads[mode + "_mass"]).any(-1).sum()
        )
    a = z["positive_pre"]
    b = a + z["positive_delta"]
    cross = (a > 0) != (b > 0)
    return {
        "heads": z["positive_query"].shape[-2],
        "innerWidth": z["bank_template"].shape[-1],
        "gateCrossings": int(cross.sum()),
        "gateTotal": int(cross.size),
        "gateRows": int(cross.any((-1, -2)).sum()),
        "queryGateRows": int(cross[:, :, 2].any(-1).sum()),
        "byChoice": np.bincount(z["positive_choice"].ravel(), minlength=3).tolist(),
        "overlap": overlap,
        "ranks": changes,
        "effects": direction,
        "maxFoldedDifference": float(
            abs(z["scores"][:, 0] - z["scores"][:, ARMS.index("folded")]).max()
        ),
        "minimumAbsoluteScore": float(abs(z["scores"][:, 0]).min()),
        "flips": {k: int(flips(k).sum()) for k in ARMS},
        "tangentH6": differences(z["positive_h6"], z["tangent_h6"]),
    }


def audit(folder):
    from rtm_repair_memodaydory_switch_replay import verify

    bits, digests = read(folder)
    p = folder / "trace.json"
    z = job.io.load(p, digests["trace.json"])
    meta = json.loads(p.read_text())
    if not meta.pop("torch") or meta != {**job.expected(), "raw": digests["trace.npz"]}:
        raise ValueError("Wrong worker")
    if job.io.sha(folder / "heads.npz") != job.HEADS or not all(
        np.isfinite(x).all() for x in z.values()
    ):
        raise ValueError("Bad training data or trace")
    if not np.array_equal(z["scores"] > 0, bits) or not np.array_equal(z["bits"], bits):
        raise ArithmeticError("Decisions do not match scores")
    with np.load(folder / "heads.npz", allow_pickle=False) as archive:
        heads = dict(archive)
    h = weave.trial.passive(folder.parent / LADDER)[0][0]
    replay = verify(z, heads, h)
    stats = measure(z, heads)
    result = public(folder)
    a = result["metrics"]["arms"]
    changed = (
        stats["ranks"]["fixedBoth"]["rows"] > 0 and stats["flips"]["fixedBoth"] > 0
    )
    return {
        **result,
        "diagnostics": stats,
        "replay": replay,
        "retrievalGain": bool(
            changed and a["positive"]["hits"] > a["fixedBoth"]["hits"]
        ),
        "adoption": False,
    }


if __name__ == "__main__":
    mode, path = sys.argv[1:]
    print(
        json.dumps(
            {"public": public, "audit": audit}[mode](Path(path)),
            sort_keys=True,
            allow_nan=False,
        )
    )
