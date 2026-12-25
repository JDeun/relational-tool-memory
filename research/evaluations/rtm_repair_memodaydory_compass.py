"""Held-panel direction learning and matched-coverage confidence ablations."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_compass_fit as pair
import rtm_repair_memodaydory_compass_write as write
import rtm_repair_memodaydory_endpoint as early
from rtm_repair_memodaydory_compass_grade import grade
from rtm_repair_memodaydory_mistake_prepare import targets
from rtm_repair_memodaydory_recall import SOURCES, archive

REG = "e89925c4b3f9918fc670fdfbdf921c75ed272c93"
RELAY = "b0dc86b7f56804bec0badc8d4086f543806627f632f1e20d66dd2127f4605b15"
ARMS = (
    "relay",
    "scalar",
    "pair",
    "write",
    "analytic",
    "vote",
    "magnitude",
    "reverse",
    "matchedPair",
)
META = {
    "registration": REG,
    "orientation": early.SOURCE,
    "base": RELAY,
    "panels": [list(s) for s in SOURCES],
    "arms": list(ARMS),
    "fallbacks": [2, 8],
    "threshold": 0.25,
    "offset": 0.4,
    "budget": 0.05,
    "ridge": 1,
    "fold": "whole panel",
    "scope": "retrospective, pre-write states and stored continuation signs only",
}
EDITS = ("pair", "vote", "reverse")


def evidence(z, o, p):
    if (
        z.ndim != 1
        or not z.size
        or o.shape != (len(z), 2)
        or p.shape != z.shape
        or any(a.dtype != np.float64 or not np.isfinite(a).all() for a in (z, o, p))
    ):
        raise ValueError("Invalid held readouts")
    gate = np.where(abs(z) >= 0.25, np.clip(z, -1.0, 1.0), 0.0)
    s = np.where(z > 0, -1.0, 1.0)
    eligible = (gate != 0) & (abs(o) < 0.25).all(axis=-1)
    selected = eligible & (abs(p) >= 0.25)
    first = np.sign(o[:, 0] + s * o[:, 1])
    factors = np.stack((np.ones_like(s), s), axis=1) * abs(gate[:, None])
    proposed = factors * np.where(selected, np.sign(p), 0.0)[:, None]
    voted = factors * np.where(eligible, first, 0.0)[:, None]
    return {
        "gate": gate,
        "eligible": eligible,
        "selected": selected,
        "scales": np.stack((proposed, voted, -proposed)),
    }


def decide(z, o, p, full, widths, edits):
    """Build exits before consulting either stored fallback."""
    e = evidence(z, o, p)
    n = len(z)
    if (
        n % 4
        or full.shape != (2, n, 2)
        or full.dtype != np.float32
        or not np.isfinite(full).all()
        or widths.shape != (n // 4, 8)
        or widths.dtype != np.int64
        or (widths <= 0).any()
        or (widths > 2**20).any()
    ):
        raise ValueError("Unaligned fallback batch")
    g = e["gate"][:, None]
    strong = abs(o) >= 0.25
    sent = ~strong & strong[:, ::-1] & (g != 0)
    exits = np.broadcast_to(strong | sent, (9, n, 2)).copy()
    bits = np.where(sent, (o[:, ::-1] > 0) ^ (g > 0), o > 0)
    answer = np.broadcast_to(bits, exits.shape).copy()
    pair_sign = np.stack((p > 0, (p > 0) ^ (z > 0)), axis=-1)
    for j, score in (
        (1, o + 0.4 * e["scales"][1]),
        (3, edits["pair_edited"]),
        (4, edits["pair_direct"]),
        (5, edits["vote_edited"]),
        (6, np.where(o > 0, abs(edits["pair_edited"]), -abs(edits["pair_edited"]))),
        (7, edits["reverse_edited"]),
    ):
        if (
            score.shape != (n, 2)
            or score.dtype != np.float64
            or not np.isfinite(score).all()
        ):
            raise ValueError("Invalid second readout")
        accept = abs(score) >= 0.25
        support = e["eligible" if j in (1, 5) else "selected"]
        use = support & accept.any(axis=1)
        # Only an anchor above the cutoff can supply the weak report.
        result = np.where(accept, score > 0, (score[:, ::-1] > 0) ^ (g > 0))
        exits[j, use] = True
        answer[j, use] = result[use]
    for j, use in ((2, e["selected"]), (8, (exits[3] & ~exits[0]).any(1))):
        exits[j, use] = True
        answer[j, use] = pair_sign[use]
    remaining = (~exits).reshape(9, -1, 8).sum(-1)
    work = (8 * 43 + 9 * remaining) * widths.max(1)
    pred = np.where(exits[None], answer[None], full[:, None] > 0)
    return {**e, "stop": exits, "work": work, "pred": pred}


def inputs():
    h, _, ref, _ = archive()
    previous, other, _, full, widths = early.sources()
    if not np.array_equal(ref, other) or not np.array_equal(
        ref[:, 0], np.repeat(np.arange(3), 32)
    ):
        raise ValueError("Mismatched historical rows")
    return h, ref.astype(np.int64), previous, full, widths


def train_fold(h, ref, panel):
    held = ref[:, 0] == panel
    if (
        held.sum() != 32
        or len(h) != 96
        or np.unique(ref[~held, 3]).size != 16
        or np.intersect1d(ref[held, 3], ref[~held, 3]).size
    ):
        raise ValueError("A related observation crossed the fold")
    # Obtain targets only for the other two panels, in archive order.
    train_y = np.concatenate(
        [
            targets(seed)[0].reshape(-1, 2)
            for i, (_, seed, _) in enumerate(SOURCES)
            if i != panel
        ]
    )
    return held, h[~held], train_y


def capture():
    h, ref, previous, full, widths = inputs()
    z, o = previous["z"], previous["orientation"]
    weights = []
    scores = []
    for i in range(3):
        held, train, y = train_fold(h, ref, i)
        weights.append(pair.fit(train, y))
        s = np.where(z[held] > 0, -1, 1)
        scores.append(pair.predict(h[held], s, weights[-1]))
    p = np.concatenate(scores)
    scales = evidence(z, o, p)["scales"]
    edits = {}
    for j, tag in enumerate(EDITS):
        outputs = []
        for i in range(3):
            rows = ref[:, 0] == i
            outputs.append(
                write.apply(h[rows], previous[f"orientation{i}"], scales[j, rows])
            )
        for k in outputs[0]:
            edits[tag + "_" + k] = np.concatenate([x[k] for x in outputs])
    return {
        "ref": ref,
        "pairWeights": np.stack(weights),
        "pairScores": p,
        "z": z,
        "orientation": o,
        **decide(z, o, p, full, widths, edits),
        **edits,
    }


def scalar_check(raw, full, widths):
    """Independently resolve every individual decision in its original pair."""
    z, o, p = raw["z"], raw["orientation"], raw["pairScores"]
    for i, (rel, read, pair_score) in enumerate(zip(z, o, p, strict=True)):
        g = min(abs(rel), 1.0) if abs(rel) >= 0.25 else 0.0
        same = rel <= 0
        vote = np.sign(read[0] + (read[1] if same else -read[1]))
        direction = np.array([1.0, 1.0 if same else -1.0])
        available = max(abs(read)) < 0.25 and g != 0
        chosen = available and abs(pair_score) >= 0.25
        if available != raw["eligible"][i] or chosen != raw["selected"][i]:
            raise ArithmeticError("Wrong support")
        scale = g * np.sign(pair_score) * direction if chosen else np.zeros(2)
        voted = g * vote * direction if available else np.zeros(2)
        if not np.array_equal(raw["scales"][:, i], np.stack([scale, voted, -scale])):
            raise ArithmeticError("Wrong write strength")
        for arm in range(9):
            values = read
            if available:
                if arm == 1:
                    values = read + 0.4 * voted
                if arm == 5:
                    values = raw["vote_edited"][i]
                if chosen:
                    if arm == 2:
                        values = pair_score * direction
                    if arm == 3:
                        values = raw["pair_edited"][i]
                    if arm == 4:
                        values = raw["pair_direct"][i]
                    if arm == 6:
                        values = abs(raw["pair_edited"][i]) * np.where(
                            read > 0, 1.0, -1.0
                        )
                    if arm == 7:
                        values = raw["reverse_edited"][i]
                    if arm == 8 and max(abs(raw["pair_edited"][i])) >= 0.25:
                        values = pair_score * direction
            for j in range(2):
                peer = 1 - j
                decision = None
                if abs(values[j]) >= 0.25:
                    decision = values[j] > 0
                elif g and abs(values[peer]) >= 0.25:
                    decision = (values[peer] > 0) == same
                if (decision is not None) != raw["stop"][arm, i, j]:
                    raise ArithmeticError("Wrong exit")
                expected = decision if decision is not None else full[:, i, j] > 0
                if not np.all(raw["pred"][:, arm, i, j] == expected):
                    raise ArithmeticError("Incorrect fallback or early prediction")
    for arm, keep in enumerate(~raw["stop"]):
        for b, row in enumerate(widths):
            survivors = sum(int(v) for v in keep[4 * b : 4 * b + 4].flat)
            steps = sum(8 if j <= 42 else survivors for j in range(52))
            if int(max(row)) * steps != raw["work"][arm, b]:
                raise ArithmeticError("Unexpected work")
    return True


def score(path, seal):
    raw = io.load(path, seal)
    if any(json.loads(path.read_text()).get(k) != v for k, v in META.items()):
        raise ValueError("Mismatched metadata")
    recreated = capture()
    if set(raw) != set(recreated) or any(
        raw[k].shape != v.shape
        or raw[k].dtype != v.dtype
        or raw[k].tobytes() != v.tobytes()
        for k, v in recreated.items()
    ):
        raise ArithmeticError("Nonreproducible held predictions")
    del recreated
    h, ref, prev, full, widths = inputs()
    existing = io.load(io.ROOT / "rtm-dory2-relay-fc6e69e0f/relay.json", RELAY)
    for actual, verified in (
        (ref, existing["ref"]),
        (raw["pred"][:, 0], existing["pred"][:, 1]),
        (raw["stop"][0], existing["exitmask"][1]),
        (raw["work"][0], existing["paddedTokenLayers"][1]),
    ):
        if not np.array_equal(actual, verified):
            raise ArithmeticError("Relay baseline changed")
    scalar_check(raw, full, widths)
    fits = []
    for i, w in enumerate(raw["pairWeights"]):
        held, train, y = train_fold(h, ref, i)
        fits.append(pair.audit(train, y, w))
        o = prev["orientation"][held]
        original = write.apply(h[held], prev[f"orientation{i}"], np.zeros_like(o))[
            "edited"
        ]
        np.testing.assert_allclose(o, original, rtol=2e-11, atol=2e-11)
        np.testing.assert_array_equal(abs(o) >= 0.25, abs(original) >= 0.25)
        np.testing.assert_array_equal(o > 0, original > 0)
    audits = {}
    for name in EDITS:
        prefix = name + "_"
        trace = {k[len(prefix) :]: v for k, v in raw.items() if k.startswith(prefix)}
        audits[name] = write.audit(trace)
    if not np.array_equal(raw["pair_delta"], -raw["reverse_delta"]):
        raise ArithmeticError("Reversal mismatch")
    yes = np.concatenate([targets(seed)[0].reshape(-1, 2) for _, seed, _ in SOURCES])
    result = grade(raw, yes)
    if not result["sameAs4"]:
        raise ArithmeticError("Unequal direct and hidden predictions")
    z = raw["z"]
    relation = (yes[:, 0] ^ yes[:, 1]) == (z > 0)
    p = raw["pairScores"]
    table = []
    for i in np.flatnonzero(raw["eligible"]):
        table.append(
            {
                "pair": int(i),
                "situation": int(ref[i, 3]),
                "question": int(ref[i, 4]),
                "language": int(ref[i, 5]),
                "relationCorrect": bool(relation[i]),
                "selected": bool(raw["selected"][i]),
                "pairScore": float(p[i]),
                "aDirectionCorrect": bool((p[i] > 0) == yes[i, 0]),
                "extraArms": np.flatnonzero(raw["stop"][:, i].all(-1)).tolist(),
                "hits": (raw["pred"][:, :, i] == yes[i]).sum(-1).tolist(),
            }
        )
    return {
        "seal": seal,
        "registration": REG,
        "fits": fits,
        "writes": audits,
        "eligible": table,
        "reproduced": True,
        "scalarCheck": True,
        "scalarAddsError": bool(any(result["paths"]["1"]["newWrong"])),
        **result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("collect", "score"))
    parser.add_argument("path", type=Path)
    parser.add_argument("--seal")
    args = parser.parse_args()
    if args.stage == "collect":
        if args.seal or args.path.exists() or args.path.with_suffix(".npz").exists():
            raise ValueError("Require fresh output")
        args.path.parent.mkdir(exist_ok=True, parents=True)
        io.save(args.path, META, capture())
    elif args.seal:
        print(json.dumps(score(args.path, args.seal), allow_nan=False, sort_keys=True))
    else:
        parser.error("Scoring requires --seal")
