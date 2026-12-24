"""Freeze fully crossed synthetic decisions and finite GDP responses before grading."""

import argparse
import json
import math
from hashlib import sha256
from itertools import product
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import torch
from rtm_repair_memodaydory_delta import address, correction
from rtm_repair_memodaydory_inner import Edit, factors
from rtm_repair_memodaydory_model import recurrent, unit
from rtm_repair_memodaydory_pulse_model import retain
from rtm_repair_memodaydory_relayedit import project

REG = "f41c8a0ddba58caddba73eddc42aa866d968ce21"
SIGNS = (-1, 1)
META = {
    "registration": REG,
    "synthetic": True,
    "policies": ["old", "sticky", "history", "current", "soft"],
    "arms": ["base", "repeat", "retain", "lateProtect", "joint", "direct"],
    "budget": {"control": 6, "target": 2},
    "rows": "old A, old B, unused zero, desired A, angle between addresses index, height index, steps, interference angle index",
    "events": "historical high, reset report, A1 relative response, A2 relative response, six control successes",
    "scores": "arm by row by address",
    "edits": "lateProtect and joint by row by first-column coordinate",
    "stageHashes": "clean, corrupted, repaired, withdrawn. Each hashes the sign bits in order of policy, event, old A, old B, geometry, arm, address.",
}


def decide(events):
    """Sum likelihoods for the two final states. No evaluation link is used."""
    high, reset, x, y, k = events.T

    def posterior(boundary, weight):
        total = np.zeros((2, len(events)), np.int64)
        sign = np.array(SIGNS)[:, None]
        for p, prior in ((10, 4 - weight), (15, weight)):
            controls = p**k * (16 - p) ** (6 - k)
            first = np.where(x == sign, p, 16 - p)
            second = np.where(y == sign, p, 16 - p)
            # First report informs reliability only if a reset is reported.
            likelihood = np.where(boundary, first[0] + 3 * first[1], 4 * first)
            total += prior * controls * likelihood * second
        return np.where(3 * total[1] >= total[0], 1, -1)

    soft = 1 + 2 * high
    return np.stack(
        [
            np.ones_like(high),
            posterior(0, soft),
            posterior(reset, 4 * high),
            posterior(reset, 2),
            posterior(reset, soft),
        ]
    )


def minimum(axes, state, goal):
    """Shortest first-column correction under two signed margin constraints."""
    normals = axes * goal[..., None]
    rhs = 0.0005 - (normals * state[:, None, :]).sum(-1)
    both = torch.linalg.solve(normals, rhs[..., None]).squeeze(-1)
    candidates = torch.stack(
        (
            torch.zeros_like(both),
            normals[:, 0] * rhs[:, 0, None],
            normals[:, 1] * rhs[:, 1, None],
            both,
        ),
        1,
    )
    ok = (normals @ candidates.transpose(-1, -2) >= rhs[..., None] - 1e-14).all(1)
    if not ok.any(dim=1).all():
        raise ArithmeticError("Missing feasible margin intersection")
    lengths = candidates.norm(dim=2).masked_fill(~ok, torch.inf)
    return candidates[torch.arange(len(axes)), lengths.argmin(1)]


def final_state(k, v, decay, beta):
    """Run the one-head recurrence up to the last interfering token, before both queries."""
    key = unit(k[:, :, 0, 0])
    state = k.new_zeros(len(k), 2, 2)
    for i in range(8):
        u = key[:, i, :, None]
        state = state * decay[:, i].exp()[:, :, None]
        residual = v[:, i, 0, 0, None, :] - u.mT @ state
        state = state + u @ (beta[:, i, 0, :, None] * residual)
    return state


def geometry():
    rows = np.array(
        list(
            product(SIGNS, SIGNS, (0,), SIGNS, range(3), range(3), (0, 1, 4), range(8))
        ),
        np.int64,
    )
    data, levels = project(rows)
    q, k, v, decay, beta = data
    old, other, _, desired, _, _, n, _ = levels
    base = recurrent(*data)
    prior = base[:, 7:, 0, 0]
    when = torch.full_like(old, 3)
    value = base.new_zeros(len(rows), 1, 2)
    value[:, 0, 0] = desired.double() * 0.05 * (old != desired)
    u, w = factors(k, base, Edit(0, when, when, when - 1, value, True, True))
    shifted = correction(q, k, decay, beta, when, u, w, neighbor=k[:, 2, 0])
    saved = retain(q, decay, when, torch.full_like(old, 8), u, w, False)
    state = final_state(k, v, decay, beta)
    axes = q[:, 7:, 0]
    reader = unit(axes) / math.sqrt(2)
    goal = torch.stack([desired, other], 1).double()
    cap = torch.minimum(
        0.05 * 0.98 ** n.double(), 0.05 * torch.linalg.matrix_norm(state)
    )
    wrong = (prior[:, 0] > 0) != (desired > 0)
    protect = address(axes[:, 0], axes[:, 1], True) * (cap * wrong * desired)[:, None]
    solution = minimum(axes, state[:, :, 0], goal)
    feasible = solution.norm(dim=-1) <= cap + 1e-12
    joint = torch.where(feasible[:, None], solution, protect)
    edits = torch.stack([protect, joint])
    # One simultaneous update; queries are never fed back as new responses.
    delta = torch.stack([edits, torch.zeros_like(edits)], -1)
    late = state[None] + delta
    scores = torch.stack(
        [
            prior,
            prior + shifted[:, 7:, 0, 0],
            prior + saved[:, 7:, 0, 0],
            *(reader @ late)[..., 0],
            goal,
        ]
    )
    restored = reader @ (late[1] - delta[1])
    np.testing.assert_allclose(restored[..., 0], prior, rtol=0, atol=1e-12)
    return {
        "rows": rows,
        "scores": scores.numpy(),
        "edits": edits.numpy(),
        "feasible": feasible.numpy(),
        "restored": restored[..., 0].numpy(),
    }


def stage_hash(decision, scores):
    # Factorize the cross product. No hidden state, reliability or evaluation label.
    cube = (scores > 0).reshape(6, 2, 2, 2, 216, 2).transpose(1, 2, 3, 4, 0, 5)
    signs = np.array(SIGNS)[None, None, :] * decision[:, :, None]
    absolute = ((signs + 1) // 2)[..., None]
    bits = cube[np.arange(2)[:, None], np.arange(2), absolute]
    return np.frombuffer(sha256(bits.tobytes()).digest(), dtype=np.uint8)


def freeze():
    events = np.array(list(product((0, 1), (0, 1), SIGNS, SIGNS, range(7))), np.int64)
    raw = geometry()
    view = events.copy()
    stages = {}
    for name in ("decision", "corrupted", "repaired", "rollback"):
        if name != "decision":
            view[:, 1] ^= 1
        stages[name] = decide(view)
    hashes = np.stack(
        [stage_hash(decision, raw["scores"]) for decision in stages.values()]
    )
    return {**raw, "events": events, **stages, "stageHashes": hashes}


def audit(raw):
    from rtm_repair_memodaydory_epochcheck import verify as check_geometry
    from rtm_repair_memodaydory_epochpolicy import verify as check_policy

    policy = check_policy(raw)
    geometry_check = check_geometry(raw)
    np.testing.assert_array_equal(raw["rollback"], raw["corrupted"], strict=True)
    # Independent expansion by row labels, without relying on the freeze reshape.
    index = raw["rows"][:, [0, 3]]
    expected = []
    for name in ("decision", "corrupted", "repaired", "rollback"):
        digest = sha256()
        blocks = {
            d: (
                raw["scores"][:, index[:, 0] * index[:, 1] == d].transpose(1, 0, 2) > 0
            ).tobytes()
            for d in SIGNS
        }
        for d in raw[name].flat:
            digest.update(blocks[d])
        expected.append(np.frombuffer(digest.digest(), np.uint8))
    np.testing.assert_array_equal(raw["stageHashes"], np.stack(expected), strict=True)
    if not np.array_equal(raw["stageHashes"][:2], raw["stageHashes"][2:]):
        raise ValueError("Predictions not restored")
    return {
        "geometry": geometry_check,
        "policy": policy,
        "stagePredictionsRestored": True,
    }


def run(command, folder, digest=None):
    path = folder / "epoch.json"
    if command == "freeze":
        io.save(path, META, freeze())
        return
    if command != "verify" or not digest:
        raise ValueError("Missing prediction seal")
    raw = io.load(path, digest)
    if json.loads(path.read_text()) != {
        **META,
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Registration changed")
    checks = audit(raw)
    from rtm_repair_memodaydory_epochgrade import grade

    return {"seal": digest, "audit": checks, "result": grade(raw)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("command", choices=["freeze", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("digest", nargs="?")
    args = p.parse_args()
    out = run(args.command, args.folder, args.digest)
    if out is not None:
        print(json.dumps(out, sort_keys=True, allow_nan=False))
