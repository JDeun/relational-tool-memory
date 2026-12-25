"""CPU toy trajectories for the registered two-stage endpoint test."""

import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_core as core
import torch
from rtm_repair_memodaydory_head_toy import fixture
from rtm_repair_memodaydory_shadow_study import difference, equality
from rtm_repair_memodaydory_step43_model import MODES, Step43

REG = "020d5fae3fe395d54cd9f9f400a79e538b7aae69"
SEEDS = tuple(range(985301, 985333))
EPS = {"float32": 2e-5, "float64": 1e-12}
PATHS = (*MODES, "reapplied")
CONTROLS = ("virtual43", "plain43", "direct42")


def meta():
    return {
        "registration": REG,
        "secondary": "5478fff27b45cce915787114acfbe0337b44a77d",
        "seeds": list(SEEDS),
        "paths": list(PATHS),
        "eps": EPS,
        "torch": str(torch.__version__),
        "threads": 1,
        "chunk": 2,
        "loops": 1,
        "threshold": 0.25,
        "radius": 0.05,
        "controls": list(CONTROLS),
    }


@torch.no_grad()
def sample(dtype, seed):
    cfg, w, ids, loc, heads = fixture(dtype, seed)
    net = Step43(cfg, w, chunk=2)
    with patch.object(core, "YN", (1, 2)):
        results = [net.step43(ids, loc, heads, mode) for mode in (*MODES, "write43")]
    return {k: torch.stack([r[k] for r in results]).numpy() for k in results[0]}


def sweep():
    raw = {}
    for key in EPS:
        trials = [sample(getattr(torch, key), seed) for seed in SEEDS]
        for k in trials[0]:
            raw[key + "_" + k] = np.stack([row[k] for row in trials])
    return raw


def _route(scores, raw, allowed):
    vote = scores > 0
    strong = (np.abs(scores) >= 0.25) & allowed
    transfer = np.zeros(8, bool)
    for i in range(8):
        if allowed[i] and not strong[i] and strong[i ^ 1] and abs(raw[i // 2]) >= 0.25:
            vote[i] = vote[i ^ 1] ^ (raw[i // 2] > 0)
            transfer[i] = True
    return vote, strong, transfer, allowed & ~(strong | transfer)


def reference(dense, heads, mode):
    theta, proxy = heads[1].numpy(), heads[3].numpy()
    h = dense["h42"]
    erase = mode == "erase43"
    raw = np.zeros(4, h.dtype) if erase else dense["raw"]
    a = np.zeros(8, h.dtype) if erase else dense["amplitude"]
    family = (
        "write"
        if mode in ("write43", "write42", "reapplied")
        else "reverse"
        if mode == "reverse43"
        else "plain"
    )
    first_read = "plain" if erase else "reverse" if mode == "reverse43" else "write"
    second_read = "plain" if mode == "plain43" else first_read

    def displacement(name):
        if name == "plain":
            return np.zeros_like(h)
        return dense["delta"] if name == "write" else -dense["delta"]

    def unit(x):
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)

    def score(x):
        return unit(x) @ theta[:-1] + theta[-1]

    delta = displacement(family)
    post = h + delta
    first_score = score(h + displacement(first_read))
    bits, strong, sent, first = _route(first_score, raw, np.ones(8, bool))
    see = first & (not mode.endswith("42"))
    preview = np.where(see[:, None], dense[second_read + "43"], 0)
    second_score = np.where(see, score(preview), 0)
    vote, strong43, sent43, _ = _route(second_score, raw, see)
    pending = first & ~(strong43 | sent43)
    bits[strong43 | sent43] = vote[strong43 | sent43]
    tail = np.where(pending, dense[family + "Final"], 0)
    final = tail.copy()
    if mode == "proxy43":
        change = a * (unit(h) @ proxy)
        final[pending] += change[pending]
    bits[pending] = final[pending] > 0
    reuse = pending & see & (post == h + displacement(second_read)).all(axis=1)
    return {
        "h42": h,
        "raw": raw,
        "amplitude": a,
        "delta": delta,
        "post": post,
        "score": first_score,
        "bits": bits,
        "strong": strong,
        "sent": sent,
        "first": first,
        "preview": preview,
        "score43": second_score,
        "strong43": strong43,
        "sent43": sent43,
        "pending": pending,
        "reuse": reuse,
        "tail": tail,
        "final": final,
    }


def verify_one(data, dtype, seed, anchor=False):
    from rtm_repair_memodaydory_step43_cost import analyze
    from rtm_repair_memodaydory_step43_dense import anchored, dense

    cfg, w, ids, loc, heads = fixture(dtype, seed)
    replay = anchored if anchor else dense
    with patch.object(core, "YN", (1, 2)):
        oracle = {k: v.numpy() for k, v in replay(cfg, w, ids, loc, heads).items()}
    exact = {}
    errors = {}
    for i, mode in enumerate(PATHS):
        ref = reference(oracle, heads, mode)
        for k, v in ref.items():
            actual = data[k][i]
            if v.dtype == np.bool_:
                exact[k] = exact.get(k, True) and equality(v, actual)
            else:
                errors[k] = max(errors.get(k, 0.0), difference(v, actual))
        counts = analyze(
            ids.numpy(),
            loc.numpy(),
            *(data[k][i] for k in ("first", "pending", "reuse")),
        )
        split = not mode.endswith("42")
        workload = counts["projections"] if split else counts["before"]
        launches = counts["launches"] if split else int(counts["before"] != 0)
        exact["cost"] = (
            exact.get("cost", True)
            and int(data["projections"][i]) == workload
            and int(data["launches"][i]) == launches
        )
    exact["reapplied"] = all(equality(x[0], x[-1]) for x in data.values())
    return exact, errors


def summarize(data):
    def col(key, mode):
        return data[key][:, PATHS.index(mode)]

    stats = {}
    for mode in PATHS:

        def field(k, mode=mode):
            return col(k, mode)

        rest = field("pending")
        together = rest & data["pending"][:, 0]
        stats[mode] = {
            "first": int(field("first").sum()),
            "strong43": int(field("strong43").sum()),
            "sent43": int(field("sent43").sum()),
            "reused": int(field("reuse").sum()),
            "projections": int(field("projections").sum()),
            "calls": int(field("launches").sum()),
            "rows": int(rest.sum()),
            "batches": int(rest.any(axis=1).sum()),
            "perBatch": field("projections").tolist(),
            "differentBits": int((field("bits") != data["bits"][:, 0]).sum()),
            "differentPending": int((rest != data["pending"][:, 0]).sum()),
            "commonTail": int(together.sum()),
            "changedFinal": int(
                ((field("final") != data["final"][:, 0]) & together).sum()
            ),
            "changedSigns": int(
                ((field("bits") != data["bits"][:, 0]) & together).sum()
            ),
            "maxFinalGap": float(
                abs(field("final")[together] - data["final"][:, 0][together]).max(
                    initial=0
                )
            ),
        }
    ours = stats["write43"]
    early = ~data["pending"][:, 0]
    parity = all(
        np.array_equal(col(k, m), data[k][:, 0])
        for k in ("strong", "sent", "strong43", "sent43", "pending")
        for m in ("virtual43", "proxy43")
    )
    parity = parity and all(
        np.array_equal(col("bits", m)[early], data["bits"][:, 0][early])
        for m in ("virtual43", "proxy43")
    )
    gap = col("projections", "virtual43") - col("projections", "write43")
    reuse = col("reuse", "write43").sum(1) - col("reuse", "virtual43").sum(1)
    wins = {
        j: ours["projections"] < stats[j]["projections"]
        and ours["rows"] <= stats[j]["rows"]
        and ours["batches"] <= stats[j]["batches"]
        for j in CONTROLS
    }
    return {
        "arms": stats,
        "sameEarly": parity,
        "reuseExplainsGap": bool(parity and np.array_equal(gap, reuse)),
        "savedVsVirtual": int(gap.sum()),
        "passesByControl": wins,
    }


def _trace(data, name, seeds, anchor):
    failed = {}
    exact = {}
    errors = {}
    for i, seed in enumerate(seeds):
        flags, diffs = verify_one(
            {k: v[i] for k, v in data.items()}, getattr(torch, name), seed, anchor
        )
        bad = [k for k, v in flags.items() if not v] + [
            k for k, v in diffs.items() if v > EPS[name]
        ]
        if bad:
            failed[str(seed)] = bad
        for k, v in flags.items():
            exact[k] = exact.get(k, True) and v
        for k, v in diffs.items():
            errors[k] = max(errors.get(k, 0.0), v)
    return {
        "failedSeeds": failed,
        "exact": exact,
        "scaled": errors,
        "valid": not failed,
    }


def verify(data, name, seeds):
    summary = summarize(data)
    full = _trace(data, name, seeds, False)
    anchored = _trace(data, name, seeds, True)
    return {
        **summary,
        **full,
        "anchored": anchored,
        "candidate": full["valid"]
        and anchored["valid"]
        and summary["reuseExplainsGap"]
        and all(summary["passesByControl"].values()),
    }


def audit(folder, seal):
    path = folder / "step43.json"
    raw = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **meta(),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Protocol changed")
    replica = sweep()
    if set(raw) != set(replica) or any(
        not equality(v, replica[k]) or not np.isfinite(v).all() for k, v in raw.items()
    ):
        raise ValueError("Reproduction failed")
    reports = {
        name: verify(
            {
                k.removeprefix(name + "_"): v
                for k, v in raw.items()
                if k.startswith(name + "_")
            },
            name,
            SEEDS,
        )
        for name in EPS
    }
    return {
        "seal": seal,
        "registration": REG,
        "reproduced": True,
        "results": reports,
        "candidate": all(v["candidate"] for v in reports.values()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    folder = Path(sys.argv[1])
    if len(sys.argv) == 2:
        folder.mkdir()
        io.save(folder / "step43.json", meta(), sweep())
    elif len(sys.argv) == 3:
        print(json.dumps(audit(folder, sys.argv[2]), sort_keys=True, allow_nan=False))
    else:
        raise SystemExit("DIR [MANIFEST_SHA256]")
