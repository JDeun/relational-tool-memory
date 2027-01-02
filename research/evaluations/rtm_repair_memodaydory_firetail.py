"""FIRETAIL. New wirings for a frozen SITTELLA replication.

The independently constructed edit audit regenerates the same public
inputs from this study's own seeds. It receives no model answers.
"""

import json
from fractions import Fraction as F
from math import comb

import rtm_repair_memodaydory_shama as s
import rtm_repair_memodaydory_sittella as a
import torch

SEEDS = range(4302101, 4302125)


def scalar_features(z, raw, r):
    g = (1.35 * raw).tanh()
    return z[:, None], torch.cat((g, r[:, None] * g), 1)


def extra_fit(seed, axis, f):
    data = s.sample(seed + 200, 1536, axis)
    r = s.infer(data.h, f.coeff)
    mask = ~a.read(data.x, f.axis, r).stop
    x, _, z, y = a.tail(data, f.axis, f.coeff)
    raw = (x * f.axis).sum(-1)
    xs = scalar_features(z, raw, r.repeat_interleave(2)[mask])
    return tuple(a.ridge(u, 2 * y.double() - 1) for u in xs)


def extra_read(fields, betas):
    m = ~fields.stop
    xs = scalar_features(fields.value[m], fields.raw[m], fields.r[m])
    out = {}
    for key, u, b in zip(("affine", "twoTerms"), xs, betas, strict=True):
        score = fields.value.clone()
        score[m] = a.augment(u) @ b
        if not torch.isfinite(score).all():
            raise ArithmeticError("invalid direct arm")
        out[key] = score
    return out


def sign_test(wins, losses):
    n = wins + losses
    return min(F(1), F(2 * sum(comb(n, j) for j in range(min(wins, losses) + 1)), 2**n))


def audit_pair(x, h, y, f):
    evidence = a.read(x, f.axis, s.infer(h, f.coeff))
    early = a.run(f, x, evidence)
    forced = a.run(f, x, a.read(x, f.axis, s.infer(h, f.coeff), skip=False))
    # Direct prediction uses its own command projections and stopping decision.
    direct_input = a.read(x, f.axis, s.infer(h, f.coeff))
    direct = direct_input.value
    if not torch.equal(direct_input.stop, evidence.stop):
        raise ArithmeticError("route mismatch")
    truth = y.flatten()
    return evidence, {
        "write": (early.scores > 0) == truth,
        "saturated": (direct > 0) == truth,
        "always": (forced.scores > 0) == truth,
    }


def split_edit(left, right, m, new):
    masks = {
        "bothStop": m & new,
        "trueStop": m & ~new,
        "wrongStop": ~m & new,
        "bothRun": ~m & ~new,
        "all": torch.ones_like(m),
    }
    parts = {}
    for k, mask in masks.items():
        row = {n: s.compare(left[n], right[n], mask) for n in left}
        row["delta"] = row["write"]["net"] - row["saturated"]["net"]
        row["size"] = int(mask.sum())
        parts[k] = row
    for method in left:
        for metric in ("fixed", "lost", "net"):
            if (
                sum(parts[k][method][metric] for k in masks if k != "all")
                != parts["all"][method][metric]
            ):
                raise ArithmeticError("incomplete partition")
    return parts


def evaluate(job, betas, transfer):
    # Use the frozen pilot exactly, on new seeds only.
    row = a.test_one(job, transfer)
    seed, axis, f = job
    x, h, y, agree = s.sample(
        seed + (500 if transfer else 400), 512, axis, transfer=transfer
    )
    correct, left = audit_pair(x, h, y, f)
    corrupt, right = audit_pair(x, s.edit(h), y, f)
    parts = split_edit(left, right, correct.stop, corrupt.stop)
    if any(int(v.sum()) != row["arms"][k]["hits"] for k, v in left.items()):
        raise ArithmeticError("audit and pilot differ")
    if any(row["edit"][k] != v for k, v in parts["all"]["write"].items()):
        raise ArithmeticError("correction mismatch")
    masks = {
        "all": torch.ones_like(y),
        "agree": agree,
        "oppose": ~agree,
        "stop": correct.stop.reshape(-1, 2),
        "tail": ~correct.stop.reshape(-1, 2),
    }
    for j in (0, 1):
        masks[f"mode{j}"] = (h.mode == j)[:, None].expand_as(y)
    own = left["write"].reshape(-1, 2)
    for key, v in extra_read(a.read(x, f.axis, s.infer(h, f.coeff)), betas).items():
        hit = (v.reshape(-1, 2) > 0) == y
        gap = own.int().sum(1) - hit.int().sum(1)
        row["arms"][key] = {
            "hits": int(hit.sum()),
            "pairs": int(hit.all(1).sum()),
            "maxCase": int(gap.max()),
            "contrasts": {k: s.compare(own, hit, m) for k, m in masks.items()},
        }
    row["partition"] = parts
    return row


def statistics(rows):
    summary = a.summarize(rows)
    tests = {}
    for k, arm in summary["arms"].items():
        deltas = [r["arms"][k]["contrasts"]["all"]["net"] for r in rows]
        wins = sum(v > 0 for v in deltas)
        losses = sum(v < 0 for v in deltas)
        if sum(deltas) != arm["contrasts"]["all"]["net"]:
            raise ArithmeticError("wire mismatch")
        tests[k] = {
            "wins": wins,
            "losses": losses,
            "ties": len(rows) - wins - losses,
            "p": sign_test(wins, losses),
        }
    focus = summary["arms"]["saturated"]
    summary["sign"] = tests
    summary["replicated"] = bool(
        all(summary["checks"].values())
        and tests["saturated"]["p"] < F(1, 40)
        and focus["contrasts"]["all"]["net"] > 0
        and focus["leaveCaseMin"] > 0
        and focus["leaveSeedMin"] > 0
        and summary["arms"]["write"]["pairs"] > focus["pairs"]
    )
    parts = s.combine([r["partition"] for r in rows])
    if (
        parts["trueStop"]["size"] + parts["wrongStop"]["size"]
        != summary["edit"]["changedStop"]
    ):
        raise ArithmeticError("switched count mismatch")
    summary["partition"] = parts
    return summary


@torch.no_grad()
def study():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    jobs = [a.train_one(seed) for seed in SEEDS]
    controls = [extra_fit(*job) for job in jobs]
    rows = {
        tag: [
            evaluate(job, betas, tag == "transfer")
            for job, betas in zip(jobs, controls, strict=True)
        ]
        for tag in ("same", "transfer")
    }
    summary = {k: statistics(v) for k, v in rows.items()}
    return {
        "summary": summary,
        "fits": [{"seed": seed, **f.log} for seed, _, f in jobs],
        "rows": rows,
        "replicated": all(q["replicated"] for q in summary.values()),
        "note": "The primary comparison is saturated, with two-sided exact sign tests by wiring and a 1/40 cutoff separately in both environments. All other signs are exploratory. TrueStop means only the correct history stopped early. WrongStop means only the corrupted one did. Positive delta means a larger correction gain for the residual path than for the direct rule. No inference about GB10.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, separators=(",", ":"), default=str, allow_nan=False
        )
    )
