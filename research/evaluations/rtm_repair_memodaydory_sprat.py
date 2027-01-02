"""SPRAT. Is refreshing a calibration worth its acquisition cost?"""

import json
from fractions import Fraction as Q
from typing import NamedTuple

import rtm_repair_memodaydory_amberjack as aj
import torch

RATES = ("r", "p", "q", "m")
ARMS = ("candidate", "old", "new", "pooled")
OLD_N = 128
NEW_N = 32
EXTRA = NEW_N * len(RATES)
PRICE256 = 8


def schedule(base, n):
    rows = [dict(row, refresh=row["cal"] + 5) for row in aj.wiring(base, n)]
    ids = [s for row in rows for s in row.values()]
    if len(ids) != len(set(ids)) or not all(base <= s < base + 1000 for s in ids):
        raise ValueError("overlapping or out-of-range seeds")
    return rows


def rounded(success, size):
    """Final rounding only. Half-to-even and clipping match AMBERJACK."""
    if not 0 <= success <= size or size <= 0:
        raise ValueError("invalid calibration")
    return min(15, max(1, round(Q(16 * success, size))))


def estimate(old, new):
    if len(old) != 4 or len(new) != 4:
        raise ValueError("require r,p,q,m counts")
    fits = {name: [] for name in ARMS}
    discard = []
    for a, b in zip(old, new, strict=True):
        drop = abs(Q(a, OLD_N) - Q(b, NEW_N)) > Q(1, 8)
        discard.append(drop)
        fits["old"].append(rounded(a, OLD_N))
        fits["new"].append(rounded(b, NEW_N))
        fits["pooled"].append(rounded(a + b, OLD_N + NEW_N))
        fits["candidate"].append(fits["new" if drop else "pooled"][-1])
    return {arm: tuple(values) for arm, values in fits.items()}, discard


def calibration(seed, n, rates):
    return (aj.draw(aj.gen(seed), n, 4) < torch.tensor(rates)).sum(0).tolist()


class Outcome(NamedTuple):
    action: torch.Tensor
    answer: torch.Tensor
    hit: torch.Tensor


def play(device, fit):
    """One policy receives one response. The later question stays sealed."""
    stats = aj.evidence(device.ledger, fit)
    joint = aj.expand(stats, fit)
    score, _ = aj.plan(joint, device.first, check=True)
    action, first = aj.best(score, "active")
    reply = device.respond(action, first)
    post = aj.after(joint, reply)
    second = aj.answer(post, device.first, first, device.later())
    answers = torch.stack((first, second), 1)
    return Outcome(action, answers, answers == device.answers())


def account(name, item, focus, old, discard):
    # All paired fixes/losses point from this arm to the candidate.
    row = aj.metrics(item.hit, focus.hit, item.action)
    row.update(
        dict(
            zip(
                aj.ACTIONS,
                torch.bincount(item.action, minlength=8).tolist(),
                strict=True,
            )
        )
    )
    row["action_changed"] = int((item.action != focus.action).sum())
    row["action_changed_vs_old"] = int((item.action != old.action).sum())
    row["answer_changed"] = int((item.answer != focus.answer).any(1).sum())
    row["discarded"] = {"candidate": sum(discard), "old": 0, "new": 4, "pooled": 0}[
        name
    ]
    row["new_events"] = 0 if name == "old" else EXTRA
    row["calibration_fee256"] = PRICE256 * row["new_events"]
    row["total_fee256"] = row["fee256"] + row["calibration_fee256"]
    row["before_refresh256"] = row["net256"]
    row["net256"] -= row["calibration_fee256"]
    if row["net256"] != 256 * row["pair"] - row["total_fee256"]:
        raise ArithmeticError("cost mismatch")
    for k in ("first", "second", "pair"):
        correct = focus.hit.all(1) if k == "pair" else focus.hit[:, int(k == "second")]
        if row[k] + row[k + "_fixed"] - row[k + "_lost"] != int(correct.sum()):
            raise ArithmeticError("paired outcome mismatch")
    return row


def environment(seeds, rates, n):
    previous = calibration(seeds["cal"], OLD_N, aj.BASIC)
    revised = calibration(seeds["refresh"], NEW_N, rates)
    fits, discard = estimate(previous, revised)
    # Device construction repeats the same environment, never another arm's
    # answer or receipt. True rates are only used by the data generator.
    out = {name: play(aj.Device(rates, seeds, n), fits[name]) for name in ARMS}
    arms = {
        name: account(name, item, out["candidate"], out["old"], discard)
        for name, item in out.items()
    }
    return {
        "seeds": seeds,
        "old_success": previous,
        "new_success": revised,
        "fits16": fits,
        "discard": discard,
        "arms": arms,
    }


def summarize(rows):
    summary = aj.summarize(rows, "candidate")
    for name, total in summary.items():
        delta = [
            r["arms"]["candidate"]["net256"] - r["arms"][name]["net256"] for r in rows
        ]
        lo = [sum(delta) - d for d in delta]
        if total["net256_gap"] != sum(delta) or total["net256_loo"] != min(lo):
            raise ArithmeticError("leave-one-environment-out")
        total["net256_loo_max"] = max(lo)
        total["net256_loo_positive"] = sum(d > 0 for d in lo)
        total["before_refresh256_gap"] = (
            summary["candidate"]["before_refresh256"] - total["before_refresh256"]
        )
    by_rate = {key: sum(r["discard"][i] for r in rows) for i, key in enumerate(RATES)}
    if sum(by_rate.values()) != summary["candidate"]["discarded"]:
        raise ArithmeticError("discard accounting")
    return {
        "summary": summary,
        "discard_by_rate": by_rate,
        "environments_with_discard": sum(any(r["discard"]) for r in rows),
        "passed": all(
            summary[name]["net256_gap"] > 0 and summary[name]["net256_loo"] > 0
            for name in ARMS[1:]
        ),
    }


def study():
    seeds = schedule(2403001, 48)
    result = {}
    for j, (group, rates) in enumerate((("same", aj.BASIC), ("shift", aj.SHIFT))):
        rows = [environment(s, rates, 256) for s in seeds[j * 24 : (j + 1) * 24]]
        result[group] = {"rates16": rates, "rows": rows, **summarize(rows)}
    result["passed"] = result["same"]["passed"] and result["shift"]["passed"]
    result["note"] = (
        "Rate order r,p,q,m. Threshold on raw rates, then half-even rounding to sixteenths clipped to 1..15. "
        "Except old, each arm pays once per environment for all 128 fresh events. Previous calibration is sunk. "
        "fee256 covers tool inspections, total_fee256 includes new calibration. net256 is joint hits times 256 less total_fee256. "
        "Fixes, losses and gaps favor candidate versus each arm. action_changed and answer_changed count tools differing from candidate. "
        "net256_loo is the minimum gap after excluding one environment."
    )
    return result


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), allow_nan=False))
