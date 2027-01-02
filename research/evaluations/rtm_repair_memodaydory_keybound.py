"""Post-registration bound for source-only routing with frozen Dory responses."""

import json
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_key as protocol
from rtm_repair_memodaydory_keydp import optimal
from rtm_repair_memodaydory_keyexact import _conditional, _leaves, _rows
from rtm_repair_memodaydory_keyplan import preference
from rtm_repair_memodaydory_keyproof import verify
from rtm_repair_memodaydory_sentinelscore import endpoints

REG = "ecf787817f9c2bad3f98a3018ca791690c2ffc30"
KEY = "55d360d77adf94c58b70be42fa7efeb27a7d2913ae53d30eaf21f1b68ee936c0"
TWINS = ((1, 12), (12, 1))


def posterior(q, e, bits):
    masses = [1 - q, q]
    for bit in bits:
        for change in (0, 1):
            masses[change] *= 1 - e if bit == change else e
    return masses


def gain(q, e, prefix):
    before = posterior(q, e, prefix)
    after = sum(max(posterior(q, e, (*prefix, bit))) for bit in (0, 1))
    return (after - max(before)) / sum(before)


def ceiling(perfect):
    worlds = []
    best = F(0)
    for change, error in TWINS:
        q, e = F(change, 32), F(0 if perfect else error, 32)
        inc = [gain(q, e, prefix) for prefix in ((), (0,), (1,))]
        # Conditional on the world, a different site's evidence cannot affect
        # this site's posterior. Each possible next call is one of these three.
        if not 0 <= max(inc) <= inc[0]:
            raise ArithmeticError("Fresh decisions need not be optimal here")
        bound = 32 * (1 - q) + 8 * inc[0]
        if optimal(q, e) != bound:
            raise ArithmeticError("Independent finite-horizon bound differs")
        worlds.append(
            {
                "change": str(q),
                "error": str(e),
                "gains": list(map(str, inc)),
                "hits": str(bound),
            }
        )
        best += bound / 2
    return best, worlds


def controls(plan):
    leaves = _leaves(plan)
    plain = adaptive = F(0)
    for copy in (0, 4, 8):
        for change, error in TWINS:
            original = _rows(change, error, copy)
            fresh = _rows(change, error, copy // 4)
            plain += _conditional(leaves, original, original, 0, 0) / 6
            adaptive += (
                sum(_conditional(leaves, original, fresh, 1, key) for key in (0, 1))
                / 12
            )
    return {"ordinary": plain, "current": adaptive}


def pairs(scores, yes):
    if (
        yes.dtype != np.bool_
        or yes.shape != (8, 4, 2)
        or scores.shape[1:] != yes.shape
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected 32 paired, finite margins")
    pred = scores > 0
    return [(int((p == yes).sum()), int((p == yes[..., ::-1]).sum())) for p in pred]


def value(hits, n):
    right, opposite = n
    if not (0 <= hits <= 32 and 0 <= right <= 64 and 0 <= opposite <= 64):
        raise ValueError("Out-of-range count")
    return (hits * right + (32 - hits) * opposite) / 64


def compare(direct, internal, controls, caps):
    a, b = internal
    if a <= b:
        raise ValueError("Upper bound requires positive routing slope")
    out = {}
    for name, h in controls.items():
        ref = value(h, direct)
        need = (64 * ref - 32 * b) / (a - b)
        gaps = {k: ref - value(limit, internal) for k, limit in caps.items()}
        out[name] = {
            "sourceHits": str(h),
            "direct": str(ref),
            "sameSourceRTM": str(value(h, internal)),
            "breakEvenSourceHits": str(need),
            "directMinusOracle": {k: str(diff) for k, diff in gaps.items()},
            "ruledOut": {k: bool(diff >= 0) for k, diff in gaps.items()},
        }
    return out


def report(folder):
    bank = io.load(folder / "key.json", KEY)
    plan = {k: bank[k] for k in ("key", "flip", "action")}
    _, table, belief = protocol.source()
    verify(plan, table, belief, preference())
    limits = {}
    worlds = {}
    for label, perfect in (("independent", False), ("truth", True)):
        limits[label], worlds[label] = ceiling(perfect)
    refs = controls(plan)
    summary = json.loads((folder / "key-check.json").read_text())
    if summary["seal"] != KEY:
        raise ValueError("Other intervention")
    for label, x in refs.items():
        index = protocol.META["arms"].index(label)
        for line in summary["sample"]["expected"][:3]:
            np.testing.assert_allclose(float(x), line[index], atol=1e-12, rtol=0)
    arms, scores, yes, _ = endpoints(
        io.ROOT / "rtm-dory2-cpu-twostate-298d86319", protocol.META["language"]
    )
    counts = dict(zip(arms, pairs(scores, yes), strict=True))
    if len(counts) != 13:
        raise ValueError("Wrong language panel")
    result = compare(counts["pairX"], counts["pairRTM"], refs, limits)
    crossed = summary["language"]
    for label in ("ordinary", "current"):
        col = protocol.META["arms"].index(label)
        for path, count in counts.items():
            old = crossed["expected"][crossed["paths"].index(path)]
            np.testing.assert_allclose(
                np.array(old)[:, :, :, col].mean((1, 2))[:3],
                float(value(refs[label], count)),
                atol=1e-12,
                rtol=0,
            )
    return {
        "registration": REG,
        "key": KEY,
        "language": protocol.META["language"],
        "worlds": worlds,
        "limits": {k: str(x) for k, x in limits.items()},
        "counts": counts,
        "responseCeiling": {
            k: str(value(x, counts["pairRTM"])) for k, x in limits.items()
        },
        "comparison": result,
        "verified": True,
    }


if __name__ == "__main__":
    import sys

    print(json.dumps(report(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
