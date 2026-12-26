"""R7952. Integrate one in-place correction under each frozen query policy."""

import numpy as np
import rtm_repair_memoseparatecheck_policy as p
from rtm_repair_memoretrust_score import adjusted
from rtm_repair_memoreviseorder_policy import RATES, law
from rtm_repair_memoseparate_policy import METHODS, mix
from rtm_repair_memoseparate_score import regime

io, PINS, src = p.io, p.PINS, p.src
LOCK = "448a95dd7c3bd590571e2f1b9d1261e25f4e18b2b0b87dd1d2034bc4fafbde40"
COMMIT = "422db273d9ddc0e99b4907160f39b7847e4fbe70"
DEST = p.file(7952, "score")
POLICIES = (*p.NAMES, "no check")
DIRECT = (1, 2, 6, 8)


def _collisions(d, v):
    if d["runs"].shape != (64, 3, 3):
        raise ValueError("Expected two observations and one query per tool")
    same = d["runs"][:, :2, 1] == d["runs"][:, :2, 2]
    # Neither the checking policy nor a post-correction vote may depend
    # on implementation labels if the two returns coincide.
    for side in (0, 1):
        rows = v[:, :, :, side]
        np.testing.assert_array_equal(
            rows[:, :, same[:, side], 0], rows[:, :, same[:, side], 1]
        )
        np.testing.assert_array_equal(
            rows[:, :, same[:, 1 - side], :, 0], rows[:, :, same[:, 1 - side], :, 1]
        )


def _routes(x):
    choice = x["choice"]
    if (
        choice.shape != (2, 169, 64, 2, 2, 2, 5)
        or choice.dtype.kind not in "iu"
        or choice.min() < 0
        or choice.max() > 2
    ):
        raise ValueError("Invalid two-ticket allocation")
    np.testing.assert_array_equal(x["rates"], RATES)
    i, j = np.indices((13, 13)).reshape(2, -1)
    profile = np.where(i - j >= 2, 0, np.where(j - i >= 2, 2, 1))
    np.testing.assert_array_equal(x["profile"], profile)
    np.testing.assert_array_equal(choice[..., 1], 1)
    # Keep P(profile, check past | true rates, current observations).
    # The audit likelihood is independent of the current errors but
    # the selected action can depend on both original observations.
    mass = law(12, RATES[:, 0])[i] * law(12, RATES[:, 1])[j]
    joint = np.einsum("ar,ap->rpa", mass, profile[:, None] == np.arange(3))
    weights = joint.sum(-1)
    np.testing.assert_allclose(weights, mix(), atol=1e-12, rtol=0)
    past = np.einsum("rpa,matohbs->mprtohbs", joint, choice, optimize=True) / 2
    return weights, past


def outcomes(d, z, x):
    v = z["vote"]
    if v.shape != (2, 3, 64, 2, 2, 2, 17) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid reader predictions")
    _collisions(d, v)
    weights, past = _routes(x)
    # An audit policy may use the observed values, never hidden labels.
    _collisions(d, x["choice"])
    np.testing.assert_array_equal(z["rates"], RATES)
    np.testing.assert_allclose(z["mix"], weights, atol=1e-12, rtol=0)
    # Start from the recent check, then add a weighted change only
    # for mass assigned to the past check. Never select from corrected inputs.
    e, f = RATES.T
    out = np.zeros((2, 5, 64, 2, 17, 5))
    for truth, h, b in np.ndindex(2, 2, 2):
        mass = (e if h != truth else 1 - e) * (f if b != truth else 1 - f) / 2
        earlier = v[..., truth, b, :]
        recent = v[..., h, truth, :]
        avg = np.einsum("rp,mptok->mrtok", weights, recent)
        delta = np.einsum("mprtos,mptok->mrtoks", past[..., h, b, :], earlier - recent)
        credit = (1 + (1 - 2 * truth) * (avg[..., None] + delta)) / 2
        out += mass[None, :, None, None, None, None] * credit
    checked = out.reshape(2, 5, 16, 4, 2, 17, 5).mean((3, 4)).swapaxes(1, 2)
    baseline = np.stack(
        [regime(v, r, m) for r, m in zip(RATES, weights, strict=True)], 2
    )
    return np.concatenate((checked, baseline[..., None]), axis=-1)


def evaluate(d, z, x):
    g = outcomes(d, z, x)
    avg = g.mean(2)
    primary = avg[..., 0, 0:1]
    gain = primary - avg[..., 0, 1:5]
    lead = primary - np.concatenate((avg[..., DIRECT, 0], avg[..., 8, 4:5]), axis=-1)
    a, b = adjusted(gain), adjusted(lead)
    keep = (gain.mean(1) >= 0.005 - 1e-12).all(1) & (a <= 0.05).all(1)
    direct = (lead.mean(1) >= 0.02 - 1e-12).all(1) & (b <= 0.05).all(1)
    summary = avg.mean(1)
    return {
        "groups": g,
        "summary": summary,
        "overall": g.mean(1),
        "gain": gain.mean(1),
        "lead": lead.mean(1),
        "adjusted": a,
        "againstDirect": b,
        "vsNone": summary[..., :5] - summary[..., 5:6],
        "keep": keep,
        "directPass": direct,
        "superior": keep & direct,
    }


def report():
    if PINS[7951] != LOCK:
        raise ValueError("Changed check allocation")
    d = io.load(src.DEST, PINS[7945])
    fresh = p.reexecute(d)
    if fresh.shape != (64, 2, 2) or fresh.dtype.kind not in "iu":
        raise ValueError("Invalid fresh returns")
    np.testing.assert_array_equal(fresh, d["runs"][:, :2, 1:].astype(np.int64))
    z = io.load(src.file(7948, "policy"), PINS[7948])
    x = io.load(p.file(7951, "policy"), LOCK)
    return {
        "run": 7952,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7945, 7948, 7951)],
        "freeze": LOCK,
        "commit": COMMIT,
        "methods": METHODS,
        "policies": POLICIES,
        "rates": RATES.tolist(),
        "layout": "Model, family, true error pair, reader and allocation. Gain compares internal under policies 0 vs 1 through 4. Lead compares readers 1,2,6,8 at policy 0 then reader 8 at policy 4. vsNone compares all five allocations with no check. Returns by tool, input, implementation.",
    }, {**evaluate(d, z, x), "returns": fresh}


if __name__ == "__main__":
    io.save(DEST, *report())
