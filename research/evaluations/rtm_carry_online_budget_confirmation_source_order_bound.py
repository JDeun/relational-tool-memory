"""R5715. Least-favorable prior for hidden dependence without target feedback."""

import argparse
from fractions import Fraction as F

import numpy as np
import rtm_carry_online_budget_confirmation_source_order_shift as shifted

frozen = shifted.frozen
source, check = frozen.source, frozen.check
REG = "a10014b825e2493af8fefc41249f3bf7926bb768"
LOCK = "0905054fc548cfd51a996d3920876fbfdd543f81aa8c02a2789b44574cc0ba84"
DEST = check.ROOT / "rtm-autoresearch-5715-confirmation-source-order_bound.json"
RAW = DEST.with_suffix(".npz")
KEYS = ("run", "registration", "source", "price", "schemes")
# Unconditional (over all three modes) optimal risks with known regime.
OPT = np.array([0.25, 1 / 9 + 0.04])
SKIP = np.full(2, 0.25)
PROBE_PENALTY = F(1, 25) - F(1, 36)
SEPARATION = F(1, 9)
LEAST = (1 - PROBE_PENALTY / SEPARATION) / 2


def query_risk(p):
    if not 0 <= p <= 1:
        raise ValueError("Expected a mixture probability")
    return OPT + np.array(
        [float(PROBE_PENALTY + SEPARATION * p**2), float(SEPARATION * (1 - p) ** 2)]
    )


def choose(p):
    risk = query_risk(p)
    if risk @ [1 - p, p] < 0.25:
        return 0, risk
    return -1, SKIP.copy()


def posterior(p):
    if not 0 <= p <= 1:
        raise ValueError("Expected a mixture probability")
    # Historical target first. Columns are reversed when checking the alternate.
    return np.array(
        [[0.25, 0.25], [(1 - p) / 6, (1 + p) / 6], [(1 + p) / 2, (1 - p) / 2]]
    )


def read():
    source.prev.verify(shifted.DEST, LOCK)
    source.prev.verify(frozen.DEST, shifted.LOCK)
    with np.load(frozen.RAW) as f, np.load(shifted.RAW) as g:
        c = f["classes"]
        y = g["labels"]
        w = g["worlds"]
        law = g["weights"][:, 50]
        np.testing.assert_allclose(g["oracle"][:, 50, 1], OPT, rtol=0, atol=1e-10)
        reply = f["reply"]
    return c, y, w, law, reply


def acquire(c, reply):
    # Audit other allowed actions only. They are not extra observations for a policy.
    server = frozen.provider.Provider()
    allreplies = reply.copy()
    active = c[:, 0] != c[:, 5]
    for i, j, k in np.argwhere((reply == "") & active[:, None, None]):
        allreplies[i, j, k] = server.probe(int(i), int(j), int(k))
    return allreplies


def evidence(c, y, strings):
    active = c[:, 0] != c[:, 5]
    codes = frozen.transfer.CODES
    bits = codes[c[:, 1:3]]
    now = codes[c[:, 5]]
    informative = active[:, None, None] & (bits != now[:, None, :])
    if not np.array_equal(
        strings != "", np.broadcast_to(active[:, None, None], strings.shape)
    ):
        raise ValueError("Missing bit outputs")
    options = np.array(frozen.OPTIONS)
    seen = strings[..., None] == options
    if not np.array_equal(seen.sum(-1), (strings != "").astype(int)):
        raise ValueError("Invalid string")
    if np.any(active[:, None, None] & ~informative & (seen.argmax(-1) != bits)):
        raise ValueError("A constant bit changed")
    changed = informative & (seen.argmax(-1) != bits)
    # Reorder both the sentinel and target by historical agreement.
    h = (c[:, 1:3] == c[:, :1]).argmax(-1)
    t = (c[:, 3:5] == c[:, :1]).argmax(-1)
    index = np.arange(len(c))[:, None], np.column_stack((h, 1 - h))
    target = (y == c[:, 5:6]) & active[:, None]
    z = target[np.arange(len(c))[:, None], np.column_stack((t, 1 - t))]
    if not (((y == c[:, 3:5]) | target).all() and (z.sum(-1) <= 1).all()):
        raise ValueError("Off support")
    return active, informative[index], changed[index], z


def identical(c, strings, weights):
    # Compare the entire observable vector, stronger than any one-bit projection.
    _, hist = np.unique(c, axis=0, return_inverse=True)
    _, observed = np.unique(strings.reshape(len(c), -1), axis=0, return_inverse=True)
    _, joint = np.unique(np.column_stack((hist, observed)), axis=0, return_inverse=True)
    masses = np.stack([np.bincount(joint, weights=v) for v in weights])
    np.testing.assert_allclose(masses[0], masses[1], rtol=0, atol=1e-12)
    return int(hist.max() + 1), masses


def evaluate(p, observations, weights):
    active, info, moved, z = observations
    belief = posterior(p)
    if (moved & ~info).any():
        raise ValueError("Impossible reply")
    # All informative choices on either historical side are equivalent.
    risks = []
    for peer in (0, 1):
        first = info[:, peer].argmax(-1)
        if not np.array_equal(info[:, peer].any(-1), active):
            raise ValueError("No test")
        yes = moved[np.arange(len(z)), peer, first]
        if not np.array_equal(moved[:, peer], info[:, peer] & yes[:, None]):
            raise ValueError("Inconsistent bits")
        post = belief[1 + yes.astype(int)]
        if peer:
            post = post[:, ::-1]
        # A constant bit has the same posterior as skipping but pays the fee.
        for k in range(info.shape[-1]):
            keep = info[:, peer, k]
            pred = np.where(keep[:, None], post, belief[0])
            loss = active * (((pred - z) ** 2).sum(-1) + shifted.PRICE)
            want = np.array([query_risk(p), SKIP + 2 * shifted.PRICE / 3])
            for ix, mask in enumerate((keep, active & ~keep)):
                if not mask.any():
                    continue
                q = weights[:, mask]
                np.testing.assert_allclose(
                    (q @ loss[mask]) / q.sum(-1) * 2 / 3, want[ix], atol=1e-10, rtol=0
                )
        risks.append(weights @ (active * (((post - z) ** 2).sum(-1) + shifted.PRICE)))
    risks.append(weights @ (active * ((belief[0] - z) ** 2).sum(-1)))
    return np.stack(risks)


def report(collect=False):
    if collect and (DEST.exists() or RAW.exists()):
        raise FileExistsError("Use saved audit outputs")
    c, y, w, law, r = read()
    if collect:
        strings = acquire(c, r)
    else:
        with np.load(RAW) as f:
            strings = f["allReplies"]
    np.testing.assert_array_equal(strings[r != ""], r[r != ""])
    weights = law[:, 2 * w[:, 6] + w[:, 7]] / frozen.transfer.N
    histories, masses = identical(c, strings, weights)
    obs = evidence(c, y, strings)
    grid = np.array([0.0, 0.5, float(LEAST), 1.0])
    vals = np.stack([evaluate(p, obs, weights) for p in grid])
    excess = vals - OPT
    bayes = excess[2] @ np.array([1 - float(LEAST), float(LEAST)])
    lower = bayes.min()
    upper = excess[2, 0].max()
    exact = SEPARATION * (1 - LEAST) ** 2
    np.testing.assert_allclose([lower, upper], float(exact), atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        vals[:, 2], np.full((len(grid), 2), 0.25), atol=1e-10, rtol=0
    )
    doc = {
        "run": 5715,
        "registration": REG,
        "source": LOCK,
        "price": shifted.PRICE,
        "schemes": shifted.SCHEMES,
        "histories": histories,
        "observablePatterns": masses.shape[1],
        "maxMassDifference": float(abs(masses[0] - masses[1]).max()),
        "addedAudits": int(((strings != "") & (r == "")).sum()),
        "leastFavorable": str(LEAST),
        "minimaxExcess": str(exact),
        "lower": float(lower),
        "upper": float(upper),
        "withinThreshold": bool(upper <= shifted.EPS),
        "axes": {
            "allReplies": "environment sentinel bit, inactive blank",
            "probability": "prior coupled",
            "risks": "prior, historical/alternate/skip, scheme",
            "observableMass": "scheme, distinct visible history and complete query vector",
            "posteriors": "prior, before/negative/positive, historical/other target for an informative historical sentinel query",
        },
    }
    return doc, {
        "allReplies": strings,
        "observableMass": masses,
        "probability": grid,
        "risks": vals,
        "excess": excess,
        "posteriors": np.stack([posterior(p) for p in grid]),
        "bayes": bayes,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    source.store_results(*report(parser.parse_args().collect), DEST, KEYS)
