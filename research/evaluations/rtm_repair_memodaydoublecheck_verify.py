"""R9096. Exact integer Bellman check and independent site-by-site replay."""

from functools import cache

import numpy as np

equal = np.testing.assert_array_equal


def _weights(state):
    """Likelihood numerators with 4**(number of probes) as denominator."""
    n = sum(map(abs, state))
    common = 4 ** (n - sum(x != 0 for x in state)) * 3 ** sum(x < 0 for x in state)
    individual = 3 ** sum(-x for x in state if x < 0)
    return common, individual


@cache
def _bellman(state):
    """Unnormalised terminal losses in quarter-site units with likelihood scale 4**8."""
    remaining = 8 - sum(map(abs, state))
    common, ind = _weights(state)
    if remaining == 0:
        cost = 0
        for x in state:
            if x == 0:
                per_site = common + ind
            elif x > 0:
                per_site = min(3 * ind, 4 * common + ind)
            else:
                per_site = ind
            cost += (8 - abs(x)) * per_site
        return cost, 9
    candidates = []
    for value in set(state):
        rest = list(state)
        rest.remove(value)
        cost = 0
        for observation in (-1, 1):
            if value * observation < 0:
                # A contradiction rules out common changes. The remaining
                # probes can each remove one unknown, leaving 56 at risk.
                probability = 3 if observation < 0 else 1
                cost += 56 * ind * probability * 4 ** (remaining - 1)
            else:
                nxt = tuple(sorted([*rest, value + observation]))
                cost += _bellman(nxt)[0]
        candidates.append((cost, abs(value), -value))
    loss, _, priority = min(candidates)
    return loss, -priority


def _audit_table(table):
    states = {(0,) * 8}
    frontier = states.copy()
    for _ in range(8):
        nxt = set()
        for state in frontier:
            for i, x in enumerate(state):
                for step in (1, -1):
                    if step * x >= 0:
                        nxt.add(tuple(sorted((*state[:i], x + step, *state[i + 1 :]))))
        states.update(nxt)
        frontier = nxt
    equal(table["states"], sorted(states))
    posterior = []
    seen = set()
    losses = []
    actions = []
    for row in table["states"]:
        state = tuple(map(int, row))
        budget = 8 - sum(map(abs, state))
        if (
            state in seen
            or tuple(sorted(state)) != state
            or len(state) != 8
            or budget < 0
        ):
            raise ValueError("Unexpected or repeated inspection state")
        seen.add(state)
        cost, arm = _bellman(state)
        posterior.append(_weights(state)[0] / sum(_weights(state)))
        losses.append(cost / (sum(_weights(state)) * 4 ** (budget + 1)))
        actions.append(arm)
    equal(table["posterior"], posterior)
    equal(table["action"], actions)
    np.testing.assert_allclose(table["loss"], losses, atol=1e-10, rtol=0)
    if (0,) * 8 not in seen:
        raise ValueError("Missing root state")
    return seen


def _world(obs, w):
    """Rebuild groups in first-appearance order without reading the saved grouping."""
    rng = np.random.default_rng(9092000 + w)
    words = rng.choice(65536, 8, replace=False)
    history = words[rng.permutation(64) // 8]
    equal(obs["fingerprints"][w], history)
    assembled = {}
    for i, word in enumerate(history):
        assembled.setdefault(word, []).append(i)
    clusters = np.array(list(assembled.values()))
    equal(obs["groups"][w], clusters)
    sample = rng.random(64)
    independent = sample < np.array([0.25, 0.125, 0.375])[:, None]
    equal(obs["change"][w, :, 1], independent)
    for group in clusters:
        predicted = np.tile(independent[:, group[:1]], (1, 8))
        equal(obs["change"][w, :, 0][:, group], predicted)
    return clusters


def _route(groups, queries, past, change, known):
    """Consume each transcript sequentially. Only a queried site reveals a change."""
    decisions = np.zeros((5, 64), bool)
    for method, record in enumerate(queries):
        evidence = [[] for _ in range(8)]
        conflicts = False
        pending = None
        twice = False
        for site, observed in record:
            if method == 0 and not conflicts:
                counts = [(len(bits) if all(bits) else -len(bits)) for bits in evidence]
                state = tuple(sorted(counts))
                if state not in known:
                    raise ValueError("Unregistered inspection state")
                chosen = counts.index(_bellman(state)[1])
            elif method == 3 and pending is not None:
                chosen = pending
                pending = None
                twice = True
            else:
                chosen = next(i for i, bits in enumerate(evidence) if not bits)
            wanted = groups[chosen, len(evidence[chosen])]
            if site != wanted or observed != int(past[site] != change[site]):
                raise ValueError("Unexpected address or diagnostic response")
            altered = observed != past[site]
            decisions[method, site] = altered
            prior = evidence[chosen]
            conflicts |= bool(prior and prior[0] != altered)
            prior.append(altered)
            if method == 3 and not twice and altered:
                pending = chosen
        # In an all-consistent path the common hypothesis has probability
        # at least 1/2. A contradiction removes it completely.
        share = method == 1 or (
            not conflicts and (method == 0 or (method == 3 and twice))
        )
        if share:
            for group, bits in zip(groups, evidence, strict=True):
                if bits:
                    decisions[method, group] = bits[0]
    return decisions


def _scores(previous, truth, past, mismatch):
    """Wrong dispatch complements both targets at a site. No rollout is required."""
    equal(previous["direction"][0, 0] > 0, past)
    top = truth == past[:, None]
    target = np.stack([top, ~top])
    pred = previous["pred"][0]
    equal(pred[0, 0], pred[0, 1])
    matches = np.count_nonzero(pred == target, axis=(1, 3))
    clean = matches[[1, 1, 1, 1, 1, 4, 0]]
    equal(clean[-1], np.full(64, 4))
    wrong = mismatch[..., [0, 1, 2, 3, 4, 0, 0], :]
    return np.sum(np.where(wrong, 8 - clean, clean), axis=-1)


def _intervals(errors, hits):
    losses = np.concatenate((errors, -hits), axis=-1)
    pair = losses.sum(2) / 2
    net = pair - pair[..., [0] * 5 + [5] * 7]
    draws = np.random.default_rng(909505).integers(256, size=(4096, 256))
    freq = np.stack([np.bincount(row, minlength=256) for row in draws])
    pooled = np.sort(np.moveaxis(net, 0, -1) @ freq.T, axis=-1) / 256
    ci = []
    for percentile in (1, 39):
        i, rem = divmod(percentile * (len(draws) - 1), 40)
        ci.append(((40 - rem) * pooled[..., i] + rem * pooled[..., i + 1]) / 40)
    return net.mean(0), np.stack(ci, axis=-1)


def check(obs, table, policy, expected, previous, truth):
    known = _audit_table(table)
    past = obs["past"]
    query = policy["queries"]
    if query.shape != (256, 3, 2, 4, 8, 2) or query.dtype.kind not in "iu":
        raise ValueError("Eight integer diagnostics per active method required")
    if not np.isin(past, [0, 1]).all() or past.shape != (64,):
        raise ValueError("Expected binary original actions for all sites")
    # The two single-probe methods receive exactly the same observations
    # under both regimes because every group's first outcome is paired.
    equal(query[:, :, 0, 1:3], query[:, :, 1, 1:3])
    equal(query[:, :, :, 1], query[:, :, :, 2])
    decisions = np.empty((256, 3, 2, 5, 64), bool)
    for world in range(256):
        groups = _world(obs, world)
        for h, r in np.ndindex(3, 2):
            loc = world, h, r
            decisions[loc] = _route(groups, query[loc], past, obs["change"][loc], known)
    equal(policy["decision"], decisions)
    miss = decisions != obs["change"][..., None, :]
    errors = miss.sum(-1)
    hits = _scores(previous, truth, past, miss)
    equal(expected["errors"], errors)
    equal(expected["hits"], hits)
    delta, ci = _intervals(errors, hits)
    equal(expected["effect"], delta)
    np.testing.assert_allclose(expected["ci"], ci, atol=1e-10, rtol=0)

    def better(k, margin):
        return delta[0, k] >= margin and ci[0, k, 0] > 0

    gates = {
        "useful": all(better(k, 2) and better(k + 5, 8) for k in (1, 2)),
        "strong": better(3, 0.5),
        "unique": better(10, 8) and better(11, 8),
    }
    for flag, value in gates.items():
        equal(expected[flag], value)
    return {
        **{key: np.asarray(value) for key, value in gates.items()},
        "reproduced": np.asarray(True),
        "effect": delta,
    }


def report():
    import rtm_repair_memodaydoublecheck_data as data

    ids = range(9092, 9096)
    checked = check(
        *(data.read(n) for n in ids), data.prev.read(9078), data.prev.labels()
    )
    return {
        "run": 9096,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9075, 9078, *ids)],
        "layout": "Independent integer Bellman costs, seeded observations, retractions and per-site complementary score audit. Effects: errors avoided then matched hit gains by rate.",
    }, checked


if __name__ == "__main__":
    import rtm_repair_memodaydoublecheck_data as data

    data.io.save(data.file(9096, "verify"), *report())
