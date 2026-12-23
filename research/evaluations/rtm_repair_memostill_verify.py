"""R8355. Replay the condition and state readers, writes and seven-state outcomes."""

from collections import Counter, defaultdict

import numpy as np
import rtm_repair_memostill_check as check
import rtm_repair_memostill_policy as h
from rtm_repair_memotwin_bound import audit

io, PINS = h.io, h.PINS
DEST = h.p.file(8355, "verify")
eq = np.testing.assert_array_equal
_RULES = np.unpackbits(
    np.array([15, 240, 51, 204, 85, 170, 102, 153], np.uint8)[:, None],
    axis=1,
    bitorder="little",
)


def _states(bits):
    a, b, c, d, q = np.moveaxis(bits, -1, 0)
    state = 4 * q + 2 * (a != b) + (c != d)
    eq(np.sort(state), np.tile(np.arange(8), (len(bits), 1)))
    return state


def _training(v, prior):
    bits = v["bits"][:128]
    eq(prior["x"][:128, :, :5], 2 * bits - 1)
    eq(prior["keep"].sum(axis=1), 7)
    ordered = _RULES.T[_states(bits)]
    mismatch = ordered != v["train"][..., None]
    possible = ~(mismatch & prior["keep"][..., None]).any(axis=1)
    eq(possible.sum(axis=1), 1)
    eq(possible.argmax(axis=1), prior["trainLabel"])
    eq(possible.sum(axis=0), 16)
    return possible.astype(float)


def _characters(words):
    """Sparse inner products, restricting even the test norms to training grams."""
    postings = defaultdict(list)
    kernel = np.zeros((384, 128))
    norm = np.zeros(384)
    for i, word in enumerate(words):
        counts = Counter(
            word[start:end]
            for start in range(len(word))
            for end in range(start + 2, min(start + 4, len(word)) + 1)
        )
        for key, value in counts.items():
            if i < 128:
                postings[key].append((i, value))
            if key not in postings:
                continue
            norm[i] += value**2
            for j, other in postings[key]:
                kernel[i, j] += value * other
                if i < 128 and j != i:
                    kernel[j, i] += value * other
    norm = np.sqrt(np.maximum(norm, 1))
    return kernel / (norm[:, None] * norm[None, :128])


def _centered(train, test):
    def unit(rows):
        return rows / np.maximum(np.linalg.norm(rows, axis=1, keepdims=True), 1e-30)

    values = unit(np.concatenate((train, test), dtype=np.float64))
    return unit(values - values[: len(train)].mean(axis=0))


def _ridge(kernel, targets):
    n = len(targets)
    weights = np.linalg.solve(kernel[:n] + 0.1 * np.eye(n), targets)
    return kernel[n:] @ weights


def _scores(x, v, prior):
    labels = _training(v, prior)
    prefix = _centered(x["trainPrefix"], x["testPrefix"])
    hidden = prefix @ prefix[:128].T
    char = _characters(v["conditions"])
    full = [_ridge(k, labels) for k in ((hidden + char) / 2, hidden, char)]
    # The state-specific reader trains on 1,024 rows. Repeat the prefix Gram
    # entries along both axes, but center the query vectors at the row level.
    width = prefix.shape[1]
    query = _centered(
        x["trainQuery"].reshape(1024, width), x["testQuery"].reshape(2048, width)
    )
    kernel = query @ query[:1024].T
    kernel += hidden.repeat(8, axis=0).repeat(8, axis=1)
    row = _ridge(kernel / 2, labels.repeat(8, axis=0))
    return np.stack(full, axis=1), row.reshape(256, 8, 8)


def _tree(v, gate):
    states = _states(v["bits"][128:])
    eq(states, gate["states"])
    bound = audit(v["episode"])
    for key in ("choice", "follow", "support"):
        eq(bound[key], gate[key])
    one = np.zeros((256, 2, 8), bool)
    resolved = np.empty((256, 2, 2), int)
    for i in range(256):
        for rule in np.flatnonzero(bound["support"][i]):
            bit = _RULES[rule, bound["choice"][i]]
            one[i, bit, rule] = True
            second = _RULES[rule, bound["follow"][i, bit]]
            resolved[i, bit, second] = rule
    eq(one.sum(axis=2), 2)
    eq(one, gate["one"])
    eq(resolved, gate["resolved"])
    return states, bound


def _capture(x):
    eq(x["generalMax"], np.zeros(120))
    eq(x["best0"], x["repeat0"])
    for part, size in (("train", 128), ("test", 256)):
        eq(x[part + "Drift"], np.zeros(size))
        tokens = x[part + "Tokens"].reshape(size, 8, -1)
        bounds = x[part + "Bounds"].reshape(size, 8, 2)
        eq(bounds, np.broadcast_to(bounds[:, :1], bounds.shape))
        for block, (start, stop) in zip(tokens, bounds[:, 0], strict=True):
            if not 0 <= start < stop < block.shape[1]:
                raise ValueError("Expected the condition before the receipts")
            eq(block[:, :stop], np.tile(block[0, :stop], (8, 1)))

    def binary(name):
        values = x[name]
        if values.shape != (256, 8, 2) or not np.isfinite(values).all():
            raise ValueError(f"Invalid captured logits for {name}")
        return values[..., 1] > values[..., 0]

    writes = np.empty((256, 2, 3, 8), bool)
    for bit, k in np.ndindex(2, 3):
        writes[:, bit, k] = binary(("best", "other", "outside")[k] + str(bit))
    return writes, binary("testBase"), np.stack([binary("soft0"), binary("soft1")], 1)


def _branches(x, prior, v, gate, states, bound, j):
    writes, base, soft = _capture(x)
    eq(gate["preserved"][j], True)
    eq(writes, gate["writes"][j])
    scores, row = _scores(x, v, prior)
    np.testing.assert_allclose(scores, x["scores"], rtol=0, atol=1e-8)
    eq(x["scores"], gate["scores"][j])
    np.testing.assert_allclose(row, gate["rowscore"][j], rtol=0, atol=1e-8)
    # Use the exact stored scores for ties after checking both fits.
    output = np.empty((256, 2, 8, 10), bool)
    slots = np.empty((256, 2, 3), int)
    for i, (hybrid, hidden, char) in enumerate(x["scores"]):
        support = bound["support"][i]
        first = _RULES[:, bound["choice"][i]]
        rank = np.argsort(-hybrid, kind="stable")
        unconfirmed = rank[support[rank]][0]
        for bit in (0, 1):
            free = rank[first[rank] == bit]
            slots[i, bit, :2] = free[support[free]]
            slots[i, bit, 2] = free[~support[free]][0]
        eq(slots[i], x["slot"][i])
        eq(np.unique(slots[i]).size, 6)
        # A rule always reuses the same actual captured model outputs.
        written = dict(zip(slots[i].ravel(), writes[i].reshape(6, 8), strict=True))
        for bit in (0, 1):
            best = slots[i, bit, 0]
            unrestricted = rank[first[rank] == bit][0]
            pair = np.flatnonzero(support & (first == bit))
            hidden_best = pair[hidden[pair].argmax()]
            char_best = pair[char[pair].argmax()]
            per_row = gate["rowscore"][j, i][:, pair]
            row_best = pair[per_row.argmax(axis=1)]
            output[i, bit] = np.column_stack(
                (
                    written[best],
                    written[unconfirmed],
                    written[unrestricted],
                    base[i],
                    written[hidden_best],
                    soft[i, bit],
                    _RULES[best, states[i]],
                    _RULES[hidden_best, states[i]],
                    _RULES[char_best, states[i]],
                    _RULES[row_best, states[i]],
                )
            )
    eq(slots, gate["slot"][j])
    eq(output, gate["actions"][j])
    return output


def _answers(v, z, states, bound):
    lookup = {word: (g, k ^ 1) for (g, k), word in np.ndenumerate(h.p.panel())}
    group, rule = np.array([lookup[word] for word in v["conditions"][128:]]).T
    eq(z["group"], group)
    eq(z["rule"], rule)
    eq(v["language"][128:], group // 16)
    eq(np.sort(8 * group + rule), np.arange(256))
    eq(bound["support"][np.arange(256), rule], True)
    reply = _RULES[rule, bound["choice"]].astype(int)
    second = _RULES[rule, bound["follow"][np.arange(256), reply]]
    keep = states != bound["choice"][:, None]
    target = _RULES[rule[:, None], states]
    eq(z["reply"], reply)
    eq(z["second"], second)
    eq(z["keep"], keep)
    eq(z["target"], target)
    return group, reply, keep, target


def verify(v, gate, z, raw):
    states, bound = _tree(v, gate)
    arms = [_branches(*raw(j), v, gate, states, bound, j) for j in range(2)]
    group, reply, keep, target = _answers(v, z, states, bound)
    results = []
    for j, actions in enumerate(arms):
        chosen = actions[np.arange(256), reply]
        observed = chosen[keep].reshape(256, 7, 10)
        success = (observed == target[keep].reshape(256, 7, 1)).all(axis=1)
        eq(success, z["success"][j])
        stats = check.main(
            success,
            group,
            True,
            {
                k: z[k][j]
                for k in ("counts", "delta", "interval", "improved", "internal")
            },
        )
        results.append({"success": success, **stats})
    return {k: np.stack([r[k] for r in results]) for k in results[0]}


def report():
    v = io.load(h.p.DEST, PINS[8350])
    gate = io.load(h.DEST, PINS[8353])
    z = io.load(h.p.file(8354, "score"), PINS[8354])
    return {
        "run": 8355,
        "registration": h.p.REG,
        "sources": [PINS[n] for n in (8240, 8241, 8350, 8351, 8352, 8353, 8354)],
        "layout": "Reconstruct training rules, fixed prefix and row readouts, both branches, restored writes and seven unseen outcomes. Recheck paired bootstrap comparisons.",
    }, verify(v, gate, z, h.raw)


if __name__ == "__main__":
    io.save(DEST, *report())
