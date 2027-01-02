"""Enumerate exact response partitions, without reading decoder state."""

import json
from collections import Counter, defaultdict

import numpy as np
from rtm_dialog_audit import verify_row
from rtm_dialog_tool import PREFIX, TARGETS, WORLDS, new, query, witnesses

BYTES = tuple(bytes([i]) for i in range(256))
FOLLOW = tuple((b, f) for b in (b"", *BYTES) for f in (False, True))
METRICS = ("first", "second", "both", "identity")


def ids(seq):
    labels = {}
    return [labels.setdefault(s, len(labels)) for s in seq]


def table(worlds=WORLDS, prefix=PREFIX, targets=TARGETS):
    return [tuple(query(w, prefix, [t], True)[1] for t in targets) for w in worlds]


def label_matrix(pairs):
    t = np.array([ids(x) for x in zip(*pairs, strict=True)]).T
    return np.column_stack([t, ids(pairs), np.arange(len(pairs))])


def session_row(a, sessions):
    first = []
    second = []
    complete = []
    disagreements = 0
    for decoder in sessions:
        decoder.reset()
        assert decoder.decode(PREFIX) == ""
        y = decoder.decode(a)
        first.append(y)
        tails = []
        full = []
        for b, final in FOLLOW:
            decoder.reset()
            decoder.decode(PREFIX)
            assert decoder.decode(a) == y
            q = decoder.decode(b, final)
            tails.append(q)
            decoder.reset()
            decoder.decode(PREFIX)
            u = decoder.decode(a + b, final)
            full.append(u)
            disagreements += int(y + q != u)
        second.append(tails)
        complete.append(full)
    return (
        np.array(ids(first)),
        np.array([ids(x) for x in zip(*second, strict=True)]),
        np.array([ids(x) for x in zip(*complete, strict=True)]),
        disagreements,
    )


def values(response, labels):
    # One score per query and objective. Counts are exact integers.
    nqueries, n = response.shape
    if n == 1:
        return np.ones((nqueries, 4), dtype=int)
    width = int(response.max()) + 1
    index = response + np.arange(nqueries)[:, None] * width
    results = []
    for col in labels.T:
        _, compact = np.unique(col, return_inverse=True)
        count = int(compact.max()) + 1
        if count == n:
            hist = np.bincount(index.ravel(), minlength=nqueries * width)
            results.append((hist.reshape(nqueries, width) > 0).sum(1))
        else:
            hist = np.bincount(
                (index * count + compact).ravel(), minlength=nqueries * width * count
            )
            results.append(hist.reshape(nqueries, width, count).max(2).sum(1))
    return np.column_stack(results)


def best_row(first, second, labels):
    untested = values(np.zeros((1, len(first)), int), labels)[0]
    one = values(first[None, :], labels)[0]
    fixed = np.zeros((len(second), 4), int)
    adaptive = np.zeros(4, int)
    action = {}
    for a in np.unique(first):
        mask = first == a
        scores = values(second[:, mask], labels[mask])
        fixed += scores
        adaptive += scores.max(0)
        action[int(a)] = int(scores[:, 2].argmax())
    decision = np.stack([untested, one, fixed.max(0), adaptive])
    return decision, action, fixed.argmax(0)


def check(first, second, labels, expected):
    got = verify_row(first, second, labels[:, :2])
    if got != {key: expected[:, j].tolist() for j, key in enumerate(METRICS)}:
        raise ArithmeticError("independent disagreement")


def play(a, actions, pairs):
    # Diagnostic and target sessions are always separate.
    branches = {}
    trie = defaultdict(list)
    for i, world in enumerate(WORLDS):
        decoder = new(world)
        assert decoder.decode(PREFIX) == ""
        seen = decoder.decode(a)
        branch = branches.setdefault(seen, len(branches))
        b, final = FOLLOW[actions[branch]]
        obs = decoder.decode(b, final)
        trie[seen, obs].append(i)
    total = np.zeros(3, int)
    # Any leaf decoder constructed here is privileged and does not train the learner.
    for members in trie.values():
        best = Counter(pairs[i] for i in members).most_common(1)[0][0]
        for i in members:
            total += np.array(
                [pairs[i][0] == best[0], pairs[i][1] == best[1], pairs[i] == best]
            )
    return {
        "hits": total.tolist(),
        "branches": len(branches),
        "leaves": len(trie),
        "second": [
            [FOLLOW[actions[j]][0].hex(), FOLLOW[actions[j]][1]]
            for j in range(len(branches))
        ],
    }


def report():
    pairs = table()
    labels = label_matrix(pairs)
    sessions = [new(w) for w in WORLDS]
    empty = np.array(
        [ids([query(w, PREFIX, [b""], f)[1] for w in WORLDS]) for f in (False, True)]
    )
    compound = values(empty, labels)
    uniform = []
    combined = []
    choices = []
    action_maps = []
    checked = set()
    disagreements = 0
    for index, a in enumerate(BYTES):
        first, second, one, delta = session_row(a, sessions)
        disagreements += delta
        scores, actions, selected = best_row(first, second, labels)
        if index % 17 == 0:
            check(first, second, labels, scores)
            checked.add(index)
        uniform.append(scores)
        combined.append(values(one, labels))
        action_maps.append(actions)
        choices.append(selected)
    counts = np.stack(uniform)
    complete = np.vstack([compound, *combined])
    opt = counts.argmax(0)
    extra = set(opt.ravel().tolist())
    for winner in complete.argmax(0):
        if winner >= 2:
            extra.add((int(winner) - 2) // len(FOLLOW))
    for index in sorted(extra - checked):
        first, second, _, _ = session_row(BYTES[index], sessions)
        check(first, second, labels, uniform[index])
        checked.add(index)
    best = int(opt[3, 2])
    replay = play(BYTES[best], action_maps[best], pairs)
    assert replay["hits"][2] == counts[best, 3, 2]
    result = {}
    for j, key in enumerate(METRICS):
        first_fixed = int(opt[2, j])
        b, f = FOLLOW[choices[first_fixed][j]]
        winner = int(complete[:, j].argmax())
        if winner < 2:
            msg, flush = b"", bool(winner)
        else:
            x, k = divmod(winner - 2, len(FOLLOW))
            suffix, flush = FOLLOW[k]
            msg = BYTES[x] + suffix
        result[key] = {
            "target_classes": int(labels[:, j].max() + 1),
            "no": int(counts[0, 0, j]),
            "first_only": int(counts[:, 1, j].max()),
            "compound": int(complete[:, j].max()),
            "fixed": int(counts[:, 2, j].max()),
            "adaptive": int(counts[:, 3, j].max()),
            "compound_input": [msg.hex(), flush],
            "fixed_inputs": [BYTES[first_fixed].hex(), b.hex(), f],
            "adaptive_first": BYTES[opt[3, j]].hex(),
        }
    return {
        "controls": witnesses(),
        "worlds": len(pairs),
        "single_options": len(complete),
        "two_options": len(BYTES) * len(FOLLOW),
        "response_mismatches": disagreements,
        "audited": sorted(checked),
        "summary": result,
        "replay": replay,
    }


if __name__ == "__main__":
    print(json.dumps(report(), sort_keys=True, indent=2))
