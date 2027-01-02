"""A local wire-version experiment conditional on selecting a function.

A query is an abstract address. There are no MASSIVE labels, customer requests
or live tools here. Call success is conditional on the caller's chosen function
and does not replace the separate semantic task. The Cartesian product is a
balanced intervention design, not a collection of independent language samples.
"""

import itertools
from typing import NamedTuple

import numpy as np

SEED = 472201001
PHASES = ("applied", "revoked", "reapplied")
CAUSES = ("workspace", "function")
METHODS = ("mlp", "no_probe", "copy", "ignore", "adopt", "direct", "stale")


class Receipt(NamedTuple):
    revision: int
    space: int
    function: int
    wire: int


class Service:
    """Each hypothetical call runs in a separate, rolled-back transaction."""

    def __init__(self, width, anchor):
        assert width >= 3 and 0 <= anchor < width
        self.width = width
        self.anchor = anchor
        self.revision = 0
        self.routes = [0] * (2 * width)
        self.entries = [0] * (2 * width)
        self.initial = self.read(0, anchor)
        self.probes = 0

    def read(self, space, fn):
        assert space in (0, 1) and 0 <= fn < self.width
        return Receipt(self.revision, space, fn, self.routes[space * self.width + fn])

    def change(self, cause, enabled):
        assert cause in CAUSES
        assert self.revision < 3 and enabled == (self.revision != 1)
        before = self.routes.copy()
        if cause == "workspace":
            self.routes[: self.width] = [int(enabled)] * self.width
        else:
            for space in (0, 1):
                self.routes[space * self.width + self.anchor] = int(enabled)
        self.revision += 1
        # Explicitly check the whole footprint, including the untouched addresses.
        for i, wire in enumerate(self.routes):
            ws, fn = divmod(i, self.width)
            affected = ws == 0 if cause == "workspace" else fn == self.anchor
            assert wire == (int(enabled) if affected else before[i])
            assert affected == (wire != before[i])
        return self.read(0, self.anchor)

    def probe(self, query):
        # Never reveal the selected function, even in the other workspace.
        fn = (self.anchor + 1) % self.width
        if fn == query:
            fn = (fn + 1) % self.width
        assert fn != query and fn != self.anchor
        self.probes += 1
        return self.read(0, fn)

    def execute(self, ws, fn, wire):
        assert wire in (0, 1)
        before = self.entries.copy()
        row = ws * self.width + fn
        accepted = self.read(ws, fn).wire == wire
        if accepted:
            self.entries[row] += 1
        assert self.entries[row] == before[row] + int(accepted)
        self.entries[row] = before[row]
        assert self.entries == before
        return accepted


def _fit(x, y):
    # Both networks start identically and receive the same number of updates.
    rng = np.random.default_rng(SEED)
    a = rng.normal(0, 0.8, (3, 8))
    b = rng.normal(0, 0.3, 8)
    c = rng.normal(0, 0.4, 8)
    d = 0.0
    for _ in range(1600):
        h = np.tanh(x @ a + b)
        p = 1 / (1 + np.exp(-(h @ c + d)))
        delta = (p - y) / len(y)
        hidden = delta[:, None] * c * (1 - h**2)
        a -= 0.25 * (x.T @ hidden)
        b -= 0.25 * hidden.sum(axis=0)
        c -= 0.25 * (h.T @ delta)
        d -= 0.25 * delta.sum()
    return {"a": a.tolist(), "b": b.tolist(), "c": c.tolist(), "d": float(d)}


def _classify(weights, x):
    h = np.tanh(np.asarray(x) @ weights["a"] + weights["b"])
    return int(h @ weights["c"] + weights["d"] >= 0.0)


def _develop():
    # A separate four-function namespace. The eight Boolean patterns are all
    # represented here. Transfer to new IDs is not unseen Boolean generalization.
    events = []
    for anchor, cause in itertools.product((0, 1), CAUSES):
        service = Service(4, anchor)
        receipt = service.change(cause, True)
        for ws, fn in itertools.product((0, 1), (anchor, anchor + 1)):
            probe = service.probe(fn)
            ok = [int(service.execute(ws, fn, wire)) for wire in (0, 1)]
            assert sum(ok) == 1
            events.append([list(receipt), list(probe), ws, fn, ok])
    x = np.array([[a[1] == ws, a[2] == fn, p[3]] for a, p, ws, fn, _ in events], float)
    y = np.array([ok[1] for *_, ok in events], float)
    assert len(np.unique(x, axis=0)) == 8
    full = _fit(x, y)
    x[:, 2] = 0.5
    return {"seed": SEED, "receipts": events, "mlp": full, "no_probe": _fit(x, y)}


def direct(anchor, probe, ws, fn):
    """Eliminate incompatible hypotheses using only observed receipts."""
    assert anchor.revision == probe.revision and anchor.function != probe.function
    candidates = (
        lambda s, f: anchor.wire * int(s == anchor.space),
        lambda s, f: anchor.wire * int(f == anchor.function),
    )
    votes = {
        h(ws, fn) for h in candidates if h(probe.space, probe.function) == probe.wire
    }
    # At revocation the two causes are indistinguishable but make the same call.
    assert len(votes) == 1
    return votes.pop()


def predict(models, initial, anchor, probe, ws, fn, prior):
    assert initial.revision == 0 and initial.wire == 0
    assert probe.function != fn and anchor.revision == probe.revision
    assert (initial.space, initial.function) == (anchor.space, anchor.function)
    same = (int(ws == anchor.space), int(fn == anchor.function))

    # The anchor receipt supplies the corrected value, including its revocation.
    # The learned decision only determines whether this correction applies.
    def choose(name, observation):
        relevant = _classify(models[name], (*same, observation))
        return anchor.wire if relevant else initial.wire

    learned = choose("mlp", probe.wire)
    return {
        "mlp": learned,
        "no_probe": choose("no_probe", 0.5),
        "copy": probe.wire,
        "ignore": initial.wire,
        "adopt": anchor.wire,
        "direct": direct(anchor, probe, ws, fn),
        "stale": learned if prior is None else prior,
    }


def _empty(width):
    return {
        "total": 0,
        "correct": 0,
        "probes": 0,
        "stale_reused": 0,
        "unrelated_attempts": 0,
        "missed_changes": 0,
        "unrelated_mutations": 0,
        "by_function": [0] * width,
    }


def _uniform(counts):
    assert len(set(counts)) == 1
    return counts[0]


def _run(width):
    models = _develop()
    cases = width * len(CAUSES) * 2 * width
    stats = {
        k: {
            "phase": {p: _empty(width) for p in PHASES},
            "all_three": [0] * width,
            "prediction_restored": 0,
        }
        for k in METHODS
    }
    traces = []
    reads = 0
    for anchor, cause in itertools.product(range(width), CAUSES):
        service = Service(width, anchor)
        trace = {
            "anchor": anchor,
            "cause": cause,
            "old": list(service.initial),
            "steps": [],
        }
        traces.append(trace)
        history = []
        for idx, phase in enumerate(PHASES):
            fact = service.change(cause, idx != 1)
            outcomes = {k: 0 for k in METHODS}
            probes = set()
            expected = 0
            for row in range(2 * width):
                ws, fn = divmod(row, width)
                probe = service.probe(fn)
                probes.add(probe)
                previous = None if not history else history[0]["mlp"][row]
                guesses = predict(
                    models, service.initial, fact, probe, ws, fn, previous
                )
                gold = service.read(ws, fn).wire
                expected |= gold << row
                for method, wire in guesses.items():
                    passed = service.execute(ws, fn, wire)
                    outcomes[method] |= int(passed) << row
                    m = stats[method]["phase"][phase]
                    m["total"] += 1
                    m["correct"] += int(passed)
                    m["by_function"][fn] += int(passed)
                    m["unrelated_attempts"] += int(wire == 1 and gold == 0)
                    m["missed_changes"] += int(wire == 0 and gold == 1)
                    m["unrelated_mutations"] += int(passed and wire != gold)
                    m["probes"] += int(
                        method in ("mlp", "copy", "direct")
                        or (method == "stale" and idx == 0)
                    )
                    m["stale_reused"] += int(method == "stale" and idx > 0)
                if row == 0:
                    phase_guesses = {k: [] for k in METHODS}
                for method, wire in guesses.items():
                    phase_guesses[method].append(wire)
            history.append(phase_guesses)
            assert len(probes) == 2
            # Lossless compact receipts. Bit (space * width + fn) marks wire 1
            # or acceptance. Rejected requests necessarily used the other wire.
            trace["steps"].append(
                {
                    "fact": list(fact),
                    "probes": [list(p) for p in sorted(probes)],
                    "wire": hex(expected),
                    "accepted": {k: hex(v) for k, v in outcomes.items()},
                }
            )
        first, revoked, last = trace["steps"]
        assert first["wire"] == last["wire"] and int(revoked["wire"], 16) == 0
        for k in METHODS:
            for row in range(2 * width):
                passed = all(
                    int(step["accepted"][k], 16) & (1 << row) for step in trace["steps"]
                )
                stats[k]["all_three"][row % width] += int(passed)
                stats[k]["prediction_restored"] += int(
                    history[0][k][row] == history[2][k][row]
                )
        reads += service.probes
    for item in stats.values():
        item["per_function_all_three"] = _uniform(item["all_three"])
        item["all_three"] = sum(item["all_three"])
        for m in item["phase"].values():
            assert m["total"] == cases and m["unrelated_mutations"] == 0
            assert m["correct"] + m["unrelated_attempts"] + m["missed_changes"] == cases
            m["per_function_correct"] = _uniform(m.pop("by_function"))
            m["per_function_total"] = cases // width
        for key in (
            "total",
            "correct",
            "probes",
            "unrelated_mutations",
            "unrelated_attempts",
            "missed_changes",
            "stale_reused",
        ):
            item[key] = sum(s[key] for s in item["phase"].values())
    assert reads == cases * 3
    return {
        "width": width,
        "cases": cases,
        "trials": reads,
        "cases_per_function": cases // width,
        "shared_probe_reads": reads,
        "methods": stats,
        "training": models,
        "receipts": traces,
    }


def run_service():
    """All 55 abstract candidate functions, subject to the selected-function condition."""
    return _run(55)
