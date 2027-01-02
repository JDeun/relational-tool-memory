"""MAGNESIUM. An editable, provenance-aware write before the query arrives."""

import json
from itertools import product
from typing import NamedTuple

import torch

DT = torch.float64
SEEDS = (1721201, 1721202, 1721203)
SOURCES = ("T0", "T1", "J")
FIRST = (1, -1, -1, 1, -1, 1)
# For each changed source, list its linear coefficient followed by the
# two interaction coefficients and the other source in each interaction.
TOUCH = (((0, 3, 4), (1, 2)), ((1, 3, 5), (0, 2)), ((2, 4, 5), (0, 1)))


def features(sums):
    """Input is a batch of raw signed sums. No question information enters."""
    x = torch.as_tensor(sums, dtype=DT)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError("expected a batch of triples")
    a, b, w = (x / 3).unbind(1)
    return torch.stack((a, b, w, a * b, a * w, b * w), 1)


class Event(NamedTuple):
    uid: int
    source: str
    first: int
    second: int


class Copy(NamedTuple):
    uid: int
    ref: int


class Ledger:
    """Journal changes to the six initial sources without snapshotting matrices.

    The first signs are fixed representatives of the uninformative common
    polarity in each pair. Copies are aliases, not independent measurements.
    Only the event log is exact under unbounded editing. Reversing FP64
    increments is checked to a numerical tolerance over the declared traces.
    """

    def __init__(self, z, weights):
        if len(z) != 6 or any(x not in (-1, 1) for x in z):
            raise ValueError("expected six signed products")
        self.weights = torch.as_tensor(weights, dtype=DT).detach()
        if self.weights.shape != (6, 24):
            raise ValueError("expected six 24-element coefficients")
        self.original = tuple(
            Event(i, SOURCES[i // 2], x, x * int(z[i])) for i, x in enumerate(FIRST)
        )
        self.events = list(self.original)
        self.sums = tuple(int(z[i]) + int(z[i + 1]) for i in (0, 2, 4))
        vec = features([self.sums]).to(self.weights.device)
        self.matrix = (vec @ self.weights).view(4, 3, 2)
        self.updates = 0
        self._past = []
        self._future = []

    def resolve(self, i):
        e = self.events[i]
        return self.events[e.ref] if isinstance(e, Copy) else e

    def _change(self, source, increment):
        rows, (j, k) = TOUCH[source]
        old = self.sums
        new = old[source] + increment
        delta = new / 3 - old[source] / 3
        vector = self.weights.new_tensor(
            (delta, delta * (old[j] / 3), delta * (old[k] / 3))
        )
        change = vector @ self.weights[list(rows)]
        self.matrix.add_(change.view_as(self.matrix))
        self.sums = old[:source] + (new,) + old[source + 1 :]
        self.updates += 1

    def _apply(self, action, reverse):
        if isinstance(action, int):
            e = self.events[action]
            self._change(action // 2, -2 * e.first * e.second)
            self.events[action] = e._replace(second=-e.second)
            return
        if reverse:
            if self.events[-1] != action:
                raise ArithmeticError("journal order")
            self.events.pop()
        else:
            self.events.append(action)
        if isinstance(action, Event):
            self._change(2, (-1 if reverse else 1) * action.first * action.second)

    def _commit(self, action):
        self._apply(action, False)
        self._past.append(action)
        self._future.clear()

    def flip(self, i):
        if i not in range(6):
            raise IndexError(i)
        self._commit(int(i))

    def copy(self):
        self._commit(Copy(len(self.events), 4))

    def append_j(self, y):
        if y not in (-1, 1):
            raise ValueError("expected a signed observation")
        i = len(self.events)
        first = 1 if i % 2 == 0 else -1
        self._commit(Event(i, "J", first, first * int(y)))

    def undo(self):
        action = self._past.pop()
        self._apply(action, True)
        self._future.append(action)

    def redo(self):
        action = self._future.pop()
        self._apply(action, False)
        self._past.append(action)


def verify(book, matrix, ptr, z, kind, y):
    if book.matrix is not matrix or book.matrix.data_ptr() != ptr:
        raise ArithmeticError("matrix storage replaced")
    if len(book.events) != 6 + int(kind != "base"):
        raise ArithmeticError("wrong event count")
    raw = [0, 0, 0]
    for i, e in enumerate(book.events):
        if e.uid != i:
            raise ArithmeticError("identity")
        if isinstance(e, Copy):
            if kind != "copy" or e.ref != 4 or book.resolve(i) != book.events[4]:
                raise ArithmeticError("bad provenance")
            continue
        group = min(i // 2, 2)
        if e.source != SOURCES[group] or e.first * e.second != (z[i] if i < 6 else y):
            raise ArithmeticError("bad pair")
        if i < 6 and e.first != FIRST[i]:
            raise ArithmeticError("00 observation modified")
        raw[group] += e.first * e.second
    if kind == "copy" and not isinstance(book.events[-1], Copy):
        raise ArithmeticError("missing link")
    if tuple(raw) != book.sums:
        raise ArithmeticError("stale totals")
    expected = (features([raw]) @ book.weights).view_as(matrix)
    err = float((matrix - expected).abs().max())
    if not err <= 1e-10:
        raise ArithmeticError("matrix differs from rebuilding")
    return err


def trial(seed):
    rng = torch.Generator().manual_seed(seed)
    weights = torch.randn((6, 24), dtype=DT, generator=rng)
    other = Ledger((1, -1, 1, 1, -1, -1), weights)
    saved = other.matrix.clone()
    results = {}
    for name, actions in (("flip", range(6)), ("fresh", (-1, 1)), ("copy", (0,))):
        worst = {key: 0.0 for key in ("edit", "undo", "redo")}
        cases = updates = 0
        for z in product((-1, 1), repeat=6):
            for a in actions:
                book = Ledger(z, weights)
                matrix = book.matrix
                ptr = matrix.data_ptr()
                changed = list(z)
                before = "base"
                after = name
                if name == "flip":
                    # Edit an original while its reference is still live.
                    book.copy()
                    before = after = "copy"
                    changed[a] *= -1
                    book.flip(a)
                elif name == "copy":
                    book.copy()
                else:
                    book.append_j(a)
                for stage, previous in worst.items():
                    if stage == "undo":
                        book.undo()
                    elif stage == "redo":
                        book.redo()
                    expected = (z, before) if stage == "undo" else (changed, after)
                    err = verify(book, matrix, ptr, *expected, a)
                    worst[stage] = max(previous, err)
                    if not torch.equal(other.matrix, saved) or other.events != list(
                        other.original
                    ):
                        raise ArithmeticError("unrelated ledger mutated")
                if book.updates != 3 * int(name != "copy"):
                    raise ArithmeticError("update count")
                cases += 1
                updates += book.updates
        results[name] = {
            "cases": cases,
            "updates": updates,
            "coefficient_rows": 3 * updates,
            "macs": 3 * 24 * updates,
            "errors": worst,
        }
    return {
        "seed": seed,
        "histories": 64,
        "cases": results,
        "matrix_elements": 24,
        "tol": 1e-10,
        "unrelated_changed": 0,
        "replacements": 0,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps([trial(seed) for seed in SEEDS], sort_keys=True, allow_nan=False))
