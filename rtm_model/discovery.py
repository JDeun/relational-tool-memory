"""Induce scoped comparisons and verify them with approved tool experiments."""

from dataclasses import dataclass
from functools import reduce
from itertools import combinations
from operator import and_, eq, lt, or_, xor


COMPARISONS = {"<": lt, "=": eq}
CONNECTIVES = {"and": and_, "or": or_, "xor": xor}


def categorical(field):
    return isinstance(field, tuple) and field[0] == "symbol"


def coordinate(field):
    if not isinstance(field, tuple):
        return field
    if categorical(field):
        return field[2:]
    if field[0] in ("length", "value"):
        return field[1:]
    return field


def single_change(fields, row, other, read_only):
    changed = {field for field, left, right in zip(fields, row, other, strict=True) if left != right}
    return not changed & read_only and len({coordinate(field) for field in changed}) == 1


def ambiguities(masks, pending):
    return ((reduce(or_, masks) ^ reduce(and_, masks)) & pending).bit_count()


def measurements(value, path=()):
    """Extract named pre-execution measurements without interpreting field names."""
    if isinstance(value, dict):
        for key, child in sorted(value.items()):
            yield from measurements(child, (*path, key))
    elif isinstance(value, (list, str, bytes)):
        yield ("length", *path), len(value)
    elif type(value) in (int, bool):
        yield ("value", *path), int(value)


@dataclass(frozen=True)
class Condition:
    name: tuple[str, ...]
    operator: str
    threshold: int | tuple[str, ...]
    invert: bool = False

    def holds(self, row):
        right = self.threshold if type(self.threshold) is int else row[self.threshold]
        return COMPARISONS[self.operator](row[self.name], right) != self.invert


@dataclass(frozen=True)
class Compound:
    left: Condition
    connective: str
    right: Condition

    def holds(self, row):
        return CONNECTIVES[self.connective](self.left.holds(row), self.right.holds(row))


@dataclass(frozen=True)
class Check:
    basis: int
    anchor: int
    point: int
    epoch: object


@dataclass(frozen=True)
class Evidence:
    point: int
    rejected: int
    kind: str = "observation"

    def __post_init__(self):
        if (type(self.point) is not int or self.point < 0 or type(self.rejected) is not int
                or self.rejected not in (0, 1) or self.kind not in ("observation", "intervention")):
            raise ValueError("Invalid execution evidence.")


class Discovery:
    """One finite, authorized experiment grid. The supported grammar is numeric comparison."""

    def __init__(self, points, *, relational=True, compound=False, read_only=(), prefer_coverage=False):
        points = tuple(dict(point) for point in points)
        if not 1 <= len(points) <= 128:
            raise ValueError("Expected at most 128 approved points.")
        fields = sorted(set.intersection(*(set(point) for point in points)))
        if len(fields) > 16 or any(type(point[key]) is not int for point in points for key in fields):
            raise ValueError("Expected up to 16 complete integer measurements.")
        self._rows = tuple(tuple(point[field] for field in fields) for point in points)
        read_only = set(read_only)
        self._near = tuple(tuple(j for j, other in enumerate(self._rows)
                                 if single_change(fields, row, other, read_only))
                           for row in self._rows)
        self._grid_mask = (1 << len(points)) - 1
        self._prefer_coverage = prefer_coverage
        self._hypotheses = {0: [None], self._grid_mask: [None]}
        constants = {key: sorted({point[key] for point in points}) for key in fields}
        for left in fields:
            for right in constants[left]:
                if not categorical(left):
                    self._add(Condition(left, "<", right), points)
                self._add(Condition(left, "=", right), points)
        if relational:
            for left, right in combinations(fields, 2):
                if not categorical(left) and not categorical(right):
                    self._add(Condition(left, "<", right), points)
                    self._add(Condition(right, "<", left), points)
                    self._add(Condition(left, "=", right), points)
                elif categorical(left) and categorical(right) and left[1] == right[1]:
                    self._add(Condition(left, "=", right), points)
        if compound:
            self._compose()
        self._events = {}
        self._epoch = object()
        self.revision = 0

    @property
    def evidence(self):
        return tuple(self._events.items())

    def _add(self, condition, points):
        mask = sum(1 << i for i, point in enumerate(points) if condition.holds(point))
        if mask in (0, self._grid_mask):
            return
        self._hypotheses.setdefault(mask, []).append(condition)
        inverse = Condition(condition.name, condition.operator, condition.threshold, True)
        self._hypotheses.setdefault(mask ^ self._grid_mask, []).append(inverse)

    def _compose(self):
        atoms = [(mask, terms[0]) for mask, terms in self._hypotheses.items() if terms[0] is not None]
        if len(atoms) > 128:
            raise ValueError("Compound discovery supports up to 128 distinct atomic comparisons.")
        atomic_masks = {mask for mask, _ in atoms} | {0, self._grid_mask}
        for (mask_a, atom_a), (mask_b, atom_b) in combinations(atoms, 2):
            for connective, apply in CONNECTIVES.items():
                mask = apply(mask_a, mask_b)
                if mask not in atomic_masks:
                    self._hypotheses.setdefault(mask, []).append(Compound(atom_a, connective, atom_b))

    def observe(self, identity, evidence):
        if not isinstance(identity, str) or not identity or evidence.point >= len(self._rows):
            raise ValueError("Unknown execution identity or point.")
        if identity in self._events and self._events[identity] != evidence:
            raise ValueError("Use correct to change existing evidence.")
        if identity not in self._events:
            self._events[identity] = evidence
            self.revision += 1

    def correct(self, identity, rejected):
        event = self._events[identity]
        new = Evidence(event.point, rejected, event.kind)
        if new != event:
            self._events[identity] = new
            self.revision += 1

    def retract(self, identity):
        del self._events[identity]
        self.revision += 1

    def survivors(self):
        positive = negative = 0
        for row in self._events.values():
            if row.rejected:
                positive |= 1 << row.point
            else:
                negative |= 1 << row.point
        if positive & negative:
            return ()
        return tuple(mask for mask in self._hypotheses if mask & positive == positive and not mask & negative)

    def needs_measurement(self):
        return len({row.rejected for row in self._events.values()}) == 2 and not self.survivors()

    def plan(self):
        survivors = self.survivors()
        seen = {event.point for event in self._events.values()}
        pending = self._grid_mask ^ sum(1 << point for point in seen)
        options = []
        for anchor in sorted(seen):
            for point in self._near[anchor]:
                if point in seen:
                    continue
                rejects = [mask for mask in survivors if mask & (1 << point)]
                if not 0 < len(rejects) < len(survivors):
                    continue
                penalty = 0
                if self._prefer_coverage:
                    accepts = [mask for mask in survivors if not mask & (1 << point)]
                    penalty = len(rejects) * ambiguities(rejects, pending) + len(accepts) * ambiguities(accepts, pending)
                options.append((penalty, max(len(rejects), len(survivors) - len(rejects)), point, anchor))
        if not options:
            return None
        _, _, point, anchor = min(options)
        return Check(self.revision, anchor, point, self._epoch)

    def record(self, identity, check, rejected):
        if self.plan() != check or check is None:
            raise ValueError("Intervention no longer matches the evidence and experiment grid.")
        self.observe(identity, Evidence(check.point, rejected, "intervention"))

    def forecast(self, point):
        if type(point) is not int or not 0 <= point < len(self._rows):
            return None
        survivors = self.survivors()
        return self._agreed(survivors, point)

    @staticmethod
    def _agreed(survivors, point):
        if not survivors:
            return None
        possible = {int(bool(mask & (1 << point))) for mask in survivors}
        return possible.pop() if len(possible) == 1 else None

    def agreements(self):
        survivors = self.survivors()
        return [self._agreed(survivors, point) for point in range(len(self._rows))]

    def explanation(self):
        survivors = self.survivors()
        if len(survivors) != 1 or not any(row.kind == "intervention" for row in self._events.values()):
            return ()
        return tuple(condition for condition in self._hypotheses[survivors[0]] if condition is not None)
