"""Induce scoped comparisons and verify them with approved tool experiments."""

from collections import deque
from copy import copy
from dataclasses import dataclass, replace
from itertools import chain, combinations
from operator import and_, eq, lt, or_, xor


COMPARISONS = {"<": lt, "=": eq}
CONNECTIVES = {"and": and_, "or": or_, "xor": xor}
PRESENCE_DOMAIN = "rtm/json-field-presence/1"


def categorical(field):
    return isinstance(field, tuple) and field[0] == "symbol"


def decimal_domain(field):
    return field[1:3] if isinstance(field, tuple) and field[0] == "decimal" else None


def required_presence(field):
    if isinstance(field, tuple):
        if field[0] == "optional_integer":
            return ("symbol", PRESENCE_DOMAIN, *field[1:])
        if field[0] == "text_length":
            return ("symbol", PRESENCE_DOMAIN, *field[2:])
    return None


def coordinate(field):
    if not isinstance(field, tuple):
        return field
    if categorical(field) or field[0] == "text_length":
        return field[2:]
    if decimal_domain(field) is not None:
        return field[3:]
    if field[0] in ("length", "value", "optional_integer"):
        return field[1:]
    return field


def single_change(fields, row, other, read_only):
    changed = {field for field, left, right in zip(fields, row, other, strict=True) if left != right}
    return not changed & read_only and len({coordinate(field) for field in changed}) == 1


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
class PresentCondition(Condition):
    guards: tuple[tuple[str, ...], ...] = ()

    def holds(self, row):
        if any(row[guard] != 2 for guard in self.guards):
            return self.invert
        return super().holds(row)


def compare(left, operator, right):
    operands = (left,) if type(right) is int else (left, right)
    guards = tuple(guard for field in operands if (guard := required_presence(field)) is not None)
    if guards:
        return PresentCondition(left, operator, right, guards=guards)
    return Condition(left, operator, right)


@dataclass(frozen=True)
class Compound:
    left: Condition
    connective: str
    right: Condition

    def holds(self, row):
        return CONNECTIVES[self.connective](self.left.holds(row), self.right.holds(row))


@dataclass(frozen=True)
class GuardedTruthTable:
    guard: tuple[str, ...]
    contexts: tuple[tuple[str, ...], tuple[str, ...]]
    mask: int

    def holds(self, row):
        first, second = (row[context] for context in self.contexts)
        return row[self.guard] == 1 and bool(self.mask & (1 << (2 * first + second)))


@dataclass(frozen=True)
class Check:
    basis: int
    anchor: int
    point: int
    epoch: object
    discriminating: bool = True
    confirmation: tuple[str, ...] = ()
    joint_hypothesis: bool = False
    independent_of_sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class Evidence:
    point: int
    rejected: int
    kind: str = "observation"
    failure_code: str | None = None

    def __post_init__(self):
        if (type(self.point) is not int or self.point < 0 or type(self.rejected) is not int
                or self.rejected not in (0, 1) or self.kind not in ("observation", "intervention")
                or (self.failure_code is not None and (self.rejected != 1 or not isinstance(self.failure_code, str)))):
            raise ValueError("Invalid execution evidence.")

    def snapshot(self):
        value = {"point": self.point, "rejected": self.rejected, "kind": self.kind}
        if self.failure_code is not None:
            value["failure_code"] = self.failure_code
        return value


class Discovery:
    """One finite, authorized experiment grid. The supported grammar is numeric comparison."""

    def __init__(self, points, *, relational=True, compound=False, read_only=(), bounded_forecast=False,
                 guarded_rules=(), allow_probe_paths=False):
        points = tuple(dict(point) for point in points)
        if not 1 <= len(points) <= 128:
            raise ValueError("Expected at most 128 approved points.")
        fields = sorted(set.intersection(*(set(point) for point in points)))
        if len(fields) > 16 or any(type(point[key]) is not int for point in points for key in fields):
            raise ValueError("Expected up to 16 complete integer measurements.")
        optional = {key: guard for key in fields if (guard := required_presence(key)) is not None}
        if not set(optional.values()) <= set(fields):
            raise ValueError("Guarded measurements require matching presence measurements.")
        self._rows = tuple(tuple(point[field] for field in fields) for point in points)
        read_only = set(read_only)
        self._near = tuple(tuple(j for j, other in enumerate(self._rows)
                                 if single_change(fields, row, other, read_only))
                           for row in self._rows)
        self._allow_probe_paths = allow_probe_paths
        self._grid_mask = (1 << len(points)) - 1
        self._hypotheses = {0: [None], self._grid_mask: [None]}
        constants = {key: sorted({point[key] for point in points if key not in optional or point[optional[key]] == 2})
                     for key in fields}
        self._forecast_atoms = [] if bounded_forecast else None
        self._forecast_compound = compound
        if bounded_forecast:
            self._bounds = {key: (values[0], values[-1]) if values else (0, 0) for key, values in constants.items()}
            self._levels = {key: frozenset(values) for key, values in constants.items()}
            self._presence_columns = {key: (guard, fields.index(guard)) for key, guard in optional.items()}
        for left in fields:
            for right in constants[left]:
                if not categorical(left):
                    self._add(compare(left, "<", right), points)
                self._add(compare(left, "=", right), points)
        if relational:
            for left, right in combinations(fields, 2):
                if not categorical(left) and not categorical(right) and decimal_domain(left) == decimal_domain(right):
                    self._add(compare(left, "<", right), points)
                    self._add(compare(right, "<", left), points)
                    self._add(compare(left, "=", right), points)
                elif categorical(left) and categorical(right) and left[1] == right[1]:
                    self._add(Condition(left, "=", right), points)
        if compound:
            self._compose()
        self._guarded_rules = []
        for rule in guarded_rules:
            mask = sum(1 << i for i, point in enumerate(points) if rule.holds(point))
            self._hypotheses.setdefault(mask, []).append(rule)
            if bounded_forecast:
                self._guarded_rules.append((mask, rule))
        self._events = {}
        self._epoch = object()
        self.revision = 0

    def fresh(self):
        """Reuse the read-only grid indexes with independent evidence and plan identity."""
        empty = copy(self)
        empty._events = {}
        empty._epoch = object()
        empty.revision = 0
        return empty

    @property
    def evidence(self):
        return tuple(self._events.items())

    def evidence_for(self, identities):
        return tuple(self._events.get(identity) for identity in identities)

    def _add(self, condition, points):
        mask = sum(1 << i for i, point in enumerate(points) if condition.holds(point))
        if self._forecast_atoms is not None:
            self._forecast_atoms.append((mask, condition))
        if mask in (0, self._grid_mask):
            return
        self._hypotheses.setdefault(mask, []).append(condition)
        inverse = replace(condition, invert=True)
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

    def correct(self, identity, rejected, *, failure_code=None):
        event = self._events[identity]
        new = replace(event, rejected=rejected, failure_code=failure_code)
        if new != event:
            self._events[identity] = new
            self.revision += 1

    def retract(self, identity):
        del self._events[identity]
        self.revision += 1

    def _outcome_masks(self):
        positive = negative = 0
        for row in self._events.values():
            if row.rejected:
                positive |= 1 << row.point
            else:
                negative |= 1 << row.point
        return positive, negative

    def survivors(self):
        positive, negative = self._outcome_masks()
        if positive & negative:
            return ()
        return tuple(mask for mask in self._hypotheses if mask & positive == positive and not mask & negative)

    def needs_measurement(self):
        return len({row.rejected for row in self._events.values()}) == 2 and not self.survivors()

    def plan(self, allowed=None):
        survivors = self.survivors()
        if len(survivors) < 2:
            return None
        seen = {event.point for event in self._events.values()}
        options = []
        for anchor in sorted(seen):
            for point in self._near[anchor]:
                if point in seen or (allowed is not None and point not in allowed):
                    continue
                ones = sum(bool(mask & (1 << point)) for mask in survivors)
                if 0 < ones < len(survivors):
                    options.append((max(ones, len(survivors) - ones), point, anchor))
        if options:
            _, point, anchor = min(options)
            return Check(self.revision, anchor, point, self._epoch)
        if self._allow_probe_paths and seen:
            return self._path_probe(seen, survivors, allowed)
        return None

    def _path_probe(self, seen, survivors, allowed):
        remaining = {point for point in range(len(self._rows)) if point not in seen
                     and (allowed is None or point in allowed)}
        any_rejection, all_reject = 0, self._grid_mask
        for mask in survivors:
            any_rejection |= mask
            all_reject &= mask
        disagreement = any_rejection ^ all_reject
        if not any(disagreement & (1 << point) for point in remaining):
            return None
        frontier = deque()
        for anchor in sorted(seen):
            for point in self._near[anchor]:
                if point in remaining:
                    remaining.remove(point)
                    frontier.append((point, anchor, point))
        while frontier:
            point, anchor, first = frontier.popleft()
            if disagreement & (1 << point):
                return Check(self.revision, anchor, first, self._epoch, discriminating=False)
            for neighbor in self._near[point]:
                if neighbor in remaining:
                    remaining.remove(neighbor)
                    frontier.append((neighbor, anchor, first))
        return None

    def confirm(self, candidates, changes_input):
        seen = {event.point for event in self._events.values()}
        for point, instruments in candidates:
            if point in seen:
                continue
            for anchor in self._near[point]:
                if anchor in seen and changes_input(anchor, point):
                    return Check(self.revision, anchor, point, self._epoch, discriminating=False, confirmation=instruments)
        return None

    def joint_check(self, anchor, point, *, confirmation=(), independent_of_sources=()):
        return Check(self.revision, anchor, point, self._epoch, discriminating=False, confirmation=confirmation,
                     joint_hypothesis=True, independent_of_sources=independent_of_sources)

    def record(self, identity, check, rejected, *, failure_code=None):
        if self.plan() != check or check is None:
            raise ValueError("Intervention no longer matches the evidence and experiment grid.")
        kind = "intervention" if check.discriminating else "observation"
        self.observe(identity, Evidence(check.point, rejected, kind, failure_code))

    def forecast(self, point):
        if type(point) is not int or not 0 <= point < len(self._rows):
            return None
        survivors = self.survivors()
        return self._agreed(survivors, point)

    def forecast_new(self, point):
        if self._forecast_atoms is None or self._bounds.keys() != point.keys():
            return None
        for key, value in point.items():
            if type(value) is not int or (categorical(key) and value not in self._levels[key]):
                return None
            if key in self._presence_columns and point[self._presence_columns[key][0]] != 2:
                continue
            low, high = self._bounds[key]
            if not low <= value <= high:
                return None
        positive, negative = self._outcome_masks()
        if (not positive or not negative or positive & negative
                or not any(row.kind == "intervention" for row in self._events.values())):
            return None

        query = self._grid_mask+1
        full = self._grid_mask | query
        atoms = {0, full}
        for mask, condition in self._forecast_atoms:
            joint = mask | query if condition.holds(point) else mask
            atoms.update((joint, joint ^ full))
        for column, (field, levels) in enumerate(self._levels.items()):
            value = point[field]
            guard, presence_column = self._presence_columns.get(field, (None, None))
            if guard is not None and point[guard] != 2:
                continue
            if value not in levels:
                # The next observed threshold has the same grid mask and a true query bit.
                # A threshold equal to the query adds the false bit possible within the gap.
                mask = sum(1 << i for i, row in enumerate(self._rows)
                           if (presence_column is None or row[presence_column] == 2) and row[column] < value)
                atoms.update((mask, mask ^ full))
        # The extra bit prevents collapsing two expressions that only agree on the approved grid.
        candidates = atoms
        if self._forecast_compound:
            candidates = chain(atoms, (apply(first, second) for first, second in combinations(atoms, 2)
                                      for apply in CONNECTIVES.values()))
        if self._guarded_rules:
            candidates = chain(candidates, (mask | query if rule.holds(point) else mask
                                            for mask, rule in self._guarded_rules))
        agreed = None
        for mask in candidates:
            if mask & positive != positive or mask & negative:
                continue
            value = int(bool(mask & query))
            if agreed is not None and value != agreed:
                return None
            agreed = value
        return agreed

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
