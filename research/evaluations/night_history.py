"""Online failure estimates from completed test events.

The caller controls completion order, including ties within one day. Read
features before adding the outcome to be predicted. Reads advance the clock
but never create groups. Storage scales with distinct historical groups and
distinct (day, identity) pairs in the inclusive age 0..14 window.
"""

from collections import deque


def _keys(task, system, rel, fgstate):
    identity = (task, system, rel)
    return (
        None,  # global
        identity,
        identity,  # recent only
        (task, rel),
        (system, rel),
        task,
        (task, system, rel, fgstate),
    )


class History:
    """Seven expert tables storing [failures, count, latest completion day]."""

    def __init__(self):
        self._day = None
        self._tables = tuple({} for _ in range(7))
        self._days = deque()
        self._latest = {}

    def _advance(self, day):
        if day == self._day:
            return
        if self._day is not None and day < self._day:
            raise ValueError("History requires nondecreasing days")
        self._day = day
        recent = self._tables[2]
        while self._days and day - self._days[0][0] > 14:
            _, bucket = self._days.popleft()
            for identity, (failures, count) in bucket.items():
                cell = recent[identity]
                cell[0] -= failures
                cell[1] -= count
                # If anything remains, the latest day is still correct.
                if not cell[1]:
                    del recent[identity]

    def add(self, day, task, system, rel, fgstate, failed):
        """Record a completed event. Later calls on the same day can see it."""
        if failed not in (0, 1):
            raise ValueError("Expected a binary failure outcome")
        self._advance(day)
        bit = int(failed)
        keys = _keys(task, system, rel, fgstate)
        for table, key in zip(self._tables, keys):
            cell = table.setdefault(key, [0, 0, day])
            cell[0] += bit
            cell[1] += 1
            cell[2] = day
        identity = keys[1]
        self._latest[identity] = (fgstate, bit)
        if not self._days or self._days[-1][0] != day:
            self._days.append((day, {}))
        totals = self._days[-1][1].setdefault(identity, [0, 0])
        totals[0] += bit
        totals[1] += 1

    def features(self, day, task, system, rel, fgstate):
        """Return (failure probability, count, age in days) for each expert."""
        self._advance(day)
        failures, count, _ = self._tables[0].get(None, (0, 0, None))
        prior = (failures + 1) / (count + 2)
        result = []
        keys = _keys(task, system, rel, fgstate)
        for i, (table, key) in enumerate(zip(self._tables, keys)):
            cell = table.get(key)
            if cell is None:
                result.append((prior, 0, 365))
                continue
            failures, count, latest = cell
            p = prior if i == 0 else (failures + 10 * prior) / (count + 10)
            result.append((p, count, min(day - latest, 365)))
        return result

    def last(self, day, task, system, rel, fgstate):
        """Return the most recent outcome for the identity across states."""
        self._advance(day)
        event = self._latest.get((task, system, rel))
        return None if event is None else event[1]

    def status(self, day, task, system, rel, fgstate):
        """Compare the current state with that of the latest completed event."""
        self._advance(day)
        event = self._latest.get((task, system, rel))
        if event is None:
            return "new"
        return "same" if event[0] == fgstate else "changed"
