"""Eight live filename filters and four reports of changed case handling.

Only history, the next report and the budgeted check callback are observations.
The evaluator owns the world and can inspect the latent mode and actual matches.
"""

import random
from fnmatch import fnmatchcase

EXTS = ("csv", "log", "json", "md")
_FILES = tuple("verify." + ext.upper() for ext in EXTS)
_MODES = {
    "linked": ("noise", "local", "shared", "shared"),
    "noisy": ("noise", "noise", "local", "shared"),
}


def _valid_tool(tool):
    if type(tool) is not int or not 0 <= tool < 8:
        raise ValueError("expected a tool index from 0 to 7")


class _World:
    def __init__(self, seed, family):
        if family not in _MODES:
            raise ValueError("unknown family")
        gen = random.Random(seed)
        labels = list(EXTS) * 2
        gen.shuffle(labels)
        self._patterns = tuple("*." + ext for ext in labels)
        self._insensitive = [gen.randrange(2) for _ in labels]
        self._history = tuple(
            tuple(self.evaluate(i, "past." + ext) for ext in (*EXTS, own.upper()))
            for i, own in enumerate(labels)
        )
        # A policy's probes cannot affect the schedule or the reports.
        order = list(EXTS)
        gen.shuffle(order)
        self._events = []
        for ext in order:
            pair = tuple(i for i, name in enumerate(labels) if name == ext)
            anchor = gen.choice(pair)
            mode = gen.choice(_MODES[family])
            self._events.append((anchor, mode, pair))
        self._wave = 0
        self._checked = set()

    @property
    def mode(self):
        return self._events[self._wave - 1][1] if self._wave else None

    @property
    def used(self):
        return len(self._checked)

    def history(self):
        """Immutable initial results, including the matching upper-case suffix."""
        return self._history

    def next_alert(self):
        if self._wave == len(self._events):
            raise StopIteration("all four reports have been delivered")
        anchor, mode, pair = self._events[self._wave]
        self._wave += 1
        self._checked.clear()
        report = self._insensitive[anchor] ^ 1
        if mode == "local":
            self._insensitive[anchor] ^= 1
        elif mode == "shared":
            for tool in pair:
                self._insensitive[tool] ^= 1
        return anchor, report

    def evaluate(self, tool, filename):
        """Evaluator only: run the current filter without consuming a probe."""
        _valid_tool(tool)
        if not isinstance(filename, str):
            raise TypeError("expected a filename string")
        name = filename.lower() if self._insensitive[tool] else filename
        return int(fnmatchcase(name, self._patterns[tool]))

    def check(self, tool, filename):
        """One check per tool and at most two checked tools per report."""
        _valid_tool(tool)
        if not self._wave or self.used >= 2 or tool in self._checked:
            raise ValueError("unavailable probe")
        if not isinstance(filename, str) or filename not in _FILES:
            raise ValueError("unavailable filename")
        result = self.evaluate(tool, filename)
        self._checked.add(tool)
        return result


def new(seed: int, family: str):
    return _World(seed, family)
