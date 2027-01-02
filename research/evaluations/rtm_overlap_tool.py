"""Binary observations from two array receivers sharing a writable source."""

import json
import os
from itertools import product


def _arrays(backend, state):
    if backend == "B":
        import torch

        source = torch.zeros((10, 3), dtype=torch.int64, device="cpu").select(1, 1)
        receivers = tuple(
            source.narrow(0, s, 4)
            if s < 7
            else torch.index_select(source, 0, torch.arange(2, 6, device="cpu"))
            for s in state
        )
    else:
        import numpy as np

        source = (
            np.zeros(10, dtype=np.int64)
            if backend == "train"
            else np.zeros((10, 3), dtype=np.int64).T[1]
        )
        receivers = tuple(
            source[s : s + 4]
            if s < 7
            else source[2:6].copy()
            if backend == "train"
            else source[[2, 3, 4, 5]]
            for s in state
        )
    return source, receivers


class Session:
    """A fresh pair of receivers. The target observation closes the session."""

    __slots__ = ("__finished", "__limit", "__receivers", "__seen", "__source")

    def __init__(self, backend: str, state: tuple[int, int], limit: int = 2):
        if type(backend) is not str or backend not in ("train", "A", "B"):
            raise ValueError("unknown backend")
        if (
            type(state) is not tuple
            or len(state) != 2
            or any(type(s) is not int or not 0 <= s < 8 for s in state)
        ):
            raise ValueError("expected two receiver states in 0..7")
        if type(limit) is not int or limit < 0:
            raise ValueError("expected a nonnegative diagnostic limit")
        self.__source, self.__receivers = _arrays(backend, state)
        self.__limit = limit
        self.__seen = set()
        self.__finished = False

    def probe(self, action: int) -> int:
        if self.__finished:
            raise RuntimeError("session closed")
        if type(action) is not int or not 0 <= action < 14:
            raise ValueError("expected an action in 0..13")
        if action in self.__seen:
            raise ValueError("repeated action")
        if len(self.__seen) >= self.__limit:
            raise RuntimeError("diagnostic limit reached")
        self.__seen.add(action)
        receiver, start = divmod(action, 7)
        # Test alignment at the second cell for start 4 to reserve source[4].
        j = 1 if start == 4 else 0
        index = start + j
        self.__source[index] = 1
        try:
            return int(self.__receivers[receiver][j] == 1)
        finally:
            self.__source[index] = 0

    def targets(self) -> list[int]:
        if self.__finished:
            raise RuntimeError("session closed")
        self.__finished = True
        self.__source[4] = 1
        try:
            return [int((receiver == 1).any()) for receiver in self.__receivers]
        finally:
            self.__source[4] = 0


def catalog(backend: str) -> list[dict[str, list[int]]]:
    """Enumerate prior observations in lexicographic receiver order."""
    records = []
    for state in product(range(8), repeat=2):
        session = Session(backend, state, limit=14)
        hits = [session.probe(action) for action in range(14)]
        records.append({"hits": hits, "labels": session.targets()})
    return records


if __name__ == "__main__":
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "NUMEXPR_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    print(
        json.dumps(
            {backend: catalog(backend) for backend in ("train", "A", "B")},
            sort_keys=True,
            separators=(",", ":"),
        )
    )
