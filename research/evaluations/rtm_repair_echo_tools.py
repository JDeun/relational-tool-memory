"""In-memory interventions on a shared setting cache for two library calls."""

from itertools import permutations
from operator import index

import numpy as np
import rtm_repair_slotrepeat_tools as tools


def isolated(tool: int, sign: int, stage: int) -> tuple[str, str]:
    """Execute a supplied probe sign without reading or updating any cache."""
    try:
        sign = index(sign)
    except TypeError as exc:
        raise ValueError("Expected an integer probe sign") from exc
    if sign not in (-1, 1):
        raise ValueError("Expected a signed observation")
    return tools.call(tool, int(sign > 0), stage)


class Recorder:
    """Hold one observation fixed while changing only the cached A setting."""

    def __init__(self, a: int, b: int, stage: int, leak: bool, *, probe=isolated):
        if a == b or (leak and stage != 0):
            raise ValueError("A shared-cache read must agree with A on distinct tools")
        self.b = b
        self.stage = stage
        self.leak = leak
        self.b_sign = 1 if stage == 0 else -1
        # By sign symmetry the observed A setting is positive. Neither tool's
        # latent target is available here. Only the observed setting is cached.
        self.cached_a = 1
        self.probe = probe
        self.first = probe(a, self.cached_a, stage)

    def read_b(self) -> tuple[str, str]:
        sign = self.cached_a if self.leak else self.b_sign
        return self.probe(self.b, sign, self.stage)

    def trace(self) -> tuple[str, tuple[str, ...]]:
        original = self.read_b()
        repeat = self.read_b()
        previous = self.cached_a
        try:
            self.cached_a = -previous
            edited = self.read_b()
        finally:
            self.cached_a = previous
        restored = self.read_b()
        if original != repeat or original != restored or original[0] != edited[0]:
            raise ValueError("Replay, restoration or fixed probe input failed")
        return original[0], (original[1], repeat[1], edited[1], restored[1])


def fixtures() -> dict[str, np.ndarray]:
    """Replay 56 ordered pairs at archived agreement, archived and current conflict.

    The observed axes after pair and stage are independent/leaky recording,
    then original, repeat, intervention and restoration. Impossible leaks have
    empty outputs and change flag -1. Isolated axes are tool A/B then sign -/+.
    """
    pairs = list(permutations(range(8), 2))
    inputs, probes, traces = [], [], []
    changed = np.full((len(pairs), 3, 2), -1, dtype=np.int8)
    for i, (a, b) in enumerate(pairs):
        for stage in range(3):
            for tool in (a, b):
                x, minus = isolated(tool, -1, stage)
                y, plus = isolated(tool, 1, stage)
                if x != y or minus == plus:
                    raise ValueError("Non-identifying or inconsistent probe inputs")
                inputs.append(x)
                probes.append((minus, plus))
            for leak in (False, True):
                if leak and stage != 0:
                    traces.append(("",) * 4)
                    continue
                recorder = Recorder(a, b, stage, leak)
                text, trace = recorder.trace()
                if recorder.first != (inputs[-2], probes[-2][1]):
                    raise ValueError("Unexpected A input or response")
                if text != inputs[-1] or trace[0] != probes[-1][int(stage == 0)]:
                    raise ValueError("Unexpected B input or response")
                traces.append(trace)
                changed[i, stage, int(leak)] = trace[0] != trace[2]
    return {
        "pairs": np.asarray(pairs),
        "inputs": np.asarray(inputs).reshape(len(pairs), 3, 2),
        "isolated": np.asarray(probes).reshape(len(pairs), 3, 2, 2),
        "observed": np.asarray(traces).reshape(len(pairs), 3, 2, 4),
        "changed": changed,
    }
