"""Identify the first routed endpoint using a separate in-memory reference pair."""

import numpy as np
import rtm_dispatch_codecs as codec

FAMILIES = codec.FAMILIES


def probe():
    """Record a one-bit wire comparison and independent rollback evidence.

    Routes put the receiver first, then the sender first. Version states are
    always in physical (sender, receiver) order. Only witness is an observation.
    """
    state = np.empty((4, 2, 3, 2), dtype=np.int8)
    witness = np.empty((4, 2), dtype=np.int8)
    wires = []
    for family, name in enumerate(FAMILIES):
        reference = codec.record(name, 31)
        phases = []
        for route, first_endpoint in enumerate((1, 0)):
            versions = [0, 0]
            initial = versions.copy()
            state[family, route, 0] = versions
            before = codec.encode(name, versions[0], reference)
            try:
                versions[first_endpoint] = 1
                state[family, route, 1] = versions
                after = codec.encode(name, versions[0], reference)
                witness[family, route] = int(after != before)
            finally:
                versions[:] = initial
            state[family, route, 2] = versions
            restored = codec.encode(name, versions[0], reference)
            if before != restored or versions != initial:
                raise ValueError("Reference rollback failed")
            phases.append([before.hex(), after.hex(), restored.hex()])
        if tuple(witness[family]) != (0, 1) or phases[0][0] != phases[1][0]:
            raise ValueError("Reference wires fail to identify the routed endpoint")
        wires.append(phases)
    return {"witness": witness, "wires": np.asarray(wires, dtype=str), "state": state}
