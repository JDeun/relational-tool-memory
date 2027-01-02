"""A directed delivery corridor with temporary, request-local diversions.

Bit i represents the availability of the direct leg i -> i+1. Each diversion
passes through its own relay, leaving even a parallel direct leg unchanged.
The public table lists hypothetical responses, never an episode's live state.
"""

from functools import lru_cache
from operator import index
from typing import NamedTuple

import networkx as nx
import numpy as np


class Request(NamedTuple):
    start: int
    end: int
    bypasses: tuple[tuple[int, int], ...] = ()


def _cases():
    # IDs 0..5 test individual legs. IDs 6..19 require a whole subroute.
    for width in range(1, 6):
        for start in range(7 - width):
            yield Request(start, start + width)

    # IDs 20..29 bypass a single interior link.
    for width in (3, 4):
        for start in range(7 - width):
            for leg in range(start + 1, start + width - 1):
                yield Request(start, start + width, ((leg, leg + 1),))

    # IDs 30..41 cross two forward bypasses on a three-leg subroute.
    # A parcel must use either the left or the right leg of this triple.
    for width, offsets in ((3, (0,)), (4, (0, 1)), (5, (1,))):
        for start in range(7 - width):
            for offset in offsets:
                left = start + offset
                yield Request(
                    start, start + width, ((left, left + 2), (left + 1, left + 3))
                )


CASES = tuple(_cases())
INTERVENTIONS = tuple(i for i, case in enumerate(CASES) if case.bypasses)


def reach(state: int, request: int) -> int:
    """Apply only this request's interventions, then query the resulting DAG."""
    state, request = index(state), index(request)
    if not 0 <= state < 64 or not 0 <= request < len(CASES):
        raise ValueError("Invalid link state or request index")
    case = CASES[request]
    graph = nx.DiGraph()
    graph.add_nodes_from(range(7))
    graph.add_edges_from((i, i + 1) for i in range(6) if state & (1 << i))
    for relay, (start, end) in enumerate(case.bypasses, start=7):
        graph.add_edge(start, relay)
        graph.add_edge(relay, end)
    return int(nx.has_path(graph, case.start, case.end))


@lru_cache(maxsize=1)
def table() -> np.ndarray:
    """Read-only uint8 table indexed by request and candidate state."""
    data = bytes(reach(s, q) for q in range(len(CASES)) for s in range(64))
    return np.frombuffer(data, dtype=np.uint8).reshape(len(CASES), 64)
