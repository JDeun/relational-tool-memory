"""R6803. Grade the paired writes on fresh, time-aligned corruption paths."""

import numpy as np
import rtm_repair_centered_data as src
import rtm_repair_replica_score as replica
from rtm_repair_drift_score import edge as trajectory_edge
from rtm_repair_pivot_score import CONDITIONS, SHAPE
from rtm_repair_source_mass import DEST as MASS

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6803, "score")
SOURCES = (6441, 6596, 6798, 6799, 6800, 6801, 6802)


def targets(stream, dist, topic):
    """Use R6596 ticket priorities with the fresh R6798 undamaged IDs only."""
    ticket, clean, time = (stream[key] for key in ("ticket", "clean", "time"))
    mass, delta = dist["mass"], dist["delta"]
    if (
        ticket.shape != (2, 16, 720)
        or clean.shape != (*ticket.shape, 2)
        or time.shape != (2, 2, 16, 48)
        or topic.shape != (48,)
        or not np.isin(topic, (0, 1)).all()
        or mass.ndim != 2
        or mass.shape[0] != 2
        or delta.shape != mass.shape
        or any(a.dtype.kind not in "iu" for a in (ticket, clean, time))
        or ticket.min() < 0
        or ticket.max() >= 48
        or clean.min() < 0
        or clean.max() >= mass.shape[1]
        or time.min() < 0
        or time.max() >= 720
    ):
        raise ValueError("Unexpected stream, priorities or channel law")
    lookup = np.take_along_axis(ticket[None], time, axis=-1)
    np.testing.assert_array_equal(lookup, np.broadcast_to(np.arange(48), time.shape))
    full = trajectory_edge(dist, clean, topic[ticket])
    selected = np.take_along_axis(full[None], time, axis=-1)
    return np.moveaxis(selected, -1, 0)


def score(margin, edge):
    if (
        margin.shape != (2, 15, *SHAPE)
        or edge.shape != SHAPE
        or not all(a.dtype.kind == "f" and np.isfinite(a).all() for a in (margin, edge))
        or np.max(np.abs(edge)) > 1 + 1e-12
    ):
        raise ValueError("Missing centered actions or invalid utility")
    sign = np.sign(margin).astype(np.int8)
    np.testing.assert_array_equal(
        sign[:, src.ARMS.index("internal")], sign[:, src.ARMS.index("restored")]
    )
    # Sign zero assigns equal probability to both possible actions.
    path = 0.61375 + 0.21375 * (sign * edge).mean(2, dtype=np.float64)
    return {"edge": edge, "sign": sign, "path": path, "rate": path.mean(-1)}


def report():
    io.load(src.file(6802, "verify"), PINS[6802])
    frozen = [PINS[6800], PINS[6801]]
    margin = np.stack(
        [
            io.load(src.file(6800 + j, name), frozen[j])["margin"]
            for j, name in enumerate(src.MODELS)
        ]
    )
    history = io.load(src.file(6799, "data"), PINS[6799])["history"]
    if history.shape != (2, *SHAPE, 2, 2) or not np.isfinite(history).all():
        raise ValueError("Incomplete model-specific exposure histories")
    stream = io.load(src.file(6798, "stream"), PINS[6798])
    dist = io.load(MASS, PINS[6441])
    topic = io.load(replica.DEST, PINS[6596])["topic"]
    edge = targets(stream, dist, topic)
    return {
        "run": 6803,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "freeze": frozen,
        "models": src.MODELS,
        "arms": src.ARMS,
        "conditions": CONDITIONS,
        "layout": (
            "R6596 provides only the topic label per ticket. R6441 delta divided by mass "
            "gives signed utility from the fresh R6798 clean IDs, indexed by sampled time. "
            "Edge by ticket, condition, population and path. Sign prepends model and arm. "
            "Path averages expected recovery over 48 tickets. Rate also averages paths. "
            "Each model reuses its own set of paid observations across all arms."
        ),
    }, score(margin, edge)


if __name__ == "__main__":
    io.save(DEST, *report())
