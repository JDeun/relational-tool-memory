"""R1758–59. How often must the state-specific choice be revised?"""

import json

import numpy as np
import rtm_trust_cause_source_states as states
import torch

reader, early, prev = states.reader, states.early, states.prev
LOCK = "2485cc3385f58c42e7b7cca33ed67f4bc0cd9f32043580d2cc982cc2b2ad4469"


def segments(sets, index, idx, actions):
    for t in range(-1, 8):
        row, j = np.nonzero(index[idx] == t)
        if not len(j):
            continue
        count = 2 ** (t + 1)
        i = idx[row]
        mass = early.MASS.reshape(count, -1).sum(1)
        current = [states.received(v, i, j, t) for v in sets]
        if t >= 0:
            take = ((actions[idx] >> t) & 1).reshape(len(idx), count, -1)
            assert (take == take[:, :, :1]).all()
            current = [
                np.where(take[row, :, :1, None], v[1][0, i, j][:, None], s)
                for s, v in zip(current, sets, strict=True)
            ]
        p, n = states.recombine(*current)
        assert n == 0
        yield row, j, mass, p


def reduce_segment(row, mass, cost):
    assert (np.diff(row) >= 0).all()
    start = np.flatnonzero(np.r_[True, row[1:] != row[:-1]])
    grouping = np.add.reduceat(cost, start, axis=0)

    def expected(a):
        return np.einsum("ijk,j->ik", a, mass)

    def informed(a):
        return a.min(-1) @ mass

    return (
        row[start],
        expected(grouping),
        np.array(
            [
                expected(grouping).min(-1).sum(),
                expected(cost).min(-1).sum(),
                informed(grouping).sum(),
                informed(cost).sum(),
            ]
        ),
    )


def panel(sets, index, idx, actions, y, reference):
    total = np.zeros((len(idx), 16))
    loss = np.zeros(4)
    seen = np.zeros((len(idx), 64), int)
    for row, j, mass, p in segments(sets, index, idx, actions):
        seen[row, j] += 1
        cost = (p - y[idx[row], j, None, None]) ** 2
        ids, sums, values = reduce_segment(row, mass, cost)
        total[ids] += sums
        loss += values
    assert (seen == 1).all()
    n = seen.size
    np.testing.assert_allclose(
        total.sum(0) / n, reference["brier"]["internal"], rtol=0, atol=1e-12
    )
    direct = reference["brier"]["direct"]
    base = min(direct)
    seq = base - np.r_[total.min(-1).sum(), loss] / n
    for order in ([0, 1, 2, 4], [1, 3, 4]):
        assert (np.diff(seq[order]) >= -1e-12).all()
    for pos, name in ((2, "request"), (4, "path")):
        target = (
            reference["oracleVsStrongerEndpoint"][name]
            + base
            - min(direct[0], direct[-1])
        )
        assert abs(seq[pos] - target) < 1e-12
    return {
        "directBrier": base,
        "gain": dict(
            zip(
                ("history", "segment", "request", "segmentPath", "requestPath"),
                seq.tolist(),
                strict=True,
            )
        ),
    }


def inputs():
    ref = reader.root / "rtm-autoresearch-1756-states.json"
    assert reader.sha(ref) == LOCK
    data, y, valid, groups = prev.repair.load()
    assert reader.sha(prev.source.PATH) == states.limit.SOURCE
    with np.load(prev.source.PATH, allow_pickle=False) as f:
        assert tuple(f["names"]) == ("latest", "all")
        sets = ((data[2], data[4]), (f["weight"][1], f["joint"][1]))
    return sets, data[1], y, valid, groups, json.loads(ref.read_bytes())["panels"]


def report():
    sets, index, y, valid, groups, ref = inputs()
    out = {}
    for b, _, arms in groups:
        out[b] = {}
        for name, start in (("usual", 0), ("shifted", 128)):
            idx = np.flatnonzero(valid[start : start + 128]) + start
            assert len(idx) == 64
            out[b][name] = panel(
                sets, index, idx, arms["internal"], y, ref[str(b)][name]
            )
    return {
        "runs": [1758, 1759],
        "knownTargets": True,
        "newTargets": 0,
        "reference": LOCK,
        "panels": out,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, indent=2, allow_nan=False))
