"""Route the composition of local calendar days and elapsed time, merging equal returns."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from functools import lru_cache
from zoneinfo import ZoneInfo

import numpy as np
import rtm_repair_memodaydory_silverdunelark as v
from rtm_repair_memodaydory_silverdunelark import a, b, r

SEEDS = range(250301001, 250301005)
ARMS = ("memory", "direct", "order", "marginal", "old", "erase", "opposite")


@dataclass(frozen=True)
class Call:
    cell: int
    local: datetime
    seconds: int


def elapsed(t, h):
    return (t.astimezone(UTC) + timedelta(seconds=h)).astimezone(t.tzinfo)


def path(q, first):
    start = q.local
    next_time = elapsed(start, q.seconds) if first else start + a.DAY
    last = next_time + a.DAY if first else elapsed(next_time, q.seconds)
    return next_time, last


@lru_cache(maxsize=8192)
def pair(q):
    start = q.local
    before = a.unique(start)
    out = []
    for order in range(2):
        middle, final = path(q, order)
        a.unique(middle)
        actual = int(a.unique(final).timestamp())
        day_start = middle if order else start
        day_end = final if order else middle
        shift = int((day_start.utcoffset() - day_end.utcoffset()).total_seconds())
        expect = int(before.timestamp()) + 86400 + q.seconds + shift
        assert expect == actual
        out.append(expect)
    return tuple(out)


class Clock:
    @staticmethod
    def make(rng, cell, probe, years, zones):
        name = zones[int(rng.integers(len(zones)))]
        dates = a.windows(name, int(rng.integers(*years)))[1]
        day = dates[int(rng.integers(len(dates)))]
        tie = not probe and int(rng.integers(4)) == 0
        day += timedelta(days=int(rng.integers(2)) if not tie else 0)
        local = datetime(
            day.year, day.month, day.day, 12 if tie else 0, tzinfo=ZoneInfo(name)
        )
        q = Call(cell, local, 21600 if probe else 43200)
        assert (pair(q)[0] == pair(q)[1]) == tie
        return q

    @staticmethod
    def run(q, first):
        return int(path(q, first)[1].astimezone(UTC).timestamp())

    @classmethod
    def observe(cls, bits, rng, years):
        calls = [cls.make(rng, j, True, years, a.TRAIN) for j in range(6)]
        return tuple((q, cls.run(q, t)) for q, t in zip(calls, bits, strict=True))


def decode(q, reply):
    x, y = pair(q)
    assert x != y and reply in (x, y)
    return int(reply == y)


def recover(history):
    assert [q.cell for q, _ in history] == list(range(6))
    return np.array([decode(q, reply) for q, reply in history])


def train(seed, codec=Clock):
    rw, r0, r1 = [a.stream(seed, 1, k) for k in range(3)]
    links = a.wiring(seed)[0]
    counts = np.ones((2, 64), int)
    for i in range(256):
        x, y = a.draw(rw, i % 2, links)
        first = recover(codec.observe(x, r0, (2012, 2014)))
        last = recover(codec.observe(y, r1, (2014, 2016)))
        counts[i % 2, int((first ^ last) @ (1 << np.arange(6)))] += 1
    assert np.all(counts.sum(1) == 192)
    return counts


def mapping(board):
    active = [pair(q)[0] != pair(q)[1] for q in board.final]
    keep = 2 * active[0] + active[1]
    return np.arange(4) & keep


def render(board, code):
    return tuple(pair(q)[int(code) >> (1 - j) & 1] for j, q in enumerate(board.final))


def choose_code(score):
    return int(np.argmax(score))


def projected(law, obs, board, old):
    joint = b.kernel(law, obs)
    labels = [a.BITS[:, q.cell] ^ old[q.cell] for q in board.final]
    codes = mapping(board)[2 * labels[0] + labels[1]]
    tables = []
    for q in board.options:
        group = 4 * a.BITS[:, q.cell] + codes
        tables.append(joint @ np.eye(8, dtype=int)[group])
    return np.stack(tables).reshape(3, 20, 2, 4)


def merge(raw, codes):
    merged = np.zeros_like(raw)
    for j, t in enumerate(codes):
        merged[..., t] += raw[..., j]
    return merged


def check(book, table, mat, board):
    w = book.direct()
    j = v.decide(w, table)
    code = choose_code(b.contract(w, mat))
    return j, tuple(
        int(path(q, code >> (1 - i) & 1)[1].timestamp())
        for i, q in enumerate(board.final)
    )


def request(f, board, scout, service):
    old = recover(board.history)
    z = scout.cell
    first = service.first("query", True)
    obs = z, decode(scout, first) ^ int(old[z])
    table = projected(f.law, obs, board, old)
    i = v.decide(f.w, table)
    q = board.options[i]
    bit = decode(q, service.second("query", i)) ^ int(old[q.cell])
    event = obs, (q.cell, bit)
    return old, event, i, table


def step(f, board, scout, s):
    old, event, i, table = request(f, board, scout, s)
    raw = b.expand(f.law, board, event[0], old)
    codes = mapping(board)
    alt = merge(raw, codes)
    np.testing.assert_array_equal(table, alt)
    bit = event[1][1]
    mat = table[i, :, bit]
    prior = b.contract(f.w, raw[i, :, bit])
    scores = b.contract(f.w, mat)
    pred = render(board, choose_code(scores))
    index, answer = check(f, alt, alt[i, :, bit], board)
    assert (i, pred) == (index, answer)
    marginal = scores.reshape(2, 2)
    single = int(2 * marginal.sum(1).argmax() + marginal.sum(0).argmax())
    old_code = sum(int(old[q.cell]) << (1 - j) for j, q in enumerate(board.final))
    outputs = {
        "memory": pred,
        "direct": answer,
        "order": render(board, choose_code(prior)),
        "marginal": render(board, single),
        "old": render(board, old_code),
        "erase": render(board, 0),
        "opposite": render(board, 3 - old_code),
    }
    ties = int(sum(pair(q)[0] == pair(q)[1] for q in board.final))
    if not ties:
        assert pred == outputs["order"]
    if ties == 2:
        assert len(set(outputs.values())) == 1
    test = len(f.events) in (6, 12, 18)

    def read(state):
        return check(state, alt, alt[i, :, bit], board)

    changed = f.audit(len(f.events) // 2, read) if test else 0
    f.observe(event)
    assert f.rows[-1] == mat.sum(1).tolist()
    return (
        outputs,
        {n: i for n in ARMS},
        {
            "revision": int(test),
            "restored": changed,
            "ties": ties,
            "half": int(any(abs(pair(q)[0] - pair(q)[1]) == 1800 for q in board.final)),
        },
    )


def validate(seed, k, counts):
    f = v.init(counts[k % 2])
    pending = []
    for board, _, scout, s in v.release(seed, 4, k, Clock):
        pending.append((s, *step(f, board, scout, s)))
    rows = [(s.grade(out), choice, out, diag) for s, out, choice, diag in pending]
    summary = r.summarize(rows, ARMS, r.split(seed, 4, k))
    summary["ties"] = []
    for t in range(3):
        sub = [row for row in rows if row[-1]["ties"] == t]
        summary["ties"].append(a.summary(sub, ARMS) if sub else None)
    return summary


def batch(seed):
    counts = train(seed)
    return [validate(seed, k, counts) for k in range(8)]


def study(seeds):
    return {"version": a.version(), "batches": [batch(seed) for seed in seeds]}


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
