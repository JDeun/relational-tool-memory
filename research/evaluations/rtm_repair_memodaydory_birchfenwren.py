"""Local clock services. Only selected probes are executed before both final answers."""

import hashlib
import json
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from functools import lru_cache
from pathlib import Path
from zoneinfo import TZPATH, ZoneInfo

import numpy as np

SEEDS = range(248101001, 248101005)
TRAIN = ("America/New_York", "Europe/Berlin", "Australia/Sydney")
TEST = (
    "America/Los_Angeles",
    "Europe/Dublin",
    "Australia/Lord_Howe",
    "Pacific/Auckland",
    "America/St_Johns",
)
BITS = ((np.arange(64)[:, None] >> np.arange(6)) & 1).astype(int)
DAY = timedelta(days=1)
UTC_DAY = 86400
N = 24
ARMS = ("memory", "direct", "output", "entropy", "old", "lookup", "erase", "opposite")


def version():
    def path(name):
        return next(Path(s) / name for s in TZPATH if (Path(s) / name).is_file())

    def sha(name):
        return hashlib.sha256(path(name).read_bytes()).hexdigest()

    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "tz": path("+VERSION").read_text().strip(),
        "files": {z: sha(z) for z in TRAIN + TEST},
    }


def stream(seed, stage, purpose):
    return np.random.default_rng(
        np.random.SeedSequence(seed, spawn_key=(stage, purpose))
    )


def noon(day, zone):
    return datetime(day.year, day.month, day.day, 12, tzinfo=zone)


def unique(local):
    naive = local.replace(tzinfo=None)
    instants = set()
    for fold in (0, 1):
        stamp = local.replace(fold=fold).astimezone(UTC)
        if stamp.astimezone(local.tzinfo).replace(tzinfo=None) == naive:
            instants.add(stamp)
    assert len(instants) == 1
    return instants.pop()


@lru_cache(maxsize=256)
def windows(name, year):
    zone = ZoneInfo(name)
    day = date(year, 1, 1)
    bank = ([], [])
    while day.year == year:
        left = noon(day, zone)
        right = noon(day + DAY, zone)
        bank[int(left.utcoffset() != right.utcoffset())].append(day)
        day += DAY
    assert len(bank[1]) >= 2
    return bank


@dataclass(frozen=True)
class Request:
    cell: int
    zone: str
    wire: str


def make(rng, cell, informative, years, zones):
    name = zones[int(rng.integers(len(zones)))]
    year = int(rng.integers(*years))
    bank = windows(name, year)[int(informative)]
    local = noon(bank[int(rng.integers(len(bank)))], ZoneInfo(name))
    wire = local.strftime("%Y%m%dT%H%M") if cell % 2 else local.isoformat()
    return Request(int(cell), name, wire)


@lru_cache(maxsize=8192)
def parse(q):
    zone = ZoneInfo(q.zone)
    if q.cell % 2:
        t = datetime.strptime(q.wire, "%Y%m%dT%H%M").replace(tzinfo=zone)
    else:
        t = datetime.fromisoformat(q.wire).astimezone(zone)
        assert t.isoformat() == q.wire
    assert 0 <= q.cell < 6 and t.hour == 12
    return t


@lru_cache(maxsize=8192)
def delta(q):
    start = parse(q)
    end = noon(start.date() + DAY, start.tzinfo)
    assert (unique(end) - unique(start)).total_seconds() == UTC_DAY + (
        start.utcoffset() - end.utcoffset()
    ).total_seconds()
    return int((start.utcoffset() - end.utcoffset()).total_seconds())


def run(q, wall):
    # The actual local tool only receives its own selected operation.
    t = parse(q)
    if wall:
        return int((t + DAY).astimezone(UTC).timestamp())
    return int((t.astimezone(UTC) + DAY).timestamp())


def render(q, wall):
    t = parse(q)
    if wall:
        return int(unique(noon(t.date() + DAY, t.tzinfo)).timestamp())
    return int(t.timestamp()) + UTC_DAY


def decode(q, answer):
    offset = answer - int(parse(q).timestamp()) - UTC_DAY
    change = delta(q)
    if not change:
        assert not offset
        return -1
    assert offset in (0, change)
    return int(offset == change)


def wiring(seed):
    order = stream(seed, 0, 0).permutation(6)
    return (order, order[[0, 1, 3, 2, 4, 5]])


def draw(rng, flag, links):
    old = rng.integers(2, size=6)
    # Public version is a risk indicator. Neither transition nor group is public.
    u = float(rng.random())
    stable, all_switch, group = (0.10, 0.20, 0.85) if flag else (0.75, 0.80, 0.95)
    diff = np.zeros(6, int)
    if u >= group:
        diff[int(rng.integers(6))] = 1
    elif u >= all_switch:
        diff[links.reshape(2, 3)[int(rng.integers(2))]] = 1
    elif u >= stable:
        diff[:] = 1
    return old, old ^ diff


def observe(keys, rng, years):
    records = []
    for cell in range(6):
        q = make(rng, cell, True, years, TRAIN)
        records.append((q, run(q, keys[cell])))
    return tuple(records)


def recover(records):
    values = np.array([decode(q, y) for q, y in records])
    assert np.all(values >= 0) and [q.cell for q, _ in records] == list(range(6))
    return values


def train(seed):
    rw, r0, r1 = [stream(seed, 1, j) for j in range(3)]
    links = wiring(seed)[0]
    counts = np.ones((2, 64), int)
    for i in range(256):
        a0, a1 = draw(rw, i % 2, links)
        old = recover(observe(a0, r0, (2012, 2014)))
        new = recover(observe(a1, r1, (2014, 2016)))
        counts[i % 2, int((old ^ new) @ (1 << np.arange(6)))] += 1
    assert np.all(counts.sum(1) == 192)
    return counts


@dataclass(frozen=True)
class Board:
    flag: int
    history: tuple
    options: tuple
    final: tuple


def suite(seed, k, n=N, base=10):
    # Only the enclosing environment sees the assignment. No target responses are materialized.
    rw, r0, rx, rp, ry = [stream(seed, base + k, j) for j in range(5)]
    links = wiring(seed)[k // 4]
    flag = k % 2
    for _ in range(n):
        old, actual = draw(rw, flag, links)
        history = observe(old, r0, (2016, 2018))
        x, y, *rest = rx.permutation(6).tolist()
        probes = tuple(
            make(rp, c, i > 0, (2018, 2020), TRAIN) for i, c in enumerate(rest)
        )
        assert len({x, y, *rest}) == 6
        normal = int(rx.integers(2)) if k // 2 % 2 else -1
        final = tuple(
            make(ry, c, i != normal, (2020, 2026), TEST) for i, c in enumerate((x, y))
        )
        yield Board(flag, history, probes, final), Service(actual, probes, final)


class Service:
    def __init__(self, rule, options, final):
        self._rule = rule
        self.options = options
        self.final = final
        self.receipts = {}
        self.done = False

    def ask(self, arm, index):
        assert not self.done and arm not in self.receipts
        q = self.options[index]
        value = run(q, self._rule[q.cell])
        self.receipts[arm] = (index, value)
        return value

    def grade(self, answers):
        assert not self.done and answers.keys() == self.receipts.keys()
        assert all(len(pair) == 2 for pair in answers.values())
        self.done = True
        target = tuple(run(q, self._rule[q.cell]) for q in self.final)
        return {
            key: [int(a == b) for a, b in zip(v, target, strict=True)]
            for key, v in answers.items()
        }


def codes(board, old):
    i, j = board.final
    x = (BITS[:, i.cell] ^ old[i.cell]) if delta(i) else np.zeros(64, int)
    y = (BITS[:, j.cell] ^ old[j.cell]) if delta(j) else np.zeros(64, int)
    return 2 * x + y


def answers(board, idx):
    return tuple(
        render(q, (int(idx) >> (1 - i)) & 1) for i, q in enumerate(board.final)
    )


def actual(board, old, q, receipt):
    bit = decode(q, receipt)
    return -1 if bit < 0 else bit ^ old[q.cell]


def branches(board, old, mass):
    code = codes(board, old)
    # Hidden state indexed by observed change and the two downstream operation bits.
    table = np.zeros((4, 2, 4), int)
    for i, q in enumerate(board.options):
        response = BITS[:, q.cell] * int(delta(q) != 0)
        np.add.at(table[i], (response, code), mass)
    return table


def reconstruct(board, old, mass):
    out = np.zeros((4, 2, 4), int)
    targets = [(q.cell, bool(delta(q))) for q in board.final]
    probes = [(q.cell, bool(delta(q))) for q in board.options]
    for index, w in enumerate(mass):
        x, y = [
            int(((index >> cell) ^ old[cell]) & 1) if active else 0
            for cell, active in targets
        ]
        for i, (cell, active) in enumerate(probes):
            out[i, (index >> cell) & int(active), x * 2 + y] += w
    return out


def choose(tab, objective="joint"):
    if objective == "entropy":
        score = tab.sum(-1).min(1)
    elif objective == "first":
        score = tab.sum(-1).min(1) > 0
    else:
        score = tab.max(-1).sum(1)
    return int(score.argmax())


def after(tab, index, obs):
    live = tab[index, max(0, obs)]
    assert live.sum() > 0
    return int(live.argmax())


def state(board, old, mass, selection, receipt):
    tab = branches(board, old, mass)
    actual_bit = actual(board, old, board.options[selection], receipt)
    return tab, after(tab, selection, actual_bit), choose(tab)


def select_code(board, bits, invert=False):
    return sum(
        (int(bits[q.cell]) ^ int(invert)) << (1 - i)
        for i, q in enumerate(board.final)
        if delta(q)
    )


def revision(board, old, mass, i, receipt):
    # A flipped bit is a damaged local interpretation. The original public receipt is immutable.
    rescued = old.copy()
    q = board.options[i]
    outputs = []
    for damaged in (True, False, True, False):
        rescued[q.cell] = old[q.cell] ^ int(damaged)
        tab, code, choice = state(board, rescued, mass, i, receipt)
        ref = reconstruct(board, rescued, mass)
        bit = actual(board, rescued, q, receipt)
        np.testing.assert_array_equal(tab, ref)
        assert (choice, code) == (choose(ref), after(ref, i, bit))
        outputs.append((tab.tobytes(), bit, choice, code, answers(board, code)))
    assert outputs[:2] == outputs[2:]
    return int(outputs[0][-1] != outputs[1][-1]), outputs[-1][-1]


def trial(board, service, counts):
    old = recover(board.history)
    mass = counts[board.flag]
    tab = branches(board, old, mass)
    direct = reconstruct(board, old, mass)
    np.testing.assert_array_equal(tab, direct)
    best = choose(tab)
    queries = {arm: best for arm in ARMS}
    queries.update(
        direct=choose(direct),
        output=choose(tab, "first"),
        entropy=choose(tab, "entropy"),
    )
    outputs = {}
    for arm, i in queries.items():
        receipt = service.ask(arm, i)
        bit = actual(board, old, board.options[i], receipt)
        code = after(direct if arm == "direct" else tab, i, bit)
        if arm == "old":
            code = select_code(board, old)
        if arm == "erase":
            code = 0
        if arm == "opposite":
            code = select_code(board, old, True)
        if arm == "lookup":
            change = (mass @ BITS > mass.sum() / 2).astype(int)
            code = select_code(board, old ^ change)
        if arm == "direct":
            outputs[arm] = tuple(
                int(parse(q).timestamp()) + UTC_DAY + delta(q) * ((code >> (1 - j)) & 1)
                for j, q in enumerate(board.final)
            )
        else:
            outputs[arm] = answers(board, code)
    assert outputs["direct"] == outputs["memory"] and queries["direct"] == best
    restored, answer = revision(board, old, mass, best, service.receipts["memory"][1])
    assert answer == outputs["memory"]
    truth = service.grade(outputs)
    return truth, queries, outputs, {"revision": 1, "restored": restored}


def summary(records, arms):
    scores = {}
    n = len(records)
    for name in arms:
        hit = np.asarray([r[0][name] for r in records], int)
        correct = np.column_stack([hit, hit.prod(1)]).astype(bool)
        moves = sum(r[1][arms[0]] != r[1][name] for r in records)
        answers_changed = sum(r[2][arms[0]] != r[2][name] for r in records)
        if name == arms[0]:
            ref = correct
        scores[name] = [
            int(x)
            for x in (
                *correct.sum(0),
                moves,
                answers_changed,
                *(ref & ~correct).sum(0),
                *(~ref & correct).sum(0),
            )
        ]
    assert scores[arms[0]] == scores["direct"]
    return {
        "n": n,
        "scores": scores,
        "diag": {k: sum(int(r[3][k]) for r in records) for k in records[0][3]},
    }


def batch(seed):
    counts = train(seed)
    return [
        summary([trial(b, s, counts) for b, s in suite(seed, k)], ARMS)
        for k in range(8)
    ]


def example():
    data = np.array([[int(i) for i in t] for t in ("000", "001", "011", "101", "110")])
    freq = np.array([5, 3, 1, 2, 1])
    counts = np.zeros((3, 2, 4), int)
    for j in range(3):
        np.add.at(counts[j], (data[:, j], 2 * data[:, 0] + data[:, 1]), freq)
    return [counts.max(2).sum(1).tolist(), choose(counts, "entropy")]


def study(seeds):
    return {
        "version": version(),
        "example": example(),
        "batches": [batch(seed) for seed in seeds],
    }


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
