"""A read-only parser fixture with separately stored declared and executed paths."""

import sqlite3
from contextlib import closing
from hashlib import sha256
from itertools import combinations, product
from random import Random

from rtm_discovered_learned_memory import PROFILES, policy_source
from rtm_function_worlds import descriptor, native_result
from rtm_gated_discovered_memory import native_variant
from rtm_partial_source_transfer import partial_world
from rtm_sparse_policy_transfer import CELLS, TARGETS, table

from rtm_service.versioned_execution import recover_versioned, request_identity

START = 80000
INITIAL_VERSION = "route-1"


def dataset(start=START):
    paths = list(product((0, 1), repeat=2)) * 48
    Random("rtm/492/asymmetric-routing" if start == START else f"rtm/493/asymmetric-routing/{start}").shuffle(paths)
    return {start + i: pair for i, pair in enumerate(paths)}


def original(number):
    return partial_world("executed-route-492", number)


def opaque_store(number, key):
    return sha256(f"rtm/492/store/{number}/{key}".encode()).hexdigest()[:24]


def alternate(number):
    return number // 2 % 2 == 1


def stage_identity(number, axis):
    return sha256(f"rtm/493/provider/{int(alternate(number))}/stage/{axis}".encode()).hexdigest()[:16]


def install(db, worlds):
    db.execute("CREATE TABLE routing (world INTEGER, kind INTEGER, declared TEXT, executed TEXT, version TEXT, PRIMARY KEY (world, kind))")
    db.execute("""CREATE TABLE entries (world INTEGER, kind INTEGER, store TEXT, cell INTEGER, strict INTEGER, stages INTEGER,
                                       PRIMARY KEY (world, kind, store, cell))""")
    for number, links in worlds.items():
        rng = Random(f"rtm/492/executed-policy/{number}")
        nominal, _ = original(number)
        extent = rng.choices(range(4), weights=(16, 12, 3, 1))[0]
        axes = rng.choice(tuple(combinations(range(3), extent)))
        shared = opaque_store(number, "shared")
        for kind, bits in enumerate(nominal):
            local = opaque_store(number, f"local-{kind}")
            if kind in TARGETS:
                attached = links[kind - 2]
                declaration = attached if rng.random() < .8 else 1 - attached
                detached_policy = table(bits[0], tuple(rng.randrange(2) for _ in range(3)))
                stages = sum(1 << axis for axis in axes)
            else:
                attached = declaration = 1
                detached_policy = bits
                stages = 0
            db.execute("INSERT INTO routing VALUES (?, ?, ?, ?, ?)",
                       (number, kind, shared if declaration else local, shared if attached else local, INITIAL_VERSION))
            db.executemany("INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?)",
                           [(number, kind, key, cell, values[cell], mask) for key, values, mask in ((shared, bits, stages), (local, detached_policy, 0))
                            for cell in CELLS])
    db.commit()


def payload(world, kind, cell, malformed, marker):
    return {"world": world, "kind": kind, "profile": PROFILES[cell], "malformed": malformed, "marker": marker}


def attempt_id(identity, version):
    return sha256(f"rtm/492/receipt/{version}/{identity}".encode()).hexdigest()


def execute(db, arguments, *, stage_value=None, stage_details=False, apply_stage=None, validate=None, challenge=None):
    number, kind = arguments["world"], arguments["kind"]
    cell = PROFILES.index(arguments["profile"])
    malformed, marker = arguments["malformed"], arguments["marker"]
    strict, store, version, stages = db.execute("""SELECT e.strict, e.store, r.version, e.stages FROM routing AS r
                                          JOIN entries AS e ON e.world = r.world AND e.kind = r.kind AND e.store = r.executed
                                          WHERE r.world = ? AND r.kind = ? AND e.cell = ?""", (number, kind, cell)).fetchone()
    reached = (cell & 1, cell >> 1, int(cell == 3))
    start = 0
    if challenge is not None:
        start, strict = challenge["axis"], challenge["bit"]
        if (not stage_details or kind not in TARGETS or malformed or cell != 3 or start not in range(3)
                or strict not in (0, 1) or not stages & (1 << start) or not marker.startswith("trace-steps-challenge-")):
            raise ValueError("A stage challenge requires a benign, approved suffix diagnostic.")
    executed = []
    transitions = []
    for axis, active in enumerate(reached):
        if axis >= start and active and stages & (1 << axis):
            before = strict
            if apply_stage is not None:
                strict = apply_stage(axis, strict)
            else:
                strict = strict ^ 1 if stage_value is None else stage_value
            step = stage_identity(number, axis)
            executed.append(step)
            if stage_details:
                transitions.append([step, before, strict])
    if validate is not None:
        rejected = validate(arguments, strict)
    elif alternate(number):
        rejected = native_result(descriptor(kind, cell & 1, cell >> 1, malformed), bool(strict), marker, target=True)
    else:
        with closing(policy_source()) as profiles:
            rejected = native_variant(profiles, kind, PROFILES[cell], malformed, (strict,) * 4, ((0, 0),) * 4, marker)
    identity = request_identity(arguments, {})
    receipt = {"attempt": attempt_id(identity, version), "policy_version": version, "status": "completed", "outcome": int(rejected),
               "request_sha256": identity, "scope": f"fixture-{number}"}
    response = {"receipt": receipt}
    traced = kind in TARGETS and cell in (0, 3) and malformed == 0 and marker.startswith("trace-")
    if (kind < 2 and marker.startswith("initial-")) or traced:
        response["executed_store"] = store
    if traced and marker.startswith("trace-steps-"):
        response["executed_steps"] = sorted(executed)
        if stage_details:
            response["executed_transitions"] = transitions
    return response


def resolve(database, **arguments):
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as db:
        return execute(db, arguments)


def checked(response, arguments, version=INITIAL_VERSION):
    identity = request_identity(arguments, {})
    binding = {"payload": arguments, "context": {}, "schema_sha256": sha256(b"controlled-fixture-492").hexdigest()}
    receipt = recover_versioned(attempt_id(identity, version), version, lookup=lambda _: response["receipt"],
                                query=binding, evidence_scope=f"fixture-{arguments['world']}")
    assert receipt["status"] == "completed"
    store = response.get("executed_store")
    assert store is None or len(store) == 24
    return receipt["outcome"], store


def declared(db, number, kind):
    return db.execute("SELECT declared FROM routing WHERE world = ? AND kind = ?", (number, kind)).fetchone()[0]
