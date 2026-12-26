"""R5617. Signed non-target probes and separately opened target executions."""

import argparse
import sqlite3
from contextlib import closing, contextmanager
from functools import cache, partial
from itertools import product
from random import Random
from typing import Literal

import rtm_effective_route_memory as routes
import rtm_grouped_memory_training as grouped
from pydantic import Field
from rtm_matched_route_revalidation import persistent_http_tool

from rtm_service.versioned_execution import ToolProtocolError

NAMESPACE = "rtm/5617/unknown-source-route-v1"
TOOLS = ("xml", "ini", "base32", "sqlite-foreign-key")
EPISODES = 2048
STRATA = tuple(product(range(4), ("openapi", "mcp"), (0, 1), (4, 16)))
_AUDITABLE = set()


class Request(routes.Request):
    episode: int = Field(ge=0, lt=EPISODES)
    profile: int = Field(ge=0, le=2)
    phase: Literal["inspection", "preview", "outcome"]
    path: int = Field(ge=-1, le=1)


API = {
    "openapi": "3.1.0",
    "info": {"title": "Bounded route intervention", "version": "1"},
    "paths": {
        routes.ROUTE: {
            "post": {
                "requestBody": {
                    "content": {
                        "application/json": {"schema": Request.model_json_schema()}
                    }
                }
            }
        }
    },
}


def design(i):
    if type(i) is not int or not 0 <= i < EPISODES:
        raise ToolProtocolError("Invalid episode.")
    return STRATA[i % len(STRATA)]


@cache
def _episode(namespace, i):
    tool, _, d, n = design(i)
    rng = Random(f"{namespace}/{i}")
    old = rng.randrange(2)
    switched = rng.random() < 0.25 * d
    inverted = rng.random() < 0.25
    policies = []
    for t in range(n + 1):
        reliable = old ^ (switched and t == n)
        target = rng.randrange(2)
        base = rng.randrange(2)
        first = target ^ (rng.random() >= 0.8)
        second = target ^ (rng.random() >= (0.9 if reliable else 0.5))
        # Each bit is a profile. The second lane complements the first, even
        # for a semantically inverted p2. Its forced comparison uses p1's lane.
        strict = (7 * base) ^ (4 if inverted and t == n else 0)
        policies.append(
            routes.Policy(
                panel="unknown",
                gate=0,
                parsers=(strict, strict ^ 7),
                published=0,
                overrides=target | (first << 1) | (second << 2),
                query=0,
                choices=(1, 2),
                tool=tool,
            )
        )
    return tuple(policies), inverted, switched


def hidden(i):
    """Return (semantic inversion, regime switch) only after target verification."""
    design(i)
    if (NAMESPACE, i) not in _AUDITABLE:
        raise ToolProtocolError("The signed target has not been verified.")
    return _episode(NAMESPACE, i)[1:]


def _native(tool, strict, malformed, sequence):
    if tool in (0, 1, 2):
        return grouped.native(tool, strict, malformed, sequence)
    if tool != 3:
        raise ToolProtocolError("Unknown operation.")
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "PRAGMA foreign_keys = ON" if strict else "PRAGMA foreign_keys = OFF"
        )
        if db.execute("PRAGMA foreign_keys").fetchone() != (int(strict),):
            raise ToolProtocolError("SQLite foreign key setting unavailable.")
        db.execute("CREATE TABLE parent(id INTEGER PRIMARY KEY)")
        db.execute("CREATE TABLE child(ref INTEGER REFERENCES parent(id))")
        db.execute("INSERT INTO parent VALUES (?)", (sequence,))
        try:
            db.execute("INSERT INTO child VALUES (?)", (sequence + int(malformed),))
        except sqlite3.IntegrityError as error:
            if error.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY:
                raise
            rejected = 1
        else:
            rejected = 0
        if db.execute("SELECT count(*) FROM child").fetchone() != (1 - rejected,):
            raise ToolProtocolError("Unexpected insert count.")
        return rejected


def _request(i, t, profile, phase, path, outcomes):
    _, _, _, n = design(i)
    if (
        type(t) is not int
        or not 0 <= t <= n
        or type(profile) is not int
        or type(path) is not int
        or type(outcomes) is not bool
    ):
        raise ToolProtocolError("Invalid time, profile, path or mode.")
    if outcomes:
        allowed = t == n and phase == "outcome" and profile == 0
    elif phase == "inspection":
        allowed = profile in ((0, 2) if t < n else (1, 2))
    else:
        allowed = t == n and profile == 2 and phase in ("preview", "restore")
    if not allowed or path not in ((0, 1) if phase == "preview" else (-1,)):
        raise ToolProtocolError("Operation outside the permitted observation stage.")
    code = {"inspection": profile, "preview": 3, "restore": 4, "outcome": 5}[phase]
    return {
        "episode": i,
        "sequence": 8 * t + code,
        "profile": profile,
        "phase": "inspection" if phase == "restore" else phase,
        "path": path,
    }


def provider(role, *, outcomes=False, **request):
    body = Request.model_validate(request)
    i = body.episode
    t, code = divmod(body.sequence, 8)
    phase = "restore" if code == 4 else body.phase
    canonical = _request(i, t, body.profile, phase, body.path, outcomes)
    if request != canonical or role != design(i)[1]:
        raise ToolProtocolError("Request sequence or transport mismatch.")
    policy = _episode(NAMESPACE, i)[0][t]
    if phase == "preview" and body.path != routes.resolve_route(policy, 1):
        raise ToolProtocolError("The intervention must follow the first witness.")
    return routes.provider(
        role,
        case_world=lambda _: policy,
        namespace=NAMESPACE,
        stable_input=True,
        parser_executor=_native,
        **request,
    )


def _verified(role, request, packet):
    row = routes.observe(role, request, packet, namespace=NAMESPACE)
    if request["phase"] == "outcome":
        _AUDITABLE.add((NAMESPACE, request["episode"]))
    return row


def replay(i, t, profile, phase="inspection", path=-1, *, outcomes=False):
    """Verify one captured observation against a local deterministic re-execution."""
    request = _request(i, t, profile, phase, path, outcomes)
    role = design(i)[1]
    return _verified(role, request, provider(role, outcomes=outcomes, **request))


def _reader(calls, outcomes):
    first, original, previewed = {}, {}, set()

    def fetch(i, t, profile, phase="inspection", path=-1):
        request = _request(i, t, profile, phase, path, outcomes)
        _, role, _, n = design(i)
        if phase == "preview" and (first.get(i) != path or i not in original):
            raise ToolProtocolError(
                "Inspect p1 and p2 first and use the signed p1 path."
            )
        if phase == "restore" and i not in previewed:
            raise ToolProtocolError("No intervention to restore.")
        row = _verified(role, request, calls[role](request))
        values = row["values"]
        if t == n and phase == "inspection":
            if profile == 1:
                first[i] = values["dispatch"]
            else:
                original[i] = values.copy()
        elif phase == "preview":
            previewed.add(i)
        elif phase == "restore" and values != original[i]:
            raise ToolProtocolError(
                "The original p2 route and response did not recover."
            )
        return row

    return fetch


@contextmanager
def tools(*, outcomes=False):
    """Open both local transports, with either observation or target access."""
    if type(outcomes) is not bool:
        raise ToolProtocolError("Invalid mode.")
    with (
        persistent_http_tool(
            publication=API,
            endpoint=routes.ROUTE,
            provider=partial(provider, "openapi", outcomes=outcomes),
        ) as http,
        grouped.mcp_tool(
            __file__, arguments=("--outcomes",) if outcomes else (), structured=True
        ) as mcp,
    ):
        yield _reader({"openapi": http, "mcp": mcp}, outcomes)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", action="store_true", required=True)
    parser.add_argument("--outcomes", action="store_true")
    args = parser.parse_args()
    grouped.stdio(
        partial(provider, "mcp", outcomes=args.outcomes),
        name="Signed route intervention",
        structured=True,
        payload_model=Request,
    )


if __name__ == "__main__":
    main()
