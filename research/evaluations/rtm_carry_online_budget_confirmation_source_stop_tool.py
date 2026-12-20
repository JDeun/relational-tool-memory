"""R5694–95. Local parser histories, paid probes and separate outcome access."""

import argparse
from contextlib import contextmanager
from functools import partial
from itertools import product
from random import Random
from typing import Literal

import rtm_carry_online_budget_confirmation_source_tool as source_tool
import rtm_grouped_memory_training as grouped
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from rtm_matched_route_revalidation import persistent_http_tool

from rtm_service.versioned_execution import ToolProtocolError

EPISODES = 640
SIZES = (9, 11, 12)
PRICES = (0.03, 0.16)
RATES = (0.12, 0.36, 0.64, 0.88)
LENGTH = (1, 4, 16, 64)
TOOLS = source_tool.TOOLS
STRATA = tuple(product(range(4), ("openapi", "mcp"), LENGTH))
ACTIONS = ("history", "verify", "reports", "probe", "targets")
NAMESPACE = "rtm/stop/5694"
ROUTE = "/v1/stop"


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    episode: int = Field(ge=0, lt=EPISODES)
    action: Literal["history", "verify", "reports", "probe", "targets"]
    index: int = Field(ge=0, lt=max(LENGTH))


API = {
    "openapi": "3.1.0",
    "info": {"title": "Sequential parser verification", "version": "1"},
    "paths": {
        ROUTE: {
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


def _settings(i):
    """Provider-side environment assignment, also available for post-score audits."""
    design(i)
    ordinal, s = divmod(i, len(STRATA))
    settings = list(product(RATES, (False, False, False, False, True)))
    Random(f"{NAMESPACE}/settings/{s}").shuffle(settings)
    return settings[ordinal]


def _check(i, action, index, outcomes):
    kind, role, length = design(i)
    if (
        type(outcomes) is not bool
        or type(action) is not str
        or action not in ACTIONS
        or (action == "targets") != outcomes
        or type(index) is not int
        or not 0 <= index < {"verify": 8, "probe": length}.get(action, 1)
    ):
        raise ToolProtocolError("Invalid action, index or stage.")
    return kind, role, length


def _stream(action, i, j):
    return Random(f"{NAMESPACE}/{action}/{i}/{j}")


def _query(i, j):
    """Sample observables and a latent relation without forming the target."""
    rng = _stream("query", i, j)
    n = rng.choice(SIZES)
    price, c0, relation = (rng.randrange(2) for _ in range(3))
    return rng, n, price, c0, relation


def _native(kind, value, sequence):
    bit = source_tool._native(kind, bool(value), True, sequence)
    if type(bit) is not int or bit not in (0, 1):
        raise ToolProtocolError("Native rejection must be a bit.")
    return bit


def provider(role, *, outcomes=False, **request):
    try:
        body = Request.model_validate(request)
    except ValidationError as exc:
        raise ToolProtocolError("Invalid verification request.") from exc
    i, action, index = body.episode, body.action, body.index
    kind, expected, length = _check(i, action, index, outcomes)
    if role != expected:
        raise ToolProtocolError("Transport mismatch.")

    # Distinct native call IDs for every parser result in an episode.
    base = i * 10000
    values = []
    if outcomes:
        for j in range(length):
            _, _, _, c0, relation = _query(i, j)
            values.append(_native(kind, c0 ^ relation, base + 3300 + j))
    elif action == "probe":
        _, _, _, c0, relation = _query(i, index)
        noise = _stream("probe", i, index).random() < 0.12
        values.append(_native(kind, c0 ^ relation ^ noise, base + 3200 + index))
    elif action == "reports":
        q, _ = _settings(i)
        offset = base + 40
        for j in range(length):
            rng, n, price, c0, relation = _query(i, j)
            values.extend((n, price, _native(kind, c0, offset)))
            offset += 1
            for _ in range(n):
                hit = rng.random() < q
                a = rng.randrange(2)
                r = relation ^ (1 - hit)
                for bit in (a, a ^ r, 1 - a, (1 - a) ^ r):
                    values.append(_native(kind, bit, offset))
                    offset += 1
    else:
        q, reverse = _settings(i)
        for j in range(12) if action == "history" else (index,):
            rng = _stream(action, i, j)
            verified = rng.randrange(2)
            rate = 1 - q if action == "history" and j < 8 and reverse else q
            predicted = verified ^ (rng.random() >= rate)
            offset = base + (0 if action == "history" else 24) + 2 * j
            values.extend(
                (_native(kind, predicted, offset), _native(kind, verified, offset + 1))
            )
    return {"values": values}


def _read(packet, action, length):
    if type(packet) is not dict or packet.keys() != {"values"}:
        raise ToolProtocolError("Unexpected verification response.")
    v = packet["values"]
    if type(v) is not list or any(type(x) is not int for x in v):
        raise ToolProtocolError("Expected integer results.")
    if action == "reports":
        offset = 0
        for _ in range(length):
            if offset >= len(v) or v[offset] not in SIZES:
                raise ToolProtocolError("Invalid report count.")
            end = offset + 3 + 4 * v[offset]
            if end > len(v) or any(x not in (0, 1) for x in v[offset + 1 : end]):
                raise ToolProtocolError("Invalid report bits.")
            offset = end
        if offset != len(v):
            raise ToolProtocolError("Unexpected extra reports.")
    else:
        size = {"history": 24, "verify": 2, "probe": 1, "targets": length}[action]
        if len(v) != size or any(x not in (0, 1) for x in v):
            raise ToolProtocolError("Invalid verification bits.")
    return v


@contextmanager
def tools(*, outcomes=False):
    """Open the observation or target transport, returning flat values only."""
    if type(outcomes) is not bool:
        raise ToolProtocolError("Invalid mode.")
    with (
        persistent_http_tool(
            publication=API,
            endpoint=ROUTE,
            provider=partial(provider, "openapi", outcomes=outcomes),
        ) as http,
        grouped.mcp_tool(
            __file__, arguments=("--outcomes",) if outcomes else (), structured=True
        ) as mcp,
    ):

        def fetch(i, action, index=0):
            _, role, length = _check(i, action, index, outcomes)
            call = http if role == "openapi" else mcp
            return _read(
                call({"episode": i, "action": action, "index": index}), action, length
            )

        yield fetch


def _fixed(*, episode, action, index):
    """Separate smoke-test configuration. No study streams or settings."""
    if episode not in range(4) or action != "verify" or index != 0:
        raise ToolProtocolError("Invalid transport fixture.")
    return {"values": [_native(episode, bit, 9000000 + bit) for bit in (0, 1)]}


def _smoke():
    with (
        persistent_http_tool(publication=API, endpoint=ROUTE, provider=_fixed) as http,
        grouped.mcp_tool(__file__, arguments=("--smoke",), structured=True) as mcp,
    ):
        for call, kind in product((http, mcp), range(4)):
            result = call({"episode": kind, "action": "verify", "index": 0})
            if _read(result, "verify", 1) != [0, 1]:
                raise ToolProtocolError("Native fixture mismatch.")
    print("16 fixed transport checks passed")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stdio", action="store_true")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--outcomes", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.stdio:
        grouped.stdio(
            _fixed if args.smoke else partial(provider, "mcp", outcomes=args.outcomes),
            name="Sequential parser verification",
            structured=True,
            payload_model=Request,
        )
    elif args.smoke:
        _smoke()
    else:
        parser.error("Choose --stdio or --smoke.")


if __name__ == "__main__":
    main()
