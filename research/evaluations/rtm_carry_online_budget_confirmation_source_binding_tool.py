"""R5666. Native parser probes for paired experience and source binding."""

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

EPISODES = 2048
TOOLS = source_tool.TOOLS
STRATA = tuple(
    product(
        range(4), ("openapi", "mcp"), (0.01, 0.35), (0.01, 0.35, 0.5, 0.0), (0.03, 0.16)
    )
)
ACTIONS = ("a0", "a1", "b0", "b1", "c0", "audit", "probe", "target")
ROUTE = "/v1/binding"


class Request(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    episode: int = Field(ge=0, lt=EPISODES)
    action: Literal["a0", "a1", "b0", "b1", "c0", "audit", "probe", "target"]


API = {
    "openapi": "3.1.0",
    "info": {"title": "Source binding validation", "version": "1"},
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
    _, _, eps, delta, _ = design(i)
    rng = Random(f"rtm/binding/5666/{i}")
    a, r, c = (rng.randrange(2) for _ in range(3))
    bad = rng.random() < eps
    drift = rng.random() < delta
    noise = rng.random() < 0.12
    return a, r, c, bad, drift, noise


def _check(i, action, outcomes):
    kind, role, *_ = design(i)
    if (
        type(outcomes) is not bool
        or type(action) is not str
        or action not in ACTIONS
        or (action == "target") != outcomes
    ):
        raise ToolProtocolError("Action outside the permitted stage.")
    return kind, role


def _bit(value):
    if type(value) is not int or value not in (0, 1):
        raise ToolProtocolError("Expected a native rejection bit.")
    return value


def provider(role, *, outcomes=False, **request):
    try:
        body = Request.model_validate(request)
    except ValidationError as exc:
        raise ToolProtocolError("Invalid binding request.") from exc
    i, action = body.episode, body.action
    kind, expected = _check(i, action, outcomes)
    if role != expected:
        raise ToolProtocolError("Transport mismatch.")
    a, r, c, bad, drift, noise = _settings(i)
    if outcomes:
        strict = c ^ r ^ drift
    else:
        strict = {
            "a0": a,
            "a1": a ^ r ^ bad,
            "b0": a ^ 1,
            "b1": a ^ 1 ^ r ^ bad,
            "c0": c,
            "audit": a ^ r,
            "probe": r ^ drift ^ noise,
        }[action]
    sequence = 10 * i + ACTIONS.index(action)
    rejected = source_tool._native(kind, bool(strict), True, sequence)
    return {"rejected": _bit(rejected)}


def _read(packet):
    if type(packet) is not dict or packet.keys() != {"rejected"}:
        raise ToolProtocolError("Unexpected binding response.")
    return _bit(packet["rejected"])


@contextmanager
def tools(*, outcomes=False):
    """Return only the observed rejection bit, isolating target execution."""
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

        def fetch(i, action):
            _, role = _check(i, action, outcomes)
            call = http if role == "openapi" else mcp
            return _read(call({"episode": i, "action": action}))

        yield fetch


def _fixed(*, episode, action):
    """Independent transport fixture. Here episode directly selects the parser."""
    if episode not in range(4) or action not in ("a0", "a1"):
        raise ToolProtocolError("Invalid transport fixture.")
    rejected = source_tool._native(episode, action == "a1", True, 90000 + episode)
    return {"rejected": _bit(rejected)}


def _smoke():
    with (
        persistent_http_tool(publication=API, endpoint=ROUTE, provider=_fixed) as http,
        grouped.mcp_tool(__file__, arguments=("--smoke",), structured=True) as mcp,
    ):
        for call, kind, bit in product((http, mcp), range(4), range(2)):
            if _read(call({"episode": kind, "action": f"a{bit}"})) != bit:
                raise ToolProtocolError("Native transport fixture mismatch.")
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
            name="Source binding validation",
            structured=True,
            payload_model=Request,
        )
    elif args.smoke:
        _smoke()
    else:
        parser.error("Choose --stdio or --smoke.")


if __name__ == "__main__":
    main()
