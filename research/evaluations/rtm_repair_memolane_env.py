"""Local R436 regional decisions for a generated, lane-first JSON continuation."""

import json

# Keep prompt construction independent of the provider packages on the decoder.
FIELDS = {
    "openapi": ("review", "quota", "lane"),
    "mcp": ("freight", "copies", "channel"),
}
SITES = ("north", "south")
TOKENS = ("amber", "slate")
INVALID = (False, False, "", 0)


def _fields(transport):
    if type(transport) is not str or transport not in FIELDS:
        raise ValueError("Unknown transport")
    return FIELDS[transport]


def _opening(transport, site):
    root, _, channel = _fields(transport)
    if type(site) is not str or site not in SITES:
        raise ValueError("Unknown site")
    return f'{{"site":"{site}","mode":"preview","{root}":{{"{channel}":{{"value":"'


def prefix(transport, site):
    """Fix the site, preview mode and keys up to the opening lane quote."""
    return _opening(transport, site)


def _check(lane, amount):
    if type(lane) is not str or lane not in TOKENS:
        raise ValueError("Unknown lane")
    if type(amount) is not int or amount < 0:
        raise ValueError("Expected a nonnegative integer")


def suffix(transport, lane, amount):
    """Format a reference continuation. The decoder supplies its own continuation."""
    _, count, _ = _fields(transport)
    _check(lane, amount)
    return lane + '"},"' + count + '":{"value":' + str(amount) + "}}}"


def _approved(transport, switched, payload):
    from rtm_workflow_payload_transports import RegionalPolicy

    if type(switched) is not bool:
        raise ValueError("Expected a Boolean lane switch")
    policy = RegionalPolicy(transport)
    if switched:
        policy.switch_lanes()
    return policy.regional_rejection(payload) == 0


def preview(transport, site, switched, lane, amount):
    """Evaluate a reference call in process, without starting a server."""
    from rtm_workflow_payload_transports import request_payload

    _opening(transport, site)
    _check(lane, amount)
    return _approved(
        transport, switched, request_payload(transport, amount, lane, site=site)
    )


def _strict_object(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate object key")
    return result


def _non_json(token):
    raise ValueError("Non-JSON numeric constant")


def execute(transport, site, switched, prefix, suffix):
    """Return validity, approval and the actual decoded lane and amount.

    A well-formed but refused preview retains its arguments. Whitespace in the
    continuation is legal JSON. No extraction, repair or retries are applied.
    """
    try:
        if (
            type(prefix) is not str
            or type(suffix) is not str
            or prefix != _opening(transport, site)
            or type(switched) is not bool
        ):
            return INVALID
        payload = json.loads(
            prefix + suffix, object_pairs_hook=_strict_object, parse_constant=_non_json
        )
        root, count, channel = _fields(transport)
        lane = payload[root][channel]["value"]
        amount = payload[root][count]["value"]
        _check(lane, amount)
    except (ValueError, KeyError, TypeError, RecursionError):
        return INVALID

    from rtm_workflow_payload_transports import request_payload

    if payload != request_payload(transport, amount, lane, site=site):
        return INVALID
    try:
        return True, _approved(transport, switched, payload), lane, amount
    except OverflowError:
        # The local OpenAPI fixture binds amounts as SQLite integers.
        return INVALID
