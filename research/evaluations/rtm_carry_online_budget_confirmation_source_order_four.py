"""Four-stage text pipelines for out-of-sample order and linkage checks."""

import html
import unicodedata
from itertools import permutations, product
from urllib.parse import unquote

import rtm_carry_online_budget_confirmation_source_order_native as native
import rtm_carry_online_budget_confirmation_source_order_provider as provider

STAGES = (*native.STAGES, "F")
ORDERS = tuple(permutations(STAGES))
PAIRS = (*native.PAIRS, ("U", "F"), ("H", "F"), ("N", "F"))
CH = ("2", "5", "8")


def _letter(ch):
    if not isinstance(ch, str) or len(ch) != 1 or ch not in "0123456789":
        raise ValueError("expected one ASCII digit")
    return chr(ord("A") + int(ch))


def parts(ch):
    """Construct witnesses in PAIRS order, including the legacy Unicode letters."""
    letter = _letter(ch)
    name = f"DOUBLE-STRUCK CAPITAL {letter}"
    try:
        wide = unicodedata.lookup(f"MATHEMATICAL {name}")
    except KeyError:
        wide = unicodedata.lookup(name)
    return (
        *native.parts(ch),
        f"%{ord(letter):02X}",
        f"&#x{ord(letter):X};",
        wide,
    )


def apply(order, text, bypass=None):
    """Run a permutation, bypassing a stage name or a pair of distinct stages."""
    order = tuple(order)
    if order not in ORDERS:
        raise ValueError("expected a permutation of N, U, H, F")
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    if bypass is None:
        skip = ()
    elif isinstance(bypass, str) and bypass in STAGES:
        skip = (bypass,)
    elif (
        isinstance(bypass, tuple)
        and len(bypass) == 2
        and bypass[0] != bypass[1]
        and all(stage in STAGES for stage in bypass)
    ):
        skip = bypass
    else:
        raise ValueError("invalid bypass")
    for stage in order:
        if stage in skip:
            continue
        if stage == "N":
            text = unicodedata.normalize("NFKC", text)
        elif stage == "U":
            text = unquote(text)
        elif stage == "H":
            text = html.unescape(text)
        else:
            text = text.casefold()
    return text


def options(ch):
    """Directly construct the possible final outputs for each precedence bit."""
    upper = _letter(ch)
    return native.options(ch) + ((upper, upper.lower()),) * 3


def decode(ch, outputs):
    """Decode the six final strings without access to the execution order."""
    if isinstance(outputs, str):
        raise TypeError("expected six separate strings")
    outputs = tuple(outputs)
    if len(outputs) != len(PAIRS) or not all(isinstance(x, str) for x in outputs):
        raise ValueError("expected six output strings")
    return tuple(
        choices.index(output)
        for choices, output in zip(options(ch), outputs, strict=True)
    )


def probe(order, ch, pair_index):
    """Run just the two operations under investigation in a single call."""
    index = provider._index(pair_index, len(PAIRS))
    bypass = tuple(stage for stage in STAGES if stage not in PAIRS[index])
    source = parts(ch)[index]
    return source, apply(order, source, bypass=bypass)


def worlds():
    """Enumerate adjacent swaps then reversal, with left then right shifts."""
    index = {order: i for i, order in enumerate(ORDERS)}
    rows = []
    for x, order in enumerate(ORDERS):
        ys = []
        for j in range(3):
            other = list(order)
            other[j], other[j + 1] = other[j + 1], other[j]
            ys.append(index[tuple(other)])
        ys.append(index[order[::-1]])
        zs = (index[order[1:] + order[:1]], index[order[-1:] + order[:-1]])
        rows.extend(product((x,), ys, zs, range(2), range(2), range(3)))
    return tuple(rows)


def _order(world, endpoint, *, now):
    x, y, z, s, t, mode = world
    linked = endpoint in (0, 1 + s, 3 + t)
    if now and (mode == 1 and endpoint == 0 or mode == 2 and linked):
        return ORDERS[z]
    return ORDERS[x if linked else y]


def _combined(world, endpoint, ch, *, now=False):
    order = _order(world, endpoint, now=now)
    return apply(order, "|".join(parts(ch)))


class Provider(provider.Provider):
    """Reuse the phase and duplicate checks with the four-stage design."""

    def __init__(self, *, outcomes=False):
        if not isinstance(outcomes, bool):
            raise TypeError("outcomes must be boolean")
        self._worlds = worlds()
        self._outcomes = outcomes
        self._seen = set()

    def history(self, i):
        world = self._request(i, "history")
        old = tuple(_combined(world, j, CH[0]) for j in range(5))
        return (*old, _combined(world, 0, CH[0], now=True))

    def probe(self, i, peer, pair):
        peer = provider._index(peer, 2)
        pair = provider._index(pair, len(PAIRS))
        world = self._request(i, "probe", peer, pair)
        order = _order(world, 1 + peer, now=True)
        return probe(order, CH[1], pair)[1]

    def targets(self, i):
        world = self._request(i, "targets")
        return tuple(_combined(world, j, CH[2], now=True) for j in (3, 4))
