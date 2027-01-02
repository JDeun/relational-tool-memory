"""Score frozen setting predictions against fresh calls on target requests."""

import numpy as np
import rtm_repair_switchboard_tools as tools
import rtm_repair_switchboard_world as world

_STAGES = ("past0", "past1", "probe0", "probe1")
_SHAPE = (world.F, world.P, world.T)
_TARGET = (len(world.NAMES), *_SHAPE, 2)


def _check(values, shape, upper):
    a = np.asarray(values)
    if (
        a.shape != shape
        or a.dtype.kind not in "iu"
        or (a < 0).any()
        or (a > upper).any()
    ):
        raise ValueError("Invalid switchboard shape, type or range")
    return a


def _catalog(book):
    """Verify disjoint requests and four distinguishable responses per target."""
    book = np.asarray(book)
    if book.shape != (world.F, 4, 4, 2) or book.dtype.kind != "U":
        raise ValueError("Invalid receipt vocabulary")
    requests = []
    responses = []
    for f in range(world.F):
        inputs = set()
        for v, j in np.ndindex(4, 4):
            text, out = tools.call(f, (0, 0), _STAGES[j], v)
            if out != book[f, v, j, 0] or text in inputs:
                raise ValueError("Inconsistent past or probe request")
            inputs.add(text)
        for v in range(4):
            calls = [tools.call(f, divmod(code, 2), "target", v) for code in range(4)]
            text, answers = zip(*calls, strict=True)
            if len(set(text)) != 1 or text[0] in inputs or len(set(answers)) != 4:
                raise ValueError("Target input collision or ambiguous output")
            inputs.add(text[0])
            requests.append(text[0])
            responses.append(answers)
    return (
        np.asarray(requests, dtype=np.str_).reshape(world.F, 4),
        np.asarray(responses, dtype=np.str_).reshape(world.F, 4, 4),
    )


def grade(w, u, r):
    """Run both unmodified services at every time, independently of predictions."""
    codes = _check(u["codes"], (3, 4, *_TARGET), 3)
    bad = _check(r["bad"], _TARGET, 3)
    fixed = _check(r["fixed"], _TARGET, 3)
    np.testing.assert_array_equal(fixed, codes[2, 3])
    variant = _check(w["variant"], _SHAPE, 3)
    source = _check(w["source"], (*_SHAPE, 4), 1)
    fresh = _check(w["fresh"], source.shape, 1)
    route = _check(w["route"], (len(world.NAMES), *source.shape), 4)
    requests, catalog = _catalog(w["book"])
    cells = world.apply(source, route, fresh).reshape(*_TARGET, 2)
    key = (2 * cells[..., 0] + cells[..., 1]).astype(np.int8)
    raw = []
    for env, f, p, t, service in np.ndindex(_TARGET):
        v = int(variant[f, p, t])
        a, b = cells[env, f, p, t, service]
        text, out = tools.call(f, (int(a), int(b)), "target", v)
        if text != requests[f, v]:
            raise ValueError("Changed target request")
        raw.append(out)
    target = np.asarray(raw, dtype=np.str_).reshape(_TARGET)
    family = np.arange(world.F)[:, None, None, None]

    def matches(prediction):
        return catalog[family, variant[..., None], prediction] == target

    if not matches(key).all():
        raise ValueError("Live output disagrees with the target vocabulary")
    # Bound temporary string storage to one policy and reader at a time.
    exact = np.empty(codes.shape, dtype=bool)
    for i, j in np.ndindex(codes.shape[:2]):
        exact[i, j] = matches(codes[i, j])
    return {
        "target": target,
        "catalog": catalog,
        "key": key,
        "exact": exact,
        "bad": matches(bad),
        "fixed": matches(fixed),
    }
