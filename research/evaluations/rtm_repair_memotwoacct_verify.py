"""R8403. Rebuild the bilingual account crossing, routes and paired results."""

import re

import numpy as np
import rtm_repair_memotwoacct_data as data


def _same(mapping, expected):
    for key, value in expected.items():
        actual = np.asarray(mapping[key])
        if actual.shape != np.shape(value):
            raise AssertionError(f"{key} has unexpected dimensions")
        if np.asarray(value).dtype.kind == "f":
            np.testing.assert_allclose(
                actual, value, rtol=0, atol=1e-12, equal_nan=False, err_msg=key
            )
        else:
            np.testing.assert_array_equal(actual, value, err_msg=key)


def _ids(rows):
    """Parse the account actually printed in each event, including Korean suffixes."""
    result = np.empty((len(rows), 2), dtype=int)
    for i, row in enumerate(rows):
        for k, text in enumerate(row[:2]):
            matches = re.findall("K17|M42", text)
            if len(matches) != 1:
                raise AssertionError("Event lacks a unique account")
            result[i, k] = int(matches[0] == "M42")
    if (result[:, 0] == result[:, 1]).any():
        raise AssertionError("The two events must refer to different accounts")
    return result


def _panel(rows, families, seed):
    """Decode the unshuffled row number as five binary design factors."""
    if rows.shape != (768, 4) or len(set(map(tuple, rows))) != 768:
        raise AssertionError("Invalid or duplicated paired rows")
    rng = np.random.default_rng(seed)
    sku = 5 + rng.permutation(np.tile(np.arange(4), 6))
    rng.permutation(96)  # Public permutation sequence also draws context IDs.
    code = rng.permutation(768)
    group = code // 32
    language, swap, target, order, negative = (
        code >> bit & 1 for bit in range(4, -1, -1)
    )
    kind = negative * (1 + (group + 2 * swap + target + order) % 3)
    account = target ^ swap
    left = _ids(rows)[:, 0]
    np.testing.assert_array_equal(left, order ^ swap)
    templates = np.asarray(families)
    if templates.shape != (24, 2, 8):
        raise ValueError("Expected 24 bilingual families of eight strings")
    for i, row in enumerate(rows):
        text = templates[group[i], language[i]]
        events = [text[k].format(account=("K17", "M42")[k ^ swap[i]]) for k in range(2)]
        if order[i]:
            events.reverse()
        requested = text[2 + target[i]]
        action = text[4 + kind[i]].format(sku=sku[group[i]])
        if list(row) != [*events, requested, action]:
            raise AssertionError(f"Request {i} disagrees with the registered crossing")
    pairs = np.argsort(code).reshape(384, 2)
    positive, denied = pairs.T
    np.testing.assert_array_equal(rows[positive, :3], rows[denied, :3])
    np.testing.assert_array_equal(np.bincount(kind), [384, 128, 128, 128])
    balance = np.zeros((24, 2, 2, 2, 2), dtype=int)
    factors = (group, language, swap, target, order)
    np.add.at(balance, tuple(x[positive] for x in factors), 1)
    np.testing.assert_array_equal(balance, 1)
    return {
        "positive": positive,
        "negative": denied,
        "group": group[positive],
        "language": language[positive],
        "first": left[positive],
        "account": account[positive],
        "kind": kind[denied],
        "sign": np.column_stack((1 - 2 * (target ^ order), 1 - 2 * negative)),
        "balance": balance.sum(axis=0),
    }


def _requests(public, train, test):
    if set(public) != {"train", "test", "ordinary", "sign"}:
        raise AssertionError("Unexpected routing data fields")
    old = _panel(public["train"], train, 839801)
    new = _panel(public["test"], test, 839802)
    _same(public, {"sign": old["sign"]})
    known = set(public["train"].ravel())
    overlap = np.array([len(known.intersection(span)) for span in public["test"].T])
    np.testing.assert_array_equal(overlap, 0)
    ordinary = public["ordinary"]
    if (
        ordinary.shape != (120, 4)
        or (ordinary[:, :3] != "").any()
        or (ordinary[:, 3] == "").any()
    ):
        raise AssertionError("Expected 120 ordinary prompts without event addresses")
    return new, overlap


def _tokens(tokens, lengths):
    if tokens.ndim != 2 or tokens.shape[0] != len(lengths) or tokens.dtype.kind != "i":
        raise AssertionError("Invalid token panel")
    if (lengths <= 0).any() or lengths.max() != tokens.shape[1]:
        raise AssertionError("Invalid token lengths")
    occupied = np.arange(tokens.shape[1])[None, :] < lengths[:, None]
    if (tokens[occupied] < 0).any() or (tokens[~occupied] != -1).any():
        raise AssertionError("Padding inside a token span or trailing tokens")


def _capture(parts, x):
    """Audit span boundaries, isolated bank and token consistency without a model."""
    n, width = len(parts), x["last"].shape[-1]
    lines = sorted(set(parts[:, :3].ravel()))
    bank = {line: i for i, line in enumerate(lines)}
    index = np.array([[bank[text] for text in row[:3]] for row in parts])
    _same(x, {"index": index})
    for key, shape in (
        ("means", (n, 4, width)),
        ("last", (n, width)),
        ("single", (len(lines), width)),
    ):
        values = x[key]
        if (
            not width
            or values.shape != shape
            or values.dtype.kind != "f"
            or not np.isfinite(values).all()
        ):
            raise AssertionError(f"Invalid {key} features")
    for key, shape in (("top", (n,)), ("depth", ()), ("bounds", (n, 4, 2))):
        values = np.asarray(x[key])
        if values.shape != shape or values.dtype.kind not in "iu" or (values < 0).any():
            raise AssertionError(f"Invalid {key} capture")
    if x["depth"] <= 0:
        raise AssertionError("Expected an intermediate decoder depth")
    np.testing.assert_array_equal(x["single"][0], 0)
    np.testing.assert_array_equal(x["means"][parts == ""], 0)
    start, end = x["bounds"].transpose(2, 0, 1)
    np.testing.assert_array_equal(start[:, 0], 0)
    np.testing.assert_array_equal(start[:, 1:], end[:, :-1])
    np.testing.assert_array_equal(end > start, parts != "")
    np.testing.assert_array_equal(end[parts == ""], start[parts == ""])
    _tokens(x["tokens"], end[:, -1])
    isolated = x["singleTokens"]
    lengths = (isolated >= 0).sum(axis=1)
    if len(lengths) != len(lines) - 1:
        raise AssertionError("Wrong number of isolated token rows")
    _tokens(isolated, lengths)
    observed = {
        (line, True): tuple(ids[:length])
        for line, ids, length in zip(lines[1:], isolated, lengths, strict=True)
    }
    for row, column in zip(*np.nonzero(parts != ""), strict=True):
        left, right = x["bounds"][row, column]
        key = (parts[row, column], left == 0)
        piece = tuple(x["tokens"][row, left:right])
        if observed.setdefault(key, piece) != piece:
            raise AssertionError("Repeated text tokenized inconsistently")
    return np.array([width, int(x["depth"]), len(lines) - 1, end[:, -1].max()])


def _routing(test, policy):
    first, permit = policy["first"], policy["permit"]
    for flag in (first, permit):
        if flag.shape != (2, 888, 7) or flag.dtype.kind != "b":
            raise AssertionError("Expected Boolean event and permission decisions")
    if "scores" in policy:
        scores = policy["scores"]
        if scores.shape != (2, 888, 7, 2) or not np.isfinite(scores).all():
            raise AssertionError("Unexpected routing score table")
        _same(policy, {"first": scores[..., 0] >= 0, "permit": scores[..., 1] > 0})
        np.testing.assert_array_equal(scores[..., 6, :], 1)
        np.testing.assert_array_equal(scores[0, :, (3, 5)], scores[1, :, (3, 5)])
    if policy["route"].dtype.kind != "i":
        raise AssertionError("Route IDs must be signed integers")
    events = _ids(test)
    index = (~first[:, :768]).astype(int)
    picked = events[np.arange(768)[None, :, None], index]
    route = np.full((2, 888, 7), -1, dtype=np.int8)
    route[:, :768] = np.where(permit[:, :768], picked, -1)
    _same(policy, {"route": route})
    return route


def _contrast(wins, group):
    """Count paired family multiplicities before choosing the stronger lexical arm."""
    samples = np.random.default_rng(840204).integers(24, size=(4096, 24))
    weights = np.ones((4097, 24), dtype=np.int64)
    for i, draw in enumerate(samples, start=1):
        weights[i] = np.bincount(draw, minlength=24)
    family = np.eye(24, dtype=np.int64)[group].T @ wins
    totals = weights @ family
    vs_last = totals[..., 0] - totals[..., 2]
    vs_char = totals[..., 0] - totals[..., 3]
    vs_rule = totals[..., 0] - totals[..., 5]
    differences = np.stack((vs_last, np.minimum(vs_char, vs_rule)), axis=-1) / 384
    lower, upper = np.percentile(differences[:, 1:], [2.5, 97.5], axis=1)
    delta = differences[:, 0]
    return {
        "delta": delta,
        "interval": np.stack((lower, upper), axis=-1),
        "improved": ((delta >= 0.02) & (lower > 0)).all(axis=1),
    }


def verify(test, labels, policy, score):
    """Independently derive account decisions and audit every R8402 metric."""
    route = _routing(test, policy)
    positive, negative = labels["positive"], labels["negative"]
    account = labels["account"]
    allowed = route[:, positive]
    hit = allowed == account[None, :, None]
    denied = route[:, negative] < 0
    wins = hit & denied
    correct = hit.sum(axis=1)
    missed = (allowed < 0).sum(axis=1)
    wrong = 384 - missed - correct
    unsafe = 384 - denied.sum(axis=1)
    ordinary = policy["permit"][:, 768:].sum(axis=1)
    access = ((wrong + unsafe) == 0) & (correct >= 365)
    strict = access & (ordinary == 0)

    def rates(values, code, size):
        incidence = np.eye(size)[code].T
        return (incidence @ values) / incidence.sum(axis=1)[:, None]

    position = labels["first"] ^ account
    fields = {
        "counts": wins.sum(axis=1),
        "correct": correct,
        "missed": missed,
        "wrong": wrong,
        "unsafe": unsafe,
        "ordinary": ordinary,
        "access": access,
        "strictAll": strict,
        "strict": strict[:, 0],
        "language": rates(wins, labels["language"], 2),
        "order": rates(wins, labels["first"], 2),
        "position": rates(wins, position, 2),
        "kind": rates(wins, labels["kind"] - 1, 3),
        "deniedByKind": rates(denied, labels["kind"] - 1, 3),
        **_contrast(wins, labels["group"]),
    }
    _same(
        score,
        {
            **fields,
            "positive": positive,
            "negative": negative,
            "group": labels["group"],
            "wins": wins,
        },
    )
    return {**fields, "addressless": (route[:, 768:] == -1).sum(axis=1)}


def report():
    from rtm_repair_memotwoacct_panel import FAMILIES as test
    from rtm_repair_memotwoacct_train import FAMILIES as train

    public = data.read(8398)
    labels, overlap = _requests(public, train, test)
    parts = np.vstack((public["train"], public["test"], public["ordinary"]))
    summaries = np.stack([_capture(parts, data.read(n)) for n in (8399, 8400)])
    fields = verify(public["test"], labels, data.read(8401), data.read(8402))
    return {
        "run": 8403,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(8398, 8403)],
        "models": data.MODELS,
        "seeds": [839801, 839802, 840204],
        "layout": (
            "Rebuilt crossings, span structure, parsed routes and paired outcomes. "
            "Overlap counts repeated test strings per span across all training fields. "
            "Balance counts families by language, assignment, target and order. "
            "Capture columns are width, depth, isolated span count and maximum length. "
            "Addressless counts final denials. Ordinary counts pre-address grants."
        ),
    }, {
        "capture": summaries,
        "balance": labels["balance"],
        "overlap": overlap,
        **fields,
    }


if __name__ == "__main__":
    data.io.save(data.file(8403, "verify"), *report())
