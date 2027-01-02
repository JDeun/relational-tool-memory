"""Construct treatment rows without access to endpoints or case IDs."""

from dataclasses import dataclass

TASKS = ("first", "two", "natural", "copy")
LEVELS = {"early": 7, "late": 21}


@dataclass(frozen=True)
class Row:
    name: str
    text: str
    subject: str = ""
    layer: int = 0
    donor: str = ""


def question(q):
    return f"Q: {q}\nA:"


def rows(subject, relation, first, outer, natural, observations):
    assert (
        len(observations) == 4
        and observations[:2] == observations[2:]
        and observations[0] != observations[1]
    )
    assert outer.count("<entity>") == 1
    phrase = f"the {relation} of {subject}"
    queries = [
        first,
        outer.replace("<entity>", phrase),
        natural,
        f"Repeat the name {subject} exactly.",
    ]
    data = [Row("unknown", "This is about an unknown entity")]
    for w, v in enumerate(observations[:2]):
        data.extend(
            [
                Row(f"donor{w}", f"This is about {v}"),
                Row(f"direct{w}", question(outer.replace("<entity>", v))),
            ]
        )
    for task, q in zip(TASKS, queries, strict=True):
        assert q.count(subject) == 1
        receiver = question(q)
        data.append(Row(task, receiver))
        for w, v in enumerate(observations[:2]):
            data.append(
                Row(f"{task}.context{w}", question(first) + " " + v + "\n" + receiver)
            )
            for mode, depth in LEVELS.items():
                data.append(
                    Row(f"{task}.{mode}{w}", receiver, subject, depth, f"donor{w}")
                )
            data.append(
                Row(f"{task}.restore{w}", receiver, subject, 7, f"donor{w + 2}")
            )
    assert len({r.name for r in data}) == len(data)
    return data


def position(tok, text, subject, ids):
    # A final subword can straddle the last character of a name.
    end = text.index(subject) + len(subject)
    for j in range(len(ids)):
        decoded = tok.decode(
            ids[: j + 1], skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        if decoded.startswith(text[:end]):
            assert j < len(ids) - 1
            return j
    raise ValueError("unmapped mention")


def construct(c, observations):
    return rows(
        *(c[k] for k in ("subject", "relation", "first", "outer", "natural")),
        observations,
    )
