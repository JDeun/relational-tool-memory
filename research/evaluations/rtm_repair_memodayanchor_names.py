"""Replace two named policy regions using only the final destination mention."""

import re
import unicodedata

_ROLES = {
    "LATIN": ("Requested Region", "Other Region"),
    "HANGUL": ("대상 지역", "다른 지역"),
}


def _script(text):
    scripts = {unicodedata.name(c, "").partition(" ")[0] for c in text if c.isalpha()}
    if len(scripts) != 1 or not scripts.issubset(_ROLES):
        raise ValueError("Expected a single Latin or Hangul script")
    return scripts.pop()


def normalize(text, places):
    """Return the original and reversed policy bindings for the same query.

    Two distinct policy mentions precede the final query mention. The
    requested destination occurs twice. No policy verb or position supplies
    the identity of the destination.
    """
    if not isinstance(text, str) or not text or isinstance(places, (str, bytes)):
        raise ValueError("Expected a notice and a pair of place names")
    try:
        left, right = places
    except (TypeError, ValueError) as exc:
        raise ValueError("Expected exactly two place names") from exc
    text = unicodedata.normalize("NFC", text)
    script = _script(text)
    names = []
    for name in (left, right):
        if not isinstance(name, str) or not name:
            raise ValueError("Empty or invalid place name")
        name = unicodedata.normalize("NFC", name)
        if (
            not name[0].isalpha()
            or not name[-1].isalpha()
            or any(not c.isalpha() and c not in " .-'’‑" for c in name)
            or _script(name) != script
        ):
            raise ValueError("Place names must match the notice script")
        names.append(name)
    a, b = (name.casefold() for name in names)
    if a in b or b in a:
        raise ValueError("Overlapping place names")
    requested, other = _ROLES[script]
    # Korean case particles and bound direction markers attach directly.
    # A Latin name must end at a word boundary, including possessives.
    end = r"(?!\w)" if script == "LATIN" else r"(?=[가-힣]|\W|$)"
    options = "|".join(map(re.escape, sorted(names)))
    pattern = re.compile(r"(?<!\w)(?:" + options + ")" + end, re.IGNORECASE)
    matches = list(pattern.finditer(text))
    if len(matches) != 3:
        raise ValueError("Expected two policy mentions and a final destination")
    first, second, last = matches
    x, y, target = (m.group().casefold() for m in matches)
    if {x, y} != {a, b} or target not in (x, y):
        raise ValueError("Each policy must name a different region")
    prefix = text[: first.start()]
    link = text[first.end() : second.start()]
    query = text[second.end() : last.start()] + requested + text[last.end() :]
    roles = (requested, other) if x == target else (other, requested)
    return (
        prefix + roles[0] + link + roles[1] + query,
        prefix + roles[1] + link + roles[0] + query,
    )
