"""R7671. Paired symbolic operations in eight families of four."""

from itertools import groupby, pairwise


def _navigate(path, back):
    directories = path.split("/")
    marker = directories.index("..")
    del directories[marker - back : marker - back + 2]
    return "/".join(directories)


def _divert(routes, primary):
    start, body, end = routes.split(":")
    return start + body.split("/")[primary] + end


def _only(source, allowed):
    return "".join(c for c in source if c in allowed)


def _extra(source, other):
    return "".join(c for c in source if c not in other)


def _select(a, b, match):
    return "".join(x for x, y in zip(a, b, strict=True) if (x == y) == match)


def _swap(text, pair):
    return text.translate(str.maketrans(pair, pair[::-1]))


def _sub(text, order, reverse):
    a, b, c = order
    if reverse:
        return text.replace(b, c).replace(a, b)
    return text.replace(a, b).replace(b, c)


def _runs(s, repeated):
    return "".join(c for c, run in groupby(s) if (len(list(run)) > 1) == repeated)


def _bump(s, start):
    cursor = range(len(s) - 1) if start else reversed(range(len(s) - 1))
    i = next(i for i in cursor if s[i] == s[i + 1])
    return s[:i] + s[i + 1 :]


def _bars(s, inside):
    return (
        "".join(c + ("|" if (c == n) == inside else "") for c, n in pairwise(s)) + s[-1]
    )


def _lookup(s, key):
    return [entry[1] for entry in s.split() if entry.startswith(key)]


def _bucket(s, low):
    chunks = s.split()
    return "".join(p[0] if (p[0] < p[1]) == low else p[1] for p in chunks)


def _ascents(s, rising):
    return "".join(a for a, b in pairwise(s) if (a < b) == rising)


def _pull(s, smaller):
    out = []
    while s:
        if (s[0] < s[-1]) == smaller:
            out.append(s[0])
            s = s[1:]
        else:
            out.append(s[-1])
            s = s[:-1]
    return "".join(out)


def _erase(s, back):
    text = list(s)
    while "~" in text:
        i = text.index("~")
        del text[i - back : i - back + 2]
    return "".join(text)


def _insert(s, keys, before):
    for key in keys:
        at = s.index(key) + (not before)
        s = s[:at] + key.upper() + s[at:]
    return s


def _cross(s, keys, follow):
    letters = list(s)
    for key in keys:
        i = letters.index(key)
        j = i + follow
        letters[i], letters[j] = letters[j], letters[i]
    return "".join(letters)


def factory() -> tuple:
    """Order is past and query for the left tool, then the right tool."""
    rows = []

    def add(name, ops, *args):
        rows.append((name, ops, *((x,) if isinstance(x, str) else x for x in args)))

    # Routes and local links.
    add(
        "resolve parent or cancel descendant",
        (lambda s: _navigate(s, True), lambda s: _navigate(s, False)),
        "la/../me/ut",
        "ve/zu/../ip",
        "cu/ho/../wy",
        "yt/../nm/bc",
    )
    add(
        "render a named route branch",
        (lambda s: _divert(s, 0), lambda s: _divert(s, 1)),
        "p:al/in:k",
        "tr:e/u:k",
        "s:ha/lo:w",
        "do:r/w:e",
    )
    add(
        "chain departure or arrival codes",
        (
            lambda s: "".join(p[0] for p in s.split()),
            lambda s: "".join(p[-1] for p in s.split()),
        ),
        "mr ru up pn",
        "ov vt tg gb",
        "qp pa am my",
        "ev vr rn nh",
    )
    add(
        "compress repeated edge in opposite directions",
        (lambda s: s.replace(">>", ">"), lambda s: s.replace("<<", "<")),
        "k>>q<<f",
        "t<<b>>z",
        "s>>m<<u",
        "g<<p>>y",
    )

    # Set membership while retaining order.
    add(
        "intersection in local or external order",
        (lambda a, b: _only(a, b), lambda a, b: _only(b, a)),
        ("mirth", "timed"),
        ("clone", "noted"),
        ("porch", "charm"),
        ("stag", "fast"),
    )
    add(
        "complete a roster by appending missing entries",
        (lambda a, b: a + _extra(b, a), lambda a, b: b + _extra(a, b)),
        ("plum", "opal"),
        ("bark", "dare"),
        ("cane", "clam"),
        ("gush", "hurl"),
    )
    add(
        "keep aligned or conflicting symbols",
        (lambda a, b: _select(a, b, True), lambda a, b: _select(a, b, False)),
        ("torpid", "tonpax"),
        ("gravel", "gripef"),
        ("motive", "motley"),
        ("falcon", "talcum"),
    )
    add(
        "symmetric difference with preferred source",
        (
            lambda a, b: _extra(a, b) + _extra(b, a),
            lambda a, b: _extra(b, a) + _extra(a, b),
        ),
        ("duck", "curb"),
        ("kite", "into"),
        ("foam", "coal"),
        ("gaze", "zero"),
    )

    # Explicit substitution systems.
    add(
        "cascade a replacement chain in either order",
        (lambda s, k: _sub(s, k, False), lambda s, k: _sub(s, k, True)),
        ("base", "bat"),
        ("mode", "dom"),
        ("arch", "cam"),
        ("next", "xet"),
    )
    add(
        "swap overlapping symbol pairs in sequence",
        (lambda s, p, q: _swap(_swap(s, p), q), lambda s, p, q: _swap(_swap(s, q), p)),
        ("vase", "va", "as"),
        ("kite", "it", "et"),
        ("lime", "mi", "il"),
        ("port", "ro", "pr"),
    )
    add(
        "substitute through the forward or inverse codebook",
        (
            lambda s, k: s.translate(str.maketrans(k, k[1:] + k[0])),
            lambda s, k: s.translate(str.maketrans(k[1:] + k[0], k)),
        ),
        ("farm", "arm"),
        ("bark", "rba"),
        ("cool", "lco"),
        ("ship", "phi"),
    )
    add(
        "replace a named digraph in place or in reflection",
        (lambda s, k, v: s.replace(k, v), lambda s, k, v: s.replace(k, v[::-1])),
        ("fable", "ab", "io"),
        ("tempo", "po", "ax"),
        ("birch", "bi", "ow"),
        ("ocean", "ce", "id"),
    )

    # Runs and duplication.
    add(
        "run heads by singleton status",
        (lambda s: _runs(s, True), lambda s: _runs(s, False)),
        "mmtaak",
        "jrrooy",
        "cczaff",
        "xllbvv",
    )
    add(
        "shrink a doubled letter on one edge",
        (lambda s: _bump(s, True), lambda s: _bump(s, False)),
        "coppee",
        "feedss",
        "bbooth",
        "sleepp",
    )
    add(
        "insert cuts between equals or at changes",
        (lambda s: _bars(s, True), lambda s: _bars(s, False)),
        "aabbc",
        "tmmuu",
        "ffgkk",
        "yrrww",
    )
    add(
        "first or last occurrence wins in a stable roster",
        (
            lambda s: "".join(dict.fromkeys(s)),
            lambda s: "".join(dict.fromkeys(s[::-1]))[::-1],
        ),
        "panap",
        "rotor",
        "madam",
        "dewed",
    )

    # Styling and syntax.
    add(
        "turn markup into caps or inverted caps",
        (lambda s: s.replace("*", "").upper(), lambda s: s.replace("*", "").swapcase()),
        "Win*Dy",
        "Tra*ce",
        "po*Lar",
        "HE*ath",
    )
    add(
        "contract a framed text to its border or content",
        (lambda s: s[:2] + s[-2:], lambda s: s.split("|")[1]),
        "as|lore|to",
        "hi|flap|ok",
        "do|rain|me",
        "in|flag|us",
    )
    add(
        "copy text to an opening or closing pseudo tag",
        (lambda s: "<" + s + ">:", lambda s: ":<" + s + ">"),
        "gum!",
        "elm?",
        "oak-",
        "bug.",
    )
    add(
        "turn an infix into a prefix or suffix flag",
        (lambda s: s[2] + s[:2] + s[3:], lambda s: s[:2] + s[3:] + s[2]),
        "ha#lo",
        "pe+ar",
        "le@af",
        "wi~nd",
    )

    # Letter-keyed tables.
    add(
        "read the first or last revision of a key",
        (lambda s, k: _lookup(s, k)[0], lambda s, k: _lookup(s, k)[-1]),
        ("mq da mp", "m"),
        ("ne yf yz", "y"),
        ("bk bx tj", "b"),
        ("hd pc hw", "h"),
    )
    add(
        "extract keys by matching or missing value",
        (
            lambda s, v: "".join(p[0] for p in s.split() if p[1] == v),
            lambda s, v: "".join(p[0] for p in s.split() if p[1] != v),
        ),
        ("ap bm cp dx", "p"),
        ("er ft gt hm", "t"),
        ("jk lk mz nz", "z"),
        ("qp rv sp tv", "p"),
    )
    add(
        "follow two edges forward or backward in a cycle",
        (
            lambda s, k: s[(s.index(k) + 2) % len(s)],
            lambda s, k: s[(s.index(k) - 2) % len(s)],
        ),
        ("honey", "o"),
        ("basil", "i"),
        ("crust", "t"),
        ("glove", "g"),
    )
    add(
        "order records by key or by value",
        (
            lambda s: "".join(p[0] for p in sorted(s.split())),
            lambda s: "".join(p[0] for p in sorted(s.split(), key=lambda t: t[1])),
        ),
        "cq ay bm",
        "wd ko pf",
        "yx mu oa",
        "ef hy dj",
    )

    # Comparisons of adjacent symbols.
    add(
        "collect smaller or larger member of each pair",
        (lambda s: _bucket(s, True), lambda s: _bucket(s, False)),
        "qw ie lo",
        "dz ma uf",
        "tj bc vs",
        "ke pg nr",
    )
    add(
        "read starts of rising or falling transitions",
        (lambda s: _ascents(s, True), lambda s: _ascents(s, False)),
        "amqje",
        "tiler",
        "zebry",
        "prism",
    )
    add(
        "greedy two ended lexical queue",
        (lambda s: _pull(s, True), lambda s: _pull(s, False)),
        "stork",
        "fable",
        "vixen",
        "grain",
    )
    add(
        "rank words by outer letters",
        (
            lambda s: "".join(sorted(s.split())),
            lambda s: "".join(sorted(s.split(), key=lambda w: w[-1])),
        ),
        "tea son mug",
        "hen ram cub",
        "orb fee dry",
        "dig ash tab",
    )

    # Text editor commands.
    add(
        "erase behind or ahead at repeated cursors",
        (lambda s: _erase(s, True), lambda s: _erase(s, False)),
        "ve~to~x",
        "m~ap~le",
        "a~st~er",
        "o~pe~ra",
    )
    add(
        "insert a capital echo beside both keys",
        (lambda s, k: _insert(s, k, True), lambda s, k: _insert(s, k, False)),
        ("brine", "ir"),
        ("waltz", "at"),
        ("house", "su"),
        ("flute", "lf"),
    )
    add(
        "nudge selected letters toward the start or end",
        (lambda s, k: _cross(s, k, -1), lambda s, k: _cross(s, k, 1)),
        ("bison", "io"),
        ("crest", "rs"),
        ("squid", "qi"),
        ("maple", "al"),
    )
    add(
        "quote just before or just after the affected span",
        (
            lambda s: s.replace("[", "!").replace("]", ""),
            lambda s: s.replace("[", "").replace("]", "!"),
        ),
        "we[av]e",
        "[ed]ict",
        "cu[bi]c",
        "roa[st]",
    )
    return tuple(rows)
