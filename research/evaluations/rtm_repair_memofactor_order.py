"""R7686. Thirty-two pairs of symbolic tools, grouped by task family."""

import re
from fnmatch import fnmatchcase
from itertools import pairwise


def _traverse(labels, preorder, node=0):
    if node >= len(labels):
        return ""
    descendants = _traverse(labels, preorder, node * 2 + 1) + _traverse(
        labels, preorder, node * 2 + 2
    )
    return labels[node] + descendants if preorder else descendants + labels[node]


def _branch(tree, route, record_parent):
    node = 0
    path = tree[0]
    for turn in route:
        node = 2 * node + (1 if turn == "L" else 2)
        path += tree[node]
    return path[:-1] if record_parent else path[1:]


def _wild(words, pattern, retain):
    return next(w for w in words.split() if fnmatchcase(w, pattern) == retain)


def _capture(s, greedy):
    pattern = r"(.*)-(.*)" if greedy else r"(.*?)-(.*)"
    return re.sub(pattern, r"\2/\1", s)


def _surround(s, key, first):
    hits = [i for i, c in enumerate(s) if c == key]
    i = hits[0] if first else hits[-1]
    return s[i - 1] + s[i + 1]


def _walk(board, steps, mirror):
    pos = 4
    visited = ""
    for step in steps:
        delta = {"U": -3, "D": 3, "L": -1, "R": 1}[step]
        if mirror and step in "LR":
            delta *= -1
        pos += delta
        visited += board[pos]
    return visited


def _robot(board, turns, early):
    facing = 0
    pos = 4
    track = ""
    for turn in turns:
        change = 1 if turn == "R" else -1
        if early:
            facing = (facing + change) % 4
        pos += (-3, 1, 3, -1)[facing]
        track += board[pos]
        if not early:
            facing = (facing + change) % 4
    return track


def _mask(a, b, fn):
    return "".join(
        "H" if fn(x == "H", y == "H") else "L" for x, y in zip(a, b, strict=True)
    )


def _toggles(start, changes):
    active = start
    result = ""
    for update in changes:
        if update == "T":
            active = not active
        result += "H" if active else "L"
    return result


def _inventory(events, remaining):
    stock = []
    returned = []
    for event in events.split():
        if event[0] == "+":
            stock.append(event[1])
        else:
            stock.remove(event[1])
            returned.append(event[1])
    return "".join(stock if remaining else returned)


def _cache(s, refresh):
    queue = []
    for c in s:
        if c in queue:
            if not refresh:
                continue
            queue.remove(c)
        if len(queue) == 2:
            queue.pop(0)
        queue.append(c)
    return "".join(queue)


def _jobs(s, suspended):
    return "".join(
        job
        for job, state in zip(s[::2], s[1::2], strict=True)
        if (state == "?") == suspended
    )


def _register(calls, latest):
    stored = ""
    for c in calls:
        if c == "!":
            stored = ""
        elif latest or not stored:
            stored = c
    return stored


def _pair_cancel(s, invert):
    stack = []
    for c in s:
        if stack and (stack[-1].swapcase() if invert else stack[-1]) == c:
            stack.pop()
        else:
            stack.append(c)
    return "".join(stack)


def _fusion(s, left):
    order = s if left else s[::-1]
    answer = order[0]
    for c in order[1:]:
        if c.lower() == answer[-1].lower():
            continue
        answer += c
    return answer if left else answer[::-1]


def _ballot(words, position):
    votes = [w[position] for w in words.split()]
    return max(votes, key=votes.count)


def _draw(labels, adjacent):
    other = labels[1::2] if adjacent else labels[len(labels) // 2 :]
    team = labels[::2] if adjacent else labels[: len(labels) // 2]
    return "/".join(a + b for a, b in zip(team, other, strict=True))


def factory() -> tuple:
    """Each task supplies two possible tools and four argument tuples."""
    rows = []

    def add(name, pair, *inputs):
        rows.append((name, pair, *((s,) if isinstance(s, str) else s for s in inputs)))

    # Binary trees described in breadth-first order.
    add(
        "preorder or postorder tree serialization",
        (lambda s: _traverse(s, True), lambda s: _traverse(s, False)),
        "qfmnzuy",
        "bholatp",
        "jdksiew",
        "vcpxrno",
    )
    add(
        "sibling or parent of a named leaf",
        (
            lambda s, k: s[((s.index(k) + 1) ^ 1) - 1],
            lambda s, k: s[(s.index(k) - 1) // 2],
        ),
        ("rowmaby", "a"),
        ("htpkjvg", "v"),
        ("saxzfdl", "z"),
        ("genufiq", "q"),
    )
    add(
        "read parents or children along tree descent",
        (lambda s, k: _branch(s, k, True), lambda s, k: _branch(s, k, False)),
        ("cxmadkt", "LR"),
        ("buwypgh", "RR"),
        ("qfrshjo", "RL"),
        ("dvoxnta", "LL"),
    )
    add(
        "leaves under the named branch or its opposite",
        (
            lambda s, k: s[3:5] if k == s[1] else s[5:7],
            lambda s, k: s[5:7] if k == s[1] else s[3:5],
        ),
        ("vwdqgbu", "d"),
        ("enhlcrp", "n"),
        ("ukzfmta", "k"),
        ("oqpsynx", "p"),
    )

    # Text matching with wildcard and capture semantics.
    add(
        "positive or negative glob match",
        (lambda s, p: _wild(s, p, True), lambda s, p: _wild(s, p, False)),
        ("oak elm", "?a*"),
        ("row sea", "*a"),
        ("nub tin", "t??"),
        ("ray bit", "[br]?y"),
    )
    add(
        "rotate around a greedy or reluctant capture",
        (lambda s: _capture(s, True), lambda s: _capture(s, False)),
        "w-tu-x",
        "ma-r-y",
        "o-k-qz",
        "n-fe-d",
    )
    add(
        "context around earliest or latest match",
        (lambda s, k: _surround(s, k, True), lambda s, k: _surround(s, k, False)),
        ("pupcut", "u"),
        ("geared", "e"),
        ("ribbon", "b"),
        ("tartan", "a"),
    )
    add(
        "extract alphabetic chunks by regex boundary",
        (
            lambda s: "".join(re.findall(r"\b[a-z]", s)),
            lambda s: "".join(re.findall(r"[a-z]\b", s)),
        ),
        "ray:eel",
        "ant-fog",
        "bus.jet",
        "hen/gum",
    )

    # Two dimensional navigation and neighborhood.
    add(
        "walk a board with physical or reflected commands",
        (lambda s, k: _walk(s, k, False), lambda s, k: _walk(s, k, True)),
        ("mnsfleqto", "UL"),
        ("wypqgcfan", "RD"),
        ("vbgjkrzdu", "LD"),
        ("etiyphcsm", "DR"),
    )
    add(
        "trace rook or bishop moves from board center",
        (lambda s: s[1] + s[5] + s[7] + s[3], lambda s: s[2] + s[8] + s[6] + s[0]),
        "lzubedarq",
        "coaftbjxm",
        "xgmvnstrh",
        "rdnhakbje",
    )
    add(
        "turn immediately before or after motion",
        (lambda s, k: _robot(s, k, True), lambda s, k: _robot(s, k, False)),
        ("buxcqmniz", "LL"),
        ("rekxmfzsa", "RL"),
        ("poxgnwhta", "RR"),
        ("abumcdehi", "LR"),
    )
    add(
        "wrap from grid edges or reflect inward",
        (lambda s, k: s[{"N": 7, "E": 3, "S": 1, "W": 5}[k]], lambda s, k: s[4]),
        ("piantmksj", "N"),
        ("subnpmtav", "E"),
        ("lrzokmyfv", "S"),
        ("tarbiexus", "W"),
    )

    # Signals represented by high and low. T toggles the latch and S holds it.
    add(
        "parallel all or any gate",
        (
            lambda a, b: _mask(a, b, lambda x, y: x and y),
            lambda a, b: _mask(a, b, lambda x, y: x or y),
        ),
        ("HHLL", "HLHL"),
        ("LLHH", "LHLH"),
        ("HHLH", "LHHH"),
        ("LLLL", "HLLH"),
    )
    add(
        "detect matching or conflicting signal phases",
        (
            lambda a, b: _mask(a, b, lambda x, y: x == y),
            lambda a, b: _mask(a, b, lambda x, y: x != y),
        ),
        ("HLLL", "HLHH"),
        ("HHHL", "HLHL"),
        ("LHLL", "HHLL"),
        ("HLHL", "HLHL"),
    )
    add(
        "forward or converse implication",
        (
            lambda a, b: _mask(a, b, lambda x, y: (not x) or y),
            lambda a, b: _mask(a, b, lambda x, y: (not y) or x),
        ),
        ("HLLL", "LHLL"),
        ("LLHL", "LLLH"),
        ("HHLL", "LLHH"),
        ("HLHL", "LHLH"),
    )
    add(
        "toggle latch from opposite initial states",
        (lambda s: _toggles(False, s), lambda s: _toggles(True, s)),
        "TSTS",
        "SSTT",
        "TTTT",
        "STST",
    )

    # Stateful streams.
    add(
        "inventory currently on loan or returned",
        (lambda s: _inventory(s, True), lambda s: _inventory(s, False)),
        "+m +t -m +a +v -v",
        "+p +r +o -r -p +d",
        "+g +z -z +b -g +l",
        "+i +u +e +k -i -e",
    )
    add(
        "two slot cache with recency or arrival eviction",
        (lambda s: _cache(s, True), lambda s: _cache(s, False)),
        "kukr",
        "tatv",
        "pwpz",
        "jbje",
    )
    add(
        "recover suspended or released jobs",
        (lambda s: _jobs(s, True), lambda s: _jobs(s, False)),
        "h!a?m?p!",
        "y?l!q!o?",
        "f?g?s!t!",
        "r!k?u!n?",
    )
    add(
        "first or latest update following a reset",
        (lambda s: _register(s, False), lambda s: _register(s, True)),
        "rn!vay",
        "w!lqde",
        "!bfjc",
        "mt!ax!uo",
    )

    # Conversion between file and identifier conventions.
    add(
        "convert a title to lower or upper camel case",
        (
            lambda s: s.split()[0].lower() + s.split()[1].title(),
            lambda s: "".join(s.title().split()),
        ),
        "red fox",
        "ice cap",
        "dry air",
        "oak nut",
    )
    add(
        "alternate namespace prefix and object suffix syntax",
        (lambda s: s.replace(" ", "::"), lambda s: "::".join(reversed(s.split()))),
        "hub sun",
        "cat map",
        "arc lid",
        "jet bay",
    )
    add(
        "assign language or region emphasis to locale identifiers",
        (
            lambda s: s[:2].upper() + "-" + s[-2:].lower(),
            lambda s: s[:2].lower() + "-" + s[-2:].upper(),
        ),
        "en.GB",
        "de.AT",
        "pt.BR",
        "es.MX",
    )
    add(
        "choose outer or inner filename extension",
        (lambda s: s.split(".")[-1], lambda s: s.split(".")[-2]),
        "x.tar.bzq",
        "pin.log.zip",
        "v.doc.gzk",
        "map.txt.arc",
    )

    # Local reductions and cancellation.
    add(
        "erase adjacent doubles or opposing case pairs",
        (lambda s: _pair_cancel(s, False), lambda s: _pair_cancel(s, True)),
        "ttbBs",
        "mKkrr",
        "flLGG",
        "NNoOp",
    )
    add(
        "merge case insensitive neighbors favoring one side",
        (lambda s: _fusion(s, True), lambda s: _fusion(s, False)),
        "aAkKr",
        "ZzjMm",
        "hHsuU",
        "LoOmM",
    )
    add(
        "reduce a mixed slash pair to ascent or descent",
        (lambda s: s.replace("/^", "/"), lambda s: s.replace("^/", "^")),
        "a/^/p",
        "^/k/^",
        "/^r^/",
        "t^/^f",
    )
    add(
        "retain an isolated letter from a broken palindrome",
        (
            lambda s: "".join(
                a for a, b in zip(s[:3], s[::-1][:3], strict=True) if a != b
            ),
            lambda s: "".join(
                b for a, b in zip(s[:3], s[::-1][:3], strict=True) if a != b
            ),
        ),
        "abccbd",
        "hpmmpq",
        "rollxr",
        "ftvwtf",
    )

    # Rankings and tournament draws.
    add(
        "winner by first or last preference tally",
        (lambda s: _ballot(s, 0), lambda s: _ballot(s, -1)),
        "abc acb bac",
        "kow kwo okw",
        "zmd mzd zdm",
        "fxn nfx fnx",
    )
    add(
        "league draw by adjacency or split pots",
        (lambda s: _draw(s, True), lambda s: _draw(s, False)),
        "wmqg",
        "vpaf",
        "bxyj",
        "done",
    )
    add(
        "reduce adjacent ties to their previous or next leader",
        (
            lambda s: "".join(a for a, b in pairwise(s) if b == "="),
            lambda s: "".join(b for a, b in pairwise(s) if a == "="),
        ),
        "i=lq=v",
        "w=pe=s",
        "j=dy=b",
        "g=xa=o",
    )
    add(
        "rank finalists by ballot order or their opponents",
        (
            lambda s, k: "".join(c for c in s if c in k),
            lambda s, k: "".join(s[s.index(c) ^ 1] for c in s if c in k),
        ),
        ("ldxf", "lf"),
        ("pczr", "cz"),
        ("gomt", "ot"),
        ("bani", "bn"),
    )
    return tuple(rows)
