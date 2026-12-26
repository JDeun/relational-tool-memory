"""R7719. Independent pairs of small tools for everyday and workplace records."""

import re
from itertools import pairwise


def _change(s, late):
    first, second = s.split("|")
    shared = [stop for stop in first if stop in second]
    return shared[-1] if late else shared[0]


def _service(s, express):
    return "".join(c for c in s if c.isalpha() and c.isupper() == express)


def _exit(s, outside):
    lines = s.split("/")
    return "".join(line[-1] if outside else line[0] for line in lines)


def _open(s, mark):
    labels, first, second = s.split(":")
    return "".join(
        k for k, a, b in zip(labels, first, second, strict=True) if a == b == mark
    )


def _handover(s, end):
    return "".join(
        a if end else b for a, b in pairwise(s) if a.isupper() and b.islower()
    )


def _cover(s, relief):
    duties, subs = s.split("|")
    available = dict(pair.split(">") for pair in subs.split())
    return "".join(available.get(c, c) for c in duties) if relief else duties


def _sale(s, remaining):
    shelf, sold = s.split("-")
    return (
        "".join(c for c in shelf if c not in sold)
        if remaining
        else "".join(c for c in sold if c in shelf)
    )


def _order(s, active):
    return "".join(line[1:] for line in s.split("/") if (line[0] == "+") == active)


def _course(s, reverse):
    choice, other = s.split("~")
    if reverse:
        choice, other = other, choice
    return choice[:2] + other[-2:]


def _parcel(s, delivered):
    return "".join(
        k for k, v in zip(s[::2], s[1::2], strict=True) if (v in "=+") == delivered
    )


def _route(s, back):
    table, start = s.split(":")
    route = {edge[0]: edge[1] for edge in table.split()}
    if back:
        route = {b: a for a, b in route.items()}
    return route[start] + route[route[start]]


def _pending(s, stale):
    pending = []
    for pair in s.split():
        token = pair[0]
        if pair[1] == ":":
            pending.append(token)
        else:
            pending.remove(token)
    return pending[0] if stale else pending[-1]


def _triage(s, urgent):
    return "".join(
        code
        for status, code in re.findall(r"([!?~.])([a-z])", s)
        if (status in "!?") == urgent
    )


def _folder(s, keep):
    seen = {}
    for entry in s.split():
        if keep and entry[0] in seen:
            continue
        seen[entry[0]] = entry[-1]
    return "".join(seen.values())


def _page(s, next_page):
    tabs, selected = s.split(":")
    visible = [t for t in tabs if t.isupper()]
    delta = 1 if next_page else -1
    return visible[(visible.index(selected) + delta) % len(visible)]


def _switch(s, apply):
    tabs, closed = s.split("!")
    i = tabs.index(closed)
    return tabs[i + 1] if apply else tabs[i - 1]


def _history(s, redo):
    commands, undone = s.split("^")
    return commands[len(commands) - len(undone) - 1 + redo]


def _outline(s, children):
    return "".join(
        name
        for level, name in re.findall(r"(#+)([a-z])", s)
        if (len(level) > 1) == children
    )


def _blocks(s, front):
    result = []
    for action in s.split():
        if action[0] == "+":
            result.insert(0 if front else len(result), action[1])
        else:
            result.remove(action[1])
    return "".join(result)


def _labels(s, translated):
    dictionary, keys = s.split("/")
    table = dict(word.split("=") for word in dictionary.split())
    return "".join(table[k] for k in keys) if translated else keys


def factory() -> tuple:
    """Each row carries two implementations and four input tuples."""
    rows = []

    def add(name, first, second, *inputs):
        rows.append((name, (first, second), *((s,) for s in inputs)))

    # Commuting and transit.
    add(
        "first or last feasible transfer on inbound line",
        lambda s: _change(s, False),
        lambda s: _change(s, True),
        "RNVB|VNX",
        "DLMK|PKD",
        "JSAZ|SJY",
        "HGWC|FCH",
    )
    add(
        "express or neighborhood service stops",
        lambda s: _service(s, True),
        lambda s: _service(s, False),
        "K-r-v-B",
        "a-F-p-M",
        "L-S-o-e",
        "h-t-C-W",
    )
    add(
        "departure or arrival concourse by route leg",
        lambda s: _exit(s, False),
        lambda s: _exit(s, True),
        "rg/ky/nt",
        "fd/ei/zu",
        "sq/ua/hj",
        "lx/bv/wm",
    )
    add(
        "read ticket platform or carriage code",
        lambda s: s.partition("@")[2].split("/")[0],
        lambda s: s.split("/")[1],
        "CS@NB/WA",
        "OI@EA/FC",
        "DU@KA/JL",
        "PE@XY/RT",
    )

    # Team calendars and rota coverage.
    add(
        "shared open or blocked meeting slots",
        lambda s: _open(s, "o"),
        lambda s: _open(s, "x"),
        "ampt:ooxx:oxox",
        "endb:xxoo:xoxo",
        "fgkj:oxox:xxoo",
        "lwzy:xoxo:ooxx",
    )
    add(
        "outgoing or incoming staff at a shift boundary",
        lambda s: _handover(s, True),
        lambda s: _handover(s, False),
        "Lu+Jd",
        "Ko+St",
        "Xm+En",
        "Yp+Vf",
    )
    add(
        "publish scheduled or relief staff list",
        lambda s: _cover(s, False),
        lambda s: _cover(s, True),
        "mns|m>x s>r",
        "kda|d>u a>q",
        "jhe|h>c j>b",
        "vtw|w>i v>n",
    )
    add(
        "extract all day or timed agenda entries",
        lambda s: "".join(re.findall(r"@([a-z]+)", s)),
        lambda s: "".join(re.findall(r"~([a-z]+)", s)),
        "@off~run",
        "~eat@pic",
        "@lab~gym",
        "~vet@ski",
    )

    # Counter service and meal orders.
    add(
        "report shelf remainder or sold stock in transaction order",
        lambda s: _sale(s, True),
        lambda s: _sale(s, False),
        "bajr-rb",
        "cgtm-tg",
        "feuv-ef",
        "znxw-wx",
    )
    add(
        "accepted items or order cancellations",
        lambda s: _order(s, True),
        lambda s: _order(s, False),
        "+pi/-ry/+to/-le",
        "-so/+ki/-ve/+an",
        "+mu/+pe/-ha/-ko",
        "-te/-nu/+ji/+sa",
    )
    add(
        "combine starter and dessert from alternate menus",
        lambda s: _course(s, False),
        lambda s: _course(s, True),
        "wine~soup",
        "rice~pear",
        "tofu~lime",
        "beef~cake",
    )
    add(
        "check a list against stocked or unavailable items",
        lambda s: "".join(c for c in s.split(":")[0] if c in s.split(":")[1]),
        lambda s: "".join(c for c in s.split(":")[0] if c not in s.split(":")[1]),
        "pyde:byea",
        "nckv:nkr",
        "figh:ihm",
        "bjrs:swj",
    )

    # Parcel handling and warehouse slots.
    add(
        "completed shipments or exceptions",
        lambda s: _parcel(s, True),
        lambda s: _parcel(s, False),
        "w+a?e!d=",
        "t!v=m+q?",
        "h?u!p=g+",
        "f+k=b?j!",
    )
    add(
        "read consecutive stops on outbound or returns circuit",
        lambda s: _route(s, False),
        lambda s: _route(s, True),
        "am mp pc ca:m",
        "fg gj jn nf:f",
        "qs sv vb bq:v",
        "td dh he et:t",
    )
    add(
        "select bay from warehouse aisle or rack index",
        lambda s: s.split(".")[1] + s.split(".")[0],
        lambda s: s.split(".")[1] + s.split(".")[2],
        "N.A.W",
        "Q.B.R",
        "P.D.S",
        "E.C.G",
    )
    add(
        "copy sender or recipient postal section",
        lambda s: s.split("~")[0].split("-")[1],
        lambda s: s.split("~")[1].split("-")[1],
        "Kim-OS~Lee-JU",
        "May-GE~Kai-ND",
        "Sam-WH~Jim-AC",
        "Ann-LV~Ray-TX",
    )

    # Help desk and dispatch.
    add(
        "oldest or newest unresolved support request",
        lambda s: _pending(s, True),
        lambda s: _pending(s, False),
        "a: x: u: x.",
        "m: e: m. b:",
        "q: w: t: t.",
        "c: c. h: f:",
    )
    add(
        "immediate or deferred service tickets",
        lambda s: _triage(s, True),
        lambda s: _triage(s, False),
        "!a~l.r?g",
        "?p!q~d.x",
        ".t~c?h!w",
        "~e?k.f!m",
    )
    add(
        "route an escalation to originating or backup team",
        lambda s: s.split(">")[0].split(":")[1],
        lambda s: s.split(">")[1].split(":")[0],
        "ui:UX>IT:api",
        "db:QA>DB:bin",
        "os:HR>PR:ops",
        "py:ML>AI:bot",
    )
    add(
        "read case status at intake or after reassignment",
        lambda s: _folder(s, True),
        lambda s: _folder(s, False),
        "a:U b:A b:T a:K",
        "p:X q:G p:C q:S",
        "v:D k:I k:W v:B",
        "j:P n:R n:M j:F",
    )

    # Desktop navigation and history.
    add(
        "focus next or previous visible tab skipping hidden ones",
        lambda s: _page(s, True),
        lambda s: _page(s, False),
        "KwDyT:D",
        "PGjVr:P",
        "EoAtM:M",
        "bNJvS:J",
    )
    add(
        "focus right or left neighbor on closing a pane",
        lambda s: _switch(s, True),
        lambda s: _switch(s, False),
        "mlgt!l",
        "fhnv!n",
        "yube!u",
        "zrad!a",
    )
    add(
        "locate command to undo or redo after a rollback",
        lambda s: _history(s, False),
        lambda s: _history(s, True),
        "xprq^q",
        "tgwm^wm",
        "nsua^a",
        "oykf^kf",
    )
    add(
        "expand profile or workspace placeholder in a shortcut",
        lambda s: s.replace("@", "home"),
        lambda s: s.replace("@", "work"),
        "@/tmp",
        "@/src",
        "@/out",
        "@/doc",
    )

    # Editorial and publishing.
    add(
        "collect section or subsection markers in reading order",
        lambda s: _outline(s, False),
        lambda s: _outline(s, True),
        "#a##c#f##h",
        "#w#n##s##p",
        "#e##r##d#t",
        "#b##j#z##u",
    )
    add(
        "accept or reject tracked replacements",
        lambda s: re.sub(r"\[([a-z]+)\|([a-z]+)\]", r"\2", s),
        lambda s: re.sub(r"\[([a-z]+)\|([a-z]+)\]", r"\1", s),
        "[b|c]ats",
        "f[ee|oo]d",
        "[sh|pl]ay",
        "g[ol|ri]d",
    )
    add(
        "convert citation into author or publication tag",
        lambda s: "[" + s.split("@")[0] + "]",
        lambda s: "[" + s.split("@")[1] + "]",
        "Jo@NY",
        "Li@LA",
        "Al@UK",
        "Su@IN",
    )
    add(
        "choose draft or published title slug",
        lambda s: s.split("|")[0].lower().replace(" ", "-"),
        lambda s: s.split("|")[1].lower().replace(" ", "-"),
        "A Pin|B Box",
        "C Mug|D Hat",
        "E Bag|F Ski",
        "G Pen|H Key",
    )

    # UI construction and local software tools.
    add(
        "prepend or append widgets before removing obsolete ones",
        lambda s: _blocks(s, True),
        lambda s: _blocks(s, False),
        "+a +m -a +q",
        "+k +t +f -t",
        "+j +u +x -x",
        "+z +y -y +l",
    )
    add(
        "map display strings or keep localization keys",
        lambda s: _labels(s, True),
        lambda s: _labels(s, False),
        "a=z b=k/ab",
        "f=n d=v/df",
        "r=x c=l/rc",
        "h=m q=i/qh",
    )
    add(
        "rename file using explicit prefix or suffix template",
        lambda s: s.split(":")[0] + "_" + s.split(":")[1],
        lambda s: s.split(":")[1] + "_" + s.split(":")[0],
        "raw:img",
        "tmp:vid",
        "alt:map",
        "pub:web",
    )
    add(
        "read primary or alternate binding for an editor command",
        lambda s: s.split("=")[1].split(",")[0],
        lambda s: s.split(",")[1],
        "save=C-s,M-z",
        "open=M-o,C-f",
        "copy=C-c,M-y",
        "find=M-g,C-r",
    )
    return tuple(rows)
