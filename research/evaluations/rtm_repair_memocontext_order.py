"""R7737. Two candidate operations on each of 32 compact workplace texts."""

import re


def _tag(s, remove):
    fields = s.split(":")
    fields.pop(remove)
    return ":".join(fields)


def _channel(s, muted):
    return " ".join(word[1:] for word in s.split() if (word[0] == "-") == muted)


def _choose(s, prefer_left):
    queue, off = s.split("!")
    available = [word for word in queue.split() if word != off]
    return available[0] if prefer_left else available[-1]


def _config(s, user):
    entries = dict(row.split("=") for row in s.split())
    key = "me" if user else "os"
    return entries[key] + " mode"


def _locale(s, local):
    language, countries = s.split(":")
    primary, backup = countries.split("|")
    return language.lower() + "-" + (primary if local else backup).upper()


def _theme(s, override):
    default, custom = s.split("|")
    first, second = default.split()
    return " ".join((custom, second) if override else (first, custom))


def _shift(s, after):
    status = s.split(">")
    i = next(i for i, w in enumerate(status) if w.startswith("*"))
    return status[i + 1] if after else status[i - 1]


def _mark(s, waiting):
    records = [
        word.strip("()") for word in s.split() if word.startswith("(") == waiting
    ]
    return " & ".join(records)


def _dispatch(s, flagged_first):
    names = s.split()
    ordered = sorted(names, key=lambda name: name.startswith("!") != flagged_first)
    return " then ".join(x.strip("!") for x in ordered)


def _bundle(s, item_first):
    item, flavor = s.split("+")
    return (item + " " + flavor) if item_first else (flavor + " " + item)


def _choice(s, shared):
    first, second = s.split("/")
    return next(w for w in first.split() if (w in second.split()) == shared)


def _workdays(s, from_start):
    days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    slot, span = s.split(":")
    start, end = span.split("..")
    day = (
        days[(days.index(start) + 1) % 7]
        if from_start
        else days[(days.index(end) - 1) % 7]
    )
    return day + " " + slot


def _month(s, latest):
    order = [
        "Jan",
        "Feb",
        "Mar",
        "Apr",
        "May",
        "Jun",
        "Jul",
        "Aug",
        "Sep",
        "Oct",
        "Nov",
        "Dec",
    ]
    return sorted(s.split("|"), key=order.index, reverse=latest)[0]


def _service(s, expand):
    prefix, resources = s.split(":")
    sep = "/" if expand else "."
    return sep.join([prefix] + resources.split(" "))


def _entry(s, title):
    name, group = s.split("@")
    return (group + " " + name).title() if title else (name + " " + group).title()


def _template(s, inverse):
    frame, data = s.split(":")
    values = data.split("/")
    return frame.replace("*", values[inverse])


def _strip(s, quote):
    return " ".join(w.strip("[]") for w in s.split() if w.startswith("[") == quote)


def factory() -> tuple:
    """Each family consists of four tasks with four independent records each."""
    rows = []

    def add(name, first, second, *args):
        rows.append((name, (first, second), *((s,) for s in args)))

    # Mailbox and notifications.
    add(
        "strip the mailing list tag or the thread action",
        lambda s: _tag(s, 0),
        lambda s: _tag(s, 1),
        "ops:fwd:budget",
        "lab:ask:sample",
        "art:new:poster",
        "web:fix:layout",
    )
    add(
        "digest of live channels or muted channels",
        lambda s: _channel(s, False),
        lambda s: _channel(s, True),
        "+dev -ads +lab -fun",
        "-car +job -bus +pay",
        "+sun +gym -pet -vet",
        "-map -tax +law +bar",
    )
    add(
        "make a reply alias for author or for list",
        lambda s: "to " + s.split("@")[0],
        lambda s: "to " + s.split("@")[1].split(".")[0],
        "kim@ops.org",
        "joe@dev.net",
        "ann@lab.io",
        "bob@art.co",
    )
    add(
        "select next or most recent reachable inbox",
        lambda s: _choose(s, True),
        lambda s: _choose(s, False),
        "news mail jobs!mail",
        "team chat help!team",
        "work home list!list",
        "junk item task!item",
    )

    # Workspace and application settings.
    add(
        "resolve mode from workstation or personal preferences",
        lambda s: _config(s, False),
        lambda s: _config(s, True),
        "me=dark os=pale",
        "os=safe me=fast",
        "os=warm me=cool",
        "me=live os=test",
    )
    add(
        "build locale with primary country or fallback country",
        lambda s: _locale(s, True),
        lambda s: _locale(s, False),
        "EN:us|gb",
        "FR:ca|fr",
        "ES:mx|ar",
        "DE:de|at",
    )
    add(
        "apply ink setting to foreground or background",
        lambda s: _theme(s, True),
        lambda s: _theme(s, False),
        "red sky|tan",
        "ash sea|ink",
        "sun ice|fog",
        "dew mud|oak",
    )
    add(
        "search configured sources in forward or reverse priority skipping blanks",
        lambda s: next(w for w in s.split("|") if w),
        lambda s: next(w for w in reversed(s.split("|")) if w),
        "auto||none",
        "|lite|full",
        "soft|hard|",
        "bold||thin",
    )

    # Staff directory and approval chains.
    add(
        "make a badge using given name or family name",
        lambda s: s.split(",")[0] + " " + s.split(",")[1][0] + ".",
        lambda s: s.split(",")[1] + " " + s[0] + ".",
        "Amy,Sun",
        "Jay,Kim",
        "Leo,Fox",
        "Ada,Ray",
    )
    add(
        "combine surname with current or former team",
        lambda s: s.split(":")[0] + " @" + s.split(":")[1].split(">")[1],
        lambda s: s.split(":")[0] + " @" + s.split(":")[1].split(">")[0],
        "Ali:lab>art",
        "Ian:law>tax",
        "Eva:pet>vet",
        "Tom:ops>eng",
    )
    add(
        "delegate to manager or manager of manager",
        lambda s: s.split(">")[1] + " signs",
        lambda s: s.split(">")[2] + " signs",
        "Ian>Lou>Kay",
        "Eve>May>Jim",
        "Amy>Ben>Sol",
        "Kim>Rio>Max",
    )
    add(
        "format pair of available reviewers by office or name",
        lambda s: ", ".join(x[3:] for x in sorted(s.split())),
        lambda s: ", ".join(sorted(x[3:] for x in s.split())),
        "NY:Ada LA:Joe",
        "KR:Zoe UK:Tim",
        "FR:Pam CA:Sam",
        "US:Ann AU:Vic",
    )

    # Production boards and service queues.
    add(
        "roll a highlighted ticket back or move it ahead",
        lambda s: _shift(s, False),
        lambda s: _shift(s, True),
        "plan>*make>test",
        "edit>*read>send",
        "hold>*sort>ship",
        "open>*scan>done",
    )
    add(
        "summarize blocked or available work cards",
        lambda s: _mark(s, True),
        lambda s: _mark(s, False),
        "(tag) cut sew (bag)",
        "mix (dry) (wax) dye",
        "(buy) (box) map bid",
        "run zip (fix) (log)",
    )
    add(
        "schedule flagged work first or last",
        lambda s: _dispatch(s, True),
        lambda s: _dispatch(s, False),
        "!pack mail",
        "scan !send",
        "move !copy",
        "!sort load",
    )
    add(
        "refresh pipeline check badge by stage or outcome",
        lambda s: s.partition("=")[0].title() + " check",
        lambda s: s.partition("=")[2].title() + " check",
        "unit=pass",
        "lint=warn",
        "docs=fail",
        "link=skip",
    )

    # Catalog items and ordering.
    add(
        "make a catalog name indexed by item or flavor",
        lambda s: _bundle(s, True),
        lambda s: _bundle(s, False),
        "tea+mint",
        "pie+lime",
        "jam+pear",
        "bun+milk",
    )
    add(
        "find common stock or store exclusive stock",
        lambda s: _choice(s, True),
        lambda s: _choice(s, False),
        "milk rice/rice eggs",
        "bean cake/corn bean",
        "salt herb/herb nuts",
        "tuna pear/tuna plum",
    )
    add(
        "read basket with the offered swap or keep original",
        lambda s: s.split()[0] + " " + s.split()[1].split(">")[1],
        lambda s: s.split(">")[0],
        "hot ham>yam",
        "dry tea>ale",
        "red pea>fig",
        "raw cod>eel",
    )
    add(
        "label pickup desk by shop name or order code",
        lambda s: "desk " + s.partition("#")[0],
        lambda s: "desk " + s.partition("#")[2],
        "mart#pine",
        "cafe#rose",
        "deli#fern",
        "mall#sage",
    )

    # Calendars and scheduling.
    add(
        "offer first interior or last interior day in a weekly span",
        lambda s: _workdays(s, True),
        lambda s: _workdays(s, False),
        "AM:Mon..Thu",
        "PM:Tue..Sat",
        "AM:Thu..Mon",
        "PM:Sun..Fri",
    )
    add(
        "report earlier or later of two named months",
        lambda s: _month(s, False),
        lambda s: _month(s, True),
        "May|Feb",
        "Mar|Dec",
        "Sep|Jun",
        "Jan|Oct",
    )
    add(
        "prepare venue label from floor and wing",
        lambda s: s.replace("+", " wing "),
        lambda s: " wing ".join(reversed(s.split("+"))),
        "east+blue",
        "gold+west",
        "rose+main",
        "rear+mint",
    )
    add(
        "copy topic to organizer or participant calendar",
        lambda s: s.split(">")[0] + ": " + s.split(":")[1],
        lambda s: s.split(">")[1].replace(":", ": "),
        "Jo>Al:call",
        "Ed>Bo:plan",
        "Ty>Mo:golf",
        "Li>Su:demo",
    )

    # Developer tooling.
    add(
        "construct resource locator or nested property key",
        lambda s: _service(s, True),
        lambda s: _service(s, False),
        "api:job log",
        "svc:map pin",
        "app:tab key",
        "web:doc tag",
    )
    add(
        "derive test entry with operation first or area first",
        lambda s: _entry(s, False),
        lambda s: _entry(s, True),
        "save@form",
        "load@cart",
        "edit@user",
        "show@menu",
    )
    add(
        "format a release branch or a preview branch",
        lambda s: "ship/" + s.replace(":", "-"),
        lambda s: "demo/" + s.replace(":", "-"),
        "new:form",
        "red:menu",
        "top:news",
        "map:view",
    )
    add(
        "retain a package lock or move to the candidate channel",
        lambda s: s.split("@")[0] + ":" + s.split("@")[1].split("|")[0],
        lambda s: s.split("@")[0] + ":" + s.split("|")[1],
        "ui@main|edge",
        "db@lite|full",
        "io@prod|test",
        "os@safe|next",
    )

    # Copy desk and ticket text.
    add(
        "fill a title placeholder with approved or suggested text",
        lambda s: _template(s, False),
        lambda s: _template(s, True),
        "new *:site/page",
        "* now:ship/send",
        "say *:wait/stop",
        "* day:team/play",
    )
    add(
        "build abstract from quoted words or surrounding words",
        lambda s: _strip(s, True),
        lambda s: _strip(s, False),
        "[red] hot [tea] pot",
        "sun [sea] set [air]",
        "[wet] [mud] ice box",
        "old car [new] [van]",
    )
    add(
        "format headline as a question or a declaration",
        lambda s: s.replace("_", " ").capitalize() + "?",
        lambda s: s.replace("_", " ").capitalize() + ".",
        "SAVE_NOW",
        "OPEN_MAP",
        "FIND_KEY",
        "HIDE_BAR",
    )
    add(
        "construct title label from tagged topic or tagged team",
        lambda s: re.search(r"#([a-z]+)", s)[1].title() + " news",
        lambda s: re.search(r"@([a-z]+)", s)[1].title() + " news",
        "#art @lab",
        "@ops #map",
        "#law @tax",
        "@vet #pet",
    )
    return tuple(rows)
