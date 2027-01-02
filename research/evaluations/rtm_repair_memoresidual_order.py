"""R7753. Paired symbolic tools over short, self-contained workflow records."""

from collections import Counter
from pathlib import PurePosixPath


def _attendee(s, repeat):
    counts = Counter(s.split("+"))
    return next(name for name, n in counts.items() if (n > 1) == repeat) + " in"


def _partners(s, newest):
    first, second = [p.split("/") for p in s.split(";")]
    common = next(person for person in first if person in second)
    partner = next(
        person for person in (second if newest else first) if person != common
    )
    return common + " & " + partner


def _escort(s, clockwise):
    seats = s.split()
    i = next(index for index, seat in enumerate(seats) if seat.startswith("*"))
    return seats[i][1:] + " + " + seats[(i + clockwise) % len(seats)]


def _desk(s, group):
    entries = [item.split(":") for item in s.split()]
    return " ".join(row[0] for row in sorted(entries, key=lambda row: row[group]))


def _index(s, tail):
    article, subject = s.split("_")
    return subject + ", " + article if tail else article + ": " + subject


def _loan(s, forward):
    title, readers = s.split(":")
    waiting = readers.split(">")
    return title + " for " + (waiting[1] if forward else waiting[0])


def _shelf(s, with_alias):
    category, book = s.split("/")
    label, alias = book.split("=")
    return category + "-" + (alias if with_alias else label)


def _author(s, surname_first):
    first, last, title = s.replace(":", " ").split()
    primary, short = (last, first) if surname_first else (first, last)
    return primary + " " + short[0] + ". " + title


def _jobs(s, after):
    pipeline = s.split(">")
    k = pipeline.index("skip")
    return "run " + pipeline[k + after]


def _target(s, retry):
    runners = s.split(",")
    name, _ = next(item.split(":") for item in runners if item.endswith("err") == retry)
    return "job " + name


def _package(s, local):
    name, branch = s.split("#")
    return (name + "@" + branch) if local else (branch + "/" + name)


def _identifier(s, basename):
    file = PurePosixPath(s)
    short = file.stem if basename else file.parent.name
    return short.replace("-", "_").upper() + "_ID"


def _grid(s, row):
    a, b = s.split("|")
    x, y = a.split("/")
    z, _ = b.split("/")
    return x + " " + (y if row else z)


def _missing(s, blanks):
    header, row = [part.split(",") for part in s.split(":")]
    return ",".join(
        key for key, v in zip(header, row, strict=True) if (v == "_") == blanks
    )


def _quote(s, key):
    option, aliases = s.split("=")
    return option + " " + aliases.split("/")[key]


def _flatten(s, prefix):
    start, middle, end = s.split(".")
    return "_".join((start, middle) if prefix else (middle, end))


def _baggage(s, stopover):
    start, via, end = s.split(">")
    return start + "/" + (via if stopover else end)


def _shuttle(s, arrive):
    gate, route = s.split(":")
    direction = route.split("-")[arrive]
    return direction + " " + gate


def _fare(s, extra):
    cabin, perks = s.split(":")
    luggage, meal = perks.split("+")
    return cabin + " " + (meal if extra else luggage)


def _platform(s, delay):
    path = s.split()
    station = next(stop[1:] for stop in path if stop.startswith("!" if delay else "+"))
    return "train " + station


def _stock(s, carry):
    shelf, replacement = s.split("/")
    pairs = shelf.split()
    pairs[carry] = replacement
    return " ".join(pairs)


def _fresh(s, clearance):
    dated, fresh = [part.split() for part in s.split("|")]
    item = next(item for item in dated if (item in fresh) == clearance)
    return item + " sale"


def _cart(s, voucher):
    code, basket = s.split("=")
    return " ".join(word for word in basket.split() if (word[0] == code) == voucher)


def _sort(s, pinned):
    words = s.split()
    if not pinned:
        return " ".join(sorted(word.strip("*") for word in words))
    return " ".join(
        w.strip("*") for w in sorted(words, key=lambda word: not word.startswith("*"))
    )


def _file(s, contact):
    artist, stem = s.split(":")
    return stem + "-" + artist if contact else artist + "-" + stem


def _layers(s, top):
    visible = [word for word in s.split("/") if not word.startswith("-")]
    return visible[-1 if top else 0] + " layer"


def _clip(s, retreat):
    track, cut = s.split("/")
    clips = track.split()
    return "play " + clips[clips.index(cut) + retreat]


def _notice(s, section):
    category, labels = s.split(":")
    return labels.split("|")[section] + " " + category


def _address(s, ticket):
    user, region, issue = s.split("/")
    return user + "#" + issue if ticket else user + "@" + region


def _summary(s, first):
    body, topic = s.split("~")
    left, right = body.split()
    return (left if first else right) + " " + topic


def _mirror(s, undo):
    rename, local = s.split(";")
    old, new = rename.split(">")
    return local.replace(new, old) if undo else local.replace(old, new)


def factory() -> tuple:
    """Four tasks per family. Inputs alternate old and current for each tool."""
    rows = []

    def add(name, a, b, *inputs):
        rows.append(("ro " + name, (a, b), *((x,) for x in inputs)))

    # Conferences and seating.
    add(
        "match returning visitor or first arrival to check in",
        lambda s: _attendee(s, True),
        lambda s: _attendee(s, False),
        "Eve+Kim+Eve",
        "Sam+Joe+Joe",
        "Ari+Ari+Mel",
        "Kay+Lou+Kay",
    )
    add(
        "contact previous or next partner of the common speaker",
        lambda s: _partners(s, False),
        lambda s: _partners(s, True),
        "Ada/Fox;Fox/Ken",
        "Sue/Tim;May/Sue",
        "Jim/Ben;Ora/Ben",
        "Lou/Meg;Lou/Zoe",
    )
    add(
        "pair the host with clockwise or counterclockwise seat",
        lambda s: _escort(s, 1),
        lambda s: _escort(s, -1),
        "Leo *Uma Guy",
        "*Pia Kim Art",
        "Ray Ava *Eli",
        "Mia *Bob Ian",
    )
    add(
        "print desk register by guest or track",
        lambda s: _desk(s, 0),
        lambda s: _desk(s, 1),
        "Amy:talk Joe:demo",
        "Zoe:art Sam:lab",
        "Dan:expo Eva:art",
        "Tom:film Ada:music",
    )

    # Library catalogue and loans.
    add(
        "index or display title with leading article",
        lambda s: _index(s, True),
        lambda s: _index(s, False),
        "The_Oak",
        "The_Sea",
        "The_Art",
        "The_Sky",
    )
    add(
        "notify borrower at checkout or at handoff",
        lambda s: _loan(s, False),
        lambda s: _loan(s, True),
        "Fox:Lee>Dan",
        "Art:Uma>Sam",
        "Oak:Amy>Ben",
        "New:Max>Ada",
    )
    add(
        "print local or union catalogue label",
        lambda s: _shelf(s, False),
        lambda s: _shelf(s, True),
        "art/ink=pen",
        "law/act=tax",
        "lit/ode=poe",
        "bio/cat=pet",
    )
    add(
        "short citation under surname or given name",
        lambda s: _author(s, True),
        lambda s: _author(s, False),
        "Ada Sun:Web",
        "Ian May:Art",
        "Leo Fox:Air",
        "Sue Lee:Tea",
    )

    # Automation and project labels.
    add(
        "resume just before or after skipped pipeline step",
        lambda s: _jobs(s, -1),
        lambda s: _jobs(s, 1),
        "plan>skip>test",
        "pull>skip>push",
        "read>skip>edit",
        "load>skip>save",
    )
    add(
        "select retry target or healthy control from runner states",
        lambda s: _target(s, True),
        lambda s: _target(s, False),
        "web:ok,api:err",
        "dbs:err,git:ok",
        "app:ok,cdn:err",
        "bot:err,lab:ok",
    )
    add(
        "name a package revision or its branch directory",
        lambda s: _package(s, True),
        lambda s: _package(s, False),
        "maps#main",
        "auth#edge",
        "core#demo",
        "view#test",
    )
    add(
        "derive identifier from module or parent directory",
        lambda s: _identifier(s, True),
        lambda s: _identifier(s, False),
        "menu/list.py",
        "tabs/user.js",
        "disk/file.rs",
        "sale/cart.go",
    )

    # Spreadsheet and import tools.
    add(
        "copy first row or first column from compact grid",
        lambda s: _grid(s, True),
        lambda s: _grid(s, False),
        "red/sky|sea/sun",
        "new/hat|bag/toy",
        "raw/egg|ham/pie",
        "big/box|jar/lid",
    )
    add(
        "export blank or supplied column headers",
        lambda s: _missing(s, True),
        lambda s: _missing(s, False),
        "id,to,cc,by:_,x,y,_",
        "en,fr,es,de:a,_,_,b",
        "uk,eu,us,ca:k,_,s,_",
        "os,ip,db,ui:_,_,a,b",
    )
    add(
        "label a form field with code or human alias",
        lambda s: _quote(s, 0),
        lambda s: _quote(s, 1),
        "ref=sku/tag",
        "net=url/web",
        "pay=tax/fee",
        "key=uid/who",
    )
    add(
        "retain leading or trailing scope on flattening",
        lambda s: _flatten(s, True),
        lambda s: _flatten(s, False),
        "app.tab.key",
        "web.log.day",
        "sys.api.run",
        "dev.job.out",
    )

    # Airports and station announcements.
    add(
        "tag a bag through to destination or first transfer",
        lambda s: _baggage(s, False),
        lambda s: _baggage(s, True),
        "SFO>SEA>YVR",
        "ICN>NRT>LAX",
        "FRA>VIE>ATH",
        "LHR>DOH>SYD",
    )
    add(
        "dispatch a shuttle to pick up or drop off",
        lambda s: _shuttle(s, 0),
        lambda s: _shuttle(s, 1),
        "west:inn-spa",
        "east:bay-jet",
        "road:bus-car",
        "park:van-cab",
    )
    add(
        "print fare with luggage allowance or meal service",
        lambda s: _fare(s, False),
        lambda s: _fare(s, True),
        "eco:bag+tea",
        "biz:kit+pie",
        "std:box+jam",
        "vip:pet+ham",
    )
    add(
        "announce delayed or ready train by code",
        lambda s: _platform(s, True),
        lambda s: _platform(s, False),
        "!oak +elm",
        "+sky !bay",
        "+sea !sun",
        "!ice +ash",
    )

    # Store merchandising.
    add(
        "replace shelf leader or companion product",
        lambda s: _stock(s, 0),
        lambda s: _stock(s, 1),
        "tea mug/cup",
        "egg pie/ham",
        "pen pad/ink",
        "bag hat/tie",
    )
    add(
        "discount an item carried over or removed from new list",
        lambda s: _fresh(s, True),
        lambda s: _fresh(s, False),
        "jam tea|pie jam",
        "soy oat|oat rye",
        "fig nut|fig pea",
        "oil egg|ham egg",
    )
    add(
        "separate coupon matching products from exclusions",
        lambda s: _cart(s, True),
        lambda s: _cart(s, False),
        "b=bag tin bun cup",
        "p=hat pin pen box",
        "s=sky sea tea jam",
        "m=pie mug tea mat",
    )
    add(
        "lay out featured item first or list by product name",
        lambda s: _sort(s, True),
        lambda s: _sort(s, False),
        "bag *tea",
        "*sun cap",
        "pin *wax",
        "*jet car",
    )

    # Media files and compositing.
    add(
        "catalogue media by artist or by clip name",
        lambda s: _file(s, False),
        lambda s: _file(s, True),
        "Kim:Dawn",
        "Sam:Moon",
        "Joe:Wave",
        "Zoe:Echo",
    )
    add(
        "choose highest or lowest visible layer",
        lambda s: _layers(s, True),
        lambda s: _layers(s, False),
        "sun/-air/sky",
        "-sea/ink/fog",
        "mud/ice/-dew",
        "bay/-arc/oak",
    )
    add(
        "cue segment before or after a cut",
        lambda s: _clip(s, -1),
        lambda s: _clip(s, 1),
        "sky bay ice/bay",
        "box jet car/jet",
        "sea sun air/sun",
        "map art pen/art",
    )
    add(
        "route caption to venue or online audience",
        lambda s: _notice(s, 0),
        lambda s: _notice(s, 1),
        "show:hall|site",
        "play:seat|feed",
        "news:home|chat",
        "demo:room|live",
    )

    # Support and editorial workflows.
    add(
        "address an account by regional team or ticket",
        lambda s: _address(s, False),
        lambda s: _address(s, True),
        "max/usa/map",
        "eve/eur/job",
        "pat/gbr/kit",
        "joy/aus/bug",
    )
    add(
        "form ticket summary from cause or impact keyword",
        lambda s: _summary(s, True),
        lambda s: _summary(s, False),
        "disk wait~time",
        "link down~test",
        "flow lost~data",
        "mail loop~case",
    )
    add(
        "propagate an alias rename or undo it across both fields",
        lambda s: _mirror(s, False),
        lambda s: _mirror(s, True),
        "id>to;id:to",
        "en>fr;fr/en",
        "eu>us;eu.us",
        "ox>az;az-ox",
    )
    add(
        "parse personal to-do or team to-do from inline brief",
        lambda s: "me: " + s.split(" & ")[0],
        lambda s: "us: " + s.split(" & ")[1],
        "sort & wrap",
        "book & plan",
        "scan & mail",
        "read & edit",
    )
    return tuple(rows)
