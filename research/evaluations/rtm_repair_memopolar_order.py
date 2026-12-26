"""R7704. Local string tools for common development and operations records."""

import re
import shlex
from pathlib import PurePosixPath
from urllib.parse import parse_qsl, urlsplit


def _query(s, by_value):
    return "".join(k for k, _ in sorted(parse_qsl(s), key=lambda pair: pair[by_value]))


def _parts(s, strip_query):
    req = urlsplit(s)
    return (
        req._replace(query="").geturl()
        if strip_query
        else req._replace(fragment="").geturl()
    )


def _merge(s, incoming):
    a, b = (dict(pair.split("=") for pair in row.split()) for row in s.split("/"))
    result = a | b if incoming else b | a
    return "".join(result[key] for key in sorted(result))


def _expand(s, recursive):
    config = dict(pair.split("=") for pair in s.split())
    value = config["x"]
    visited = set()
    while value.startswith("$"):
        if value in visited:
            raise ValueError("Cyclic setting reference")
        visited.add(value)
        value = config[value[1:]]
        if not recursive:
            break
    return value


def _patched(s, forward):
    return "".join(p[1:] for p in s.split() if p[0] != ("-" if forward else "+"))


def _stream(s, severe):
    return "".join(word[2:] for word in s.split() if (word[0] in "EW") == severe)


def _flag(s, after):
    words = shlex.split(s)
    at = words.index("--")
    return ",".join(words[at + 1 :] if after else words[:at])


def _graph(s, depth):
    edges = [tuple(pair) for pair in s.split()]
    queue = [edges[0][0]]
    seen = []
    while queue:
        head = queue.pop(0)
        if head in seen:
            continue
        seen.append(head)
        children = [child for parent, child in edges if parent == head]
        queue = children + queue if depth else queue + children
    return "".join(seen)


def _neighbors(s, key, outbound):
    return "".join(edge[outbound] for edge in s.split() if edge[not outbound] == key)


def _edges(s, roots):
    pairs = s.split()
    src = [p[0] for p in pairs]
    dst = [p[-1] for p in pairs]
    return "".join(sorted(set(src) - set(dst) if roots else set(dst) - set(src)))


def factory() -> tuple:
    """Four tasks per family. No tool performs I/O or invokes a command."""
    rows = []

    def add(name, a, b, *inputs):
        rows.append(
            (name, (a, b), *((s,) if isinstance(s, str) else s for s in inputs))
        )

    # URL routing.
    add(
        "extract service name or URL route",
        lambda s: urlsplit(s).hostname.split(".")[0],
        lambda s: urlsplit(s).path[1:],
        "//api.dev/get",
        "//cdn.io/img",
        "//app.co/run",
        "//lab.it/log",
    )
    add(
        "canonical query keys by field or value",
        lambda s: _query(s, 0),
        lambda s: _query(s, 1),
        "c=a&a=z&b=d",
        "m=t&k=u&q=f",
        "v=b&s=n&t=g",
        "p=j&d=k&n=r",
    )
    add(
        "drop URL query or fragment only",
        lambda s: _parts(s, True),
        lambda s: _parts(s, False),
        "/ui?en#up",
        "/db?ro#id",
        "/os?rc#go",
        "/ai?qa#ml",
    )
    add(
        "resolve endpoint in package or resource namespace",
        lambda s, k: str(PurePosixPath(s).parent / k),
        lambda s, k: str(PurePosixPath("/") / PurePosixPath(s).name / k),
        ("/a/b", "x"),
        ("/n/e", "w"),
        ("/m/y", "z"),
        ("/q/c", "l"),
    )

    # File and module naming.
    add(
        "derive module stem or enclosing package name",
        lambda s: PurePosixPath(s).stem,
        lambda s: PurePosixPath(s).parent.name,
        "net/dns.py",
        "sys/cpu.rs",
        "cmd/cli.go",
        "doc/faq.md",
    )
    add(
        "preserve or flatten namespace for package exports",
        lambda s: s.replace(".", "/"),
        lambda s: s.replace(".", "_"),
        "ui.web",
        "io.map",
        "db.sql",
        "tx.out",
    )
    add(
        "relocate artifact by build target or project",
        lambda s: s.replace("@", "/") + ".o",
        lambda s: "/".join(reversed(s.split("@"))) + ".o",
        "lib@arm",
        "run@mac",
        "kit@win",
        "sys@dev",
    )
    add(
        "add backup marker to stem or extension",
        lambda s: str(PurePosixPath(s).with_suffix(".bak" + PurePosixPath(s).suffix)),
        lambda s: s + ".bak",
        "db.ini",
        "ui.css",
        "wk.log",
        "os.cfg",
    )

    # Configuration and environment resolution.
    add(
        "compose layered settings with conflict precedence",
        lambda s: _merge(s, False),
        lambda s: _merge(s, True),
        "a=q b=m/b=o c=x",
        "c=p a=b/a=w b=r",
        "t=y a=f/s=h t=j",
        "d=f k=a/h=l k=u",
    )
    add(
        "expand config references once or recursively",
        lambda s: _expand(s, False),
        lambda s: _expand(s, True),
        "x=$a a=$b b=fr",
        "d=us x=$c c=$d",
        "e=$f f=jp x=$e",
        "x=$m j=mx m=$j",
    )
    add(
        "select included or excluded service flags",
        lambda s: "".join(k for k, v in parse_qsl(s) if v == "on"),
        lambda s: "".join(k for k, v in parse_qsl(s) if v == "no"),
        "a=on&n=no",
        "k=no&w=on",
        "r=no&f=on",
        "m=on&y=no",
    )
    add(
        "normalize setting name for uppercase or lowercase environment",
        lambda s: s.split(":")[0].upper() + "=" + s.split(":")[1],
        lambda s: s.lower().replace(":", "="),
        "sys:dev",
        "cfg:hot",
        "job:run",
        "log:err",
    )

    # Review, patches and release management.
    add(
        "replay an inline patch forward or backward",
        lambda s: _patched(s, True),
        lambda s: _patched(s, False),
        "=r -u +a =n",
        "-c +s =a =t",
        "=b =a +g -t",
        "+t -r =e =d",
    )
    add(
        "extract source or target on a merge request",
        lambda s: s.split("->")[0].split(":")[1],
        lambda s: s.split("->")[1].split(":")[1],
        "a:fix->b:dev",
        "ci:new->io:old",
        "x:tmp->y:rel",
        "lab:hot->app:web",
    )
    add(
        "collapse ticket scope to project or owner",
        lambda s: s.partition("/")[0] + ":" + s.split(":")[1],
        lambda s: s.partition("/")[2],
        "ui/jo:fix",
        "os/ka:new",
        "db/bo:log",
        "qa/su:doc",
    )
    add(
        "parse starred or checked out topic",
        lambda s: re.search(r"\*([a-z]+)", s)[1],
        lambda s: re.search(r"@([a-z]+)", s)[1],
        "*api @lib",
        "@log *run",
        "*src @kit",
        "@mac *web",
    )

    # Log filtering and telemetry.
    add(
        "split diagnostic events by severity band",
        lambda s: _stream(s, True),
        lambda s: _stream(s, False),
        "I:u E:a D:n W:g",
        "E:r W:y I:j D:q",
        "D:h W:s E:v I:p",
        "W:c D:e I:t E:w",
    )
    add(
        "parse unit or status from a service log line",
        lambda s: s.split("[")[0],
        lambda s: s.split("]")[1],
        "api[in]bad",
        "sys[out]run",
        "cdn[uk]hit",
        "job[x]end",
    )
    add(
        "mask caller or host in an event address",
        lambda s: "***@" + s.split("@")[1],
        lambda s: s.split("@")[0] + "@***",
        "ann@box",
        "max@lab",
        "kai@dev",
        "kim@ops",
    )
    add(
        "extract logger names for the start or end of spans",
        lambda s: "".join(re.findall(r"([a-z])\{", s)),
        lambda s: "".join(re.findall(r"\}([a-z])", s)),
        "a{p{}p}a",
        "q{m{}m}q",
        "b{t{}t}b",
        "s{y{}y}s",
    )

    # Command line tokenization, no execution.
    add(
        "take worker arguments before or after option boundary",
        lambda s: _flag(s, False),
        lambda s: _flag(s, True),
        "do up -- go on",
        "ls in -- cp to",
        "rm of -- mv at",
        "pk db -- ci ui",
    )
    add(
        "decode quoted file or quoted project",
        lambda s: shlex.split(s)[0],
        lambda s: shlex.split(s)[1],
        '"a b" "x y"',
        '"u v" "t r"',
        '"p i" "w z"',
        '"s c" "g n"',
    )
    add(
        "report bundled short switches or named option initials",
        lambda s: s.split()[0][1:],
        lambda s: "".join(word[2] for word in s.split()[1:]),
        "-qt --fast --log",
        "-az --map --out",
        "-gx --dev --run",
        "-iv --test --ui",
    )
    add(
        "parse redirected input or output file",
        lambda s: re.search(r"<([a-z]+)", s)[1],
        lambda s: re.search(r">([a-z]+)", s)[1],
        "f <raw >bin",
        "g >obj <src",
        "q <txt >pdf",
        "m >csv <log",
    )

    # Dependency manifests.
    add(
        "list dependencies depth first or breadth first",
        lambda s: _graph(s, True),
        lambda s: _graph(s, False),
        "ab ac bd",
        "tx xz ty",
        "mq ml qa",
        "fd dc fu",
    )
    add(
        "read direct dependencies or downstream users",
        lambda s, k: _neighbors(s, k, True),
        lambda s, k: _neighbors(s, k, False),
        ("pa ob ba aq aw", "a"),
        ("hd dw yd dz", "d"),
        ("gk kt hk ks", "k"),
        ("vm mk jm mp", "m"),
    )
    add(
        "frontier of dependency roots or terminal components",
        lambda s: _edges(s, True),
        lambda s: _edges(s, False),
        "uv vm kq",
        "ae ey cb",
        "ng hk gr",
        "lo ip ot",
    )
    add(
        "resolve import alias or source module",
        lambda s: s.partition(" as ")[2],
        lambda s: s.partition(" as ")[0].split(".")[-1],
        "net.url as uri",
        "db.row as rec",
        "ui.nav as bar",
        "os.env as cfg",
    )

    # Documentation and markup processing.
    add(
        "unwrap link caption or relative destination",
        lambda s: s[1 : s.index("]")],
        lambda s: s[s.index("(") + 1 : -1],
        "[Run](cli)",
        "[Map](geo)",
        "[Key](ref)",
        "[Log](out)",
    )
    add(
        "read inline code or emphasized term",
        lambda s: s.split("`")[1],
        lambda s: s.split("*")[1],
        "use `tar` *zip*",
        "try *get* `put`",
        "*hot* or `new`",
        "`dir` vs *pwd*",
    )
    add(
        "list finished or open checklist items",
        lambda s: "".join(re.findall(r"\[x\]([a-z])", s)),
        lambda s: "".join(re.findall(r"\[ \]([a-z])", s)),
        "[x]a[ ]m[ ]s[x]r",
        "[ ]v[x]b[x]t[ ]c",
        "[x]g[x]k[ ]j[ ]l",
        "[ ]u[ ]o[x]z[x]y",
    )
    add(
        "render table row by header keys or sample values",
        lambda s: "|".join(pair.split(":")[0] for pair in s.split()),
        lambda s: "|".join(pair.split(":")[1] for pair in s.split()),
        "id:xy db:us",
        "os:ui ip:uk",
        "to:jo cc:sy",
        "in:ca io:rw",
    )
    return tuple(rows)
