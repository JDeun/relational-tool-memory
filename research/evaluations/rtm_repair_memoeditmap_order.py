"""R7771. String-only tools for CLI arguments, configs and development records."""

import shlex
from fnmatch import fnmatchcase
from pathlib import PurePosixPath


def _option(text, split):
    key, value = text.split("=")
    return "--" + key + (" " if split else "=") + value


def _flags(text, canonical):
    flags = text.removeprefix("-")
    return " ".join("-" + f for f in (sorted(flags) if canonical else flags))


def _folder_pair(text, pull):
    src, dst = text.split("->")
    return "sync " + (dst + " " + src if pull else src + " " + dst)


def _filter(text, switches):
    return " ".join(t for t in shlex.split(text) if t.startswith("-") == switches)


def _bridge(text, sink):
    stages = text.split("|")
    names = [shlex.split(s)[0] for s in stages]
    return " | ".join(names[1:] if sink else names[:-1])


def _task(text, module):
    tool, scope, target = text.split(":")
    return tool + " " + (scope + ":" + target if module else target + ":" + scope)


def _match(text, keep):
    pattern, names = text.split(":")
    return next(item for item in names.split() if fnmatchcase(item, pattern) == keep)


def _shadow(text, variant):
    p = PurePosixPath(text)
    return p.stem + "." + variant + p.suffix


def _outside(text, drop_root):
    root, middle, leaf = PurePosixPath(text).parts
    return str(PurePosixPath(middle if drop_root else root, leaf))


def _config(text, scoped):
    path, value = text.split("=")
    key = path.replace(".", "_").upper() if scoped else path.replace(".", "-")
    return key + "=" + value


def _priority(text, local):
    # The star marks the user's setting. The other assignment is inherited.
    name, values = text.split("=")
    candidate = next(v for v in values.split(",") if v.startswith("*") == local)
    return name + "=" + candidate.strip("*")


def _features(text, active):
    return ",".join(w[1:] for w in text.split() if w.startswith("+") == active)


def _overlay(text, last):
    # The sorted key order is fixed. Only duplicate-key resolution differs.
    entries = [pair.split(":") for pair in text.split()]
    config = dict(entries if last else reversed(entries))
    return " ".join(k + "=" + config[k] for k in sorted(config))


def _wrap(text, left):
    parts = text.split("-", 1) if left else text.rsplit("-", 1)
    return " / ".join(parts)


def _terms(text, front):
    words = text.split("+")
    first, last = words[0], words[-1]
    return (first + "-" + words[1]) if front else (words[1] + "-" + last)


def _trail(text, before):
    lines = text.split(":")
    i = lines.index("ERR")
    return " ".join(lines[i - 1 : i + 1] if before else lines[i : i + 2])


def _frequency(text, most):
    words = text.split(",")
    return "tag=" + (max if most else min)(dict.fromkeys(words), key=words.count)


def _span(text, open_event):
    start, end = text.split("/")
    a, b = start.split(">")
    c, d = end.split("<")
    return " ".join((a, b) if open_event else (c, d))


def _redact(text, user):
    team, host = text.split("@")
    return "*** on " + host if user else team + " on ***"


def _tabulate(text, column):
    cells = [line.split(",") for line in text.split("/")]
    order = zip(*cells, strict=True) if column else cells
    return ";".join(",".join(row) for row in order)


def _sort(text, by_value):
    records = [row.split("=") for row in text.split(",")]
    return ",".join(
        k + "=" + v for k, v in sorted(records, key=lambda pair: pair[by_value])
    )


def _impute(text, backfill):
    values = text.split(",")
    k = values.index("?")
    values[k] = values[k + 1 if backfill else k - 1]
    return ",".join(values)


def _row(text, reject):
    records = [r.split(":") for r in text.split(";")]
    return "row " + ",".join(
        row for row, status in records if (status == "no") == reject
    )


def _hunk(text, right):
    fields = text.split(" ")
    return " ".join(
        field[1:] for field in fields if field[0] in ("=+" if right else "=-")
    )


def _pair(text, position):
    branches, component = text.split(":")
    change = branches.split("..")
    return change[position] + "/" + component


def _stage(text, final):
    order = text.split(">")
    k = order.index("test")
    return " + ".join(order[k : k + 2] if final else order[k - 1 : k + 1])


def _restore(text, staged):
    files = text.split("/")
    return " ".join(f[1:] for f in files if f.startswith("*") == staged)


def factory() -> tuple:
    """Four tasks per family. Commands are rendered as text and never executed."""
    rows = []

    def add(name, first, second, *args):
        rows.append(("eo " + name, (first, second), *((arg,) for arg in args)))

    # CLI serialization.
    add(
        "long flag with separate or attached argument",
        lambda s: _option(s, True),
        lambda s: _option(s, False),
        "mode=fast",
        "host=prod",
        "user=alex",
        "root=logs",
    )
    add(
        "split bundled flags with original or canonical order",
        lambda s: _flags(s, False),
        lambda s: _flags(s, True),
        "-vqn",
        "-xzf",
        "-lah",
        "-rsi",
    )
    add(
        "push or pull between paired folders",
        lambda s: _folder_pair(s, False),
        lambda s: _folder_pair(s, True),
        "src->dst",
        "dev->lab",
        "cdn->web",
        "tmp->out",
    )
    add(
        "run fallback on failure or continue on success",
        lambda s: s.replace(",", " || "),
        lambda s: s.replace(",", " && "),
        "lint,test",
        "pull,make",
        "pack,ship",
        "load,save",
    )

    # CLI parsing, quoting and dispatch.
    add(
        "keep switches or operand tokens",
        lambda s: _filter(s, True),
        lambda s: _filter(s, False),
        "-qa eng -vf usa",
        "dbs -pr -hx eur",
        "-tf -xz gbr log",
        "app -la ger -sq",
    )
    add(
        "read upstream or downstream command pair",
        lambda s: _bridge(s, False),
        lambda s: _bridge(s, True),
        "cat f|sed|tee g",
        "git log|awk|fmt",
        "cut x|awk|tee y",
        "seq|rev|cat",
    )
    add(
        "quote the path for literal or interpolated use",
        lambda s: "'" + s + "'",
        lambda s: '"' + s + '"',
        "my dir/a",
        "qa box/s",
        "ui app/b",
        "io log/x",
    )
    add(
        "dispatch script with scope or action first",
        lambda s: _task(s, True),
        lambda s: _task(s, False),
        "run:web:lint",
        "run:app:test",
        "run:lib:pack",
        "run:doc:html",
    )

    # Module paths and file selection.
    add(
        "emit dotted import or extensionless path",
        lambda s: ".".join(PurePosixPath(s).with_suffix("").parts),
        lambda s: str(PurePosixPath(s).with_suffix("")),
        "app/cart.py",
        "lib/user.py",
        "web/form.py",
        "pkg/core.py",
    )
    add(
        "select file matching or excluded by glob",
        lambda s: _match(s, True),
        lambda s: _match(s, False),
        "*.ts:job.ts web.js",
        "*.js:kit.ts app.js",
        "*.py:run.py lib.rs",
        "*.md:doc.go map.md",
    )
    add(
        "derive spec file or mock file for a module",
        lambda s: _shadow(s, "spec"),
        lambda s: _shadow(s, "mock"),
        "ui/tab.ts",
        "web/map.js",
        "src/run.py",
        "os/net.rs",
    )
    add(
        "remove package root or flatten nested folder",
        lambda s: _outside(s, True),
        lambda s: _outside(s, False),
        "src/lib/cli",
        "doc/web/faq",
        "tmp/log/api",
        "app/bin/job",
    )

    # Configuration precedence.
    add(
        "convert dotted setting to env or dashed flag format",
        lambda s: _config(s, True),
        lambda s: _config(s, False),
        "app.log=off",
        "web.dev=yes",
        "sys.tmp=ram",
        "job.run=now",
    )
    add(
        "resolve personal or inherited profile value",
        lambda s: _priority(s, True),
        lambda s: _priority(s, False),
        "font=*mono,sans",
        "mode=safe,*fast",
        "site=west,*east",
        "team=*blue,gold",
    )
    add(
        "export feature allowlist or denylist",
        lambda s: _features(s, True),
        lambda s: _features(s, False),
        "+ui -ip +db -os",
        "-us +fr +de -uk",
        "-io -fs +mq +vm",
        "+ad +ml -ar -vr",
    )
    add(
        "resolve duplicated options before stable export",
        lambda s: _overlay(s, False),
        lambda s: _overlay(s, True),
        "db:a io:b db:c",
        "ui:k os:p ui:v",
        "en:t en:z fr:m",
        "ip:u fs:f fs:r",
    )

    # Name conversion and labels.
    add(
        "normalize official or fallback header alias",
        lambda s: s.split("=")[0].lower().replace("_", "-"),
        lambda s: s.split("=")[1].lower().replace("_", "-"),
        "API_KEY=API_TAG",
        "LOG_DIR=LOG_SRC",
        "CSS_URL=CSS_REF",
        "APP_ENV=APP_CFG",
    )
    add(
        "wrap first or last hyphen as a breadcrumb separator",
        lambda s: _wrap(s, True),
        lambda s: _wrap(s, False),
        "app-log-tag",
        "web-map-pin",
        "job-run-end",
        "cli-msg-out",
    )
    add(
        "compose search phrase using leading or trailing context",
        lambda s: _terms(s, True),
        lambda s: _terms(s, False),
        "old+red+box",
        "run+app+now",
        "hot+new+fix",
        "low+cpu+use",
    )
    add(
        "render environment constant in prefix or scoped form",
        lambda s: s.replace("::", "_").upper(),
        lambda s: "_".join(reversed(s.split("::"))).upper(),
        "flow::id",
        "next::db",
        "temp::io",
        "user::ip",
    )

    # Event and tracing tools.
    add(
        "take context before or after error",
        lambda s: _trail(s, True),
        lambda s: _trail(s, False),
        "GET:ERR:ACK",
        "PUT:ERR:END",
        "SET:ERR:DEL",
        "RUN:ERR:LOG",
    )
    add(
        "summarize recurring or isolated diagnostic tag",
        lambda s: _frequency(s, True),
        lambda s: _frequency(s, False),
        "net,app,net",
        "api,dns,dns",
        "cli,cli,dev",
        "job,sys,job",
    )
    add(
        "record outgoing or return call edge",
        lambda s: _span(s, True),
        lambda s: _span(s, False),
        "app>api/api<app",
        "web>cdn/cdn<web",
        "svc>job/job<svc",
        "bot>cli/cli<bot",
    )
    add(
        "mask actor or machine in audit display",
        lambda s: _redact(s, True),
        lambda s: _redact(s, False),
        "ada@web",
        "lee@box",
        "max@rig",
        "eve@mac",
    )

    # Compact tabular records.
    add(
        "serialize two by two table by rows or columns",
        lambda s: _tabulate(s, False),
        lambda s: _tabulate(s, True),
        "us,en/fr,ca",
        "ip,ui/db,os",
        "ny,la/sf,dc",
        "gb,uk/de,fr",
    )
    add(
        "canonicalize a label table by key or value",
        lambda s: _sort(s, False),
        lambda s: _sort(s, True),
        "x=no,a=ok",
        "b=up,c=dn",
        "y=uk,w=us",
        "g=on,k=no",
    )
    add(
        "fill missing field from previous or next record",
        lambda s: _impute(s, False),
        lambda s: _impute(s, True),
        "sun,?,mon",
        "red,?,tan",
        "low,?,med",
        "new,?,old",
    )
    add(
        "emit keys of accepted or rejected records",
        lambda s: _row(s, False),
        lambda s: _row(s, True),
        "id:ok;ui:no",
        "uk:no;fr:ok",
        "io:no;db:ok",
        "os:ok;ip:no",
    )

    # Patch and build records.
    add(
        "reconstruct old or new words from compact edit hunk",
        lambda s: _hunk(s, False),
        lambda s: _hunk(s, True),
        "=new -tag +key",
        "-old +new =api",
        "=run +two -one",
        "-use =app +now",
    )
    add(
        "choose source or target branch for a build directory",
        lambda s: _pair(s, 0),
        lambda s: _pair(s, 1),
        "dev..rel:api",
        "hot..fix:web",
        "old..new:job",
        "src..dst:app",
    )
    add(
        "pair tests with preceding or following pipeline action",
        lambda s: _stage(s, False),
        lambda s: _stage(s, True),
        "lint>test>pack",
        "make>test>ship",
        "pull>test>push",
        "load>test>save",
    )
    add(
        "summarize staged or unstaged file tags",
        lambda s: _restore(s, True),
        lambda s: _restore(s, False),
        "*pkg/-log/-web/*api",
        "-doc/*tab/*nav/-lib",
        "*cli/-out/*cfg/-run",
        "-dev/-job/*sys/*net",
    )
    return tuple(rows)
