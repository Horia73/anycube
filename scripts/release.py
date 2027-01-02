#!/usr/bin/env python3
"""The tables of releases in README.md, and the numbers that the app shows.

  scripts/release.py measure <name> [size ...] [search ...]
                                                 solve the fixed scrambles of each size (all of
                                                 2 to 21 unless sizes are given) with each search
                                                 (classic-fast, classic-normal, neural-fast and
                                                 neural-normal unless some are given), one run
                                                 after another, and record moves, seconds and
                                                 memory under <name> in bench/releases.tsv
  scripts/release.py measure <name> --minor [size ...] [search ...]
                                                 the same for a minor release: it takes the place
                                                 of the newest release in the tables instead of
                                                 adding a column
  scripts/release.py readme                      write the tables into README.md from that file
                                                 (the newest release with every search, the memory
                                                 it took, then the default of every release) and
                                                 the numbers of the newest into app/js/measured.js

A release is whatever name is given: a tag or a commit. Measuring it again
replaces its rows. Only a major release gets a column of its own; a minor one
(`--minor`) renames the rows of the newest release to its name and replaces
them one by one as they are measured. Run it on a quiet machine: the seconds
are wall-clock. The deep mode is not measured: it is for single cubes.
"""
import datetime
import decimal
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BIN = os.path.join(ROOT, "target", "release", "anycube")
DATA = os.path.join(ROOT, "bench", "releases.tsv")
README = os.path.join(ROOT, "README.md")
APP = os.path.join(ROOT, "app", "js", "measured.js")
HEAD = "release\tcommit\tdate\tsize\tcubes\tmoves\tseconds\tlongest\tmemory_mb\tsearch"
SIZES = range(2, 22)
SEARCHES = ["neural fast", "neural normal", "classic fast", "classic normal"]
# The sizes that have networks.
NEURAL = range(4, 22)
# From here up the classic engine has one search for both speeds.
ONE = 8


def searches(n):
    """Those that are different on a size: the 2x2x2 has one, which finds the shortest solution."""
    return [s for s in SEARCHES if (n in NEURAL if s.startswith("neural") else n > 2 or s == "classic normal")]


def usual(n):
    """What a size is solved with when nothing is asked for."""
    return "neural fast" if n in NEURAL else "classic normal"


BEGIN, END = "<!-- releases:begin -->", "<!-- releases:end -->"


def scrambles(n):
    """The scramble file of a size and how many of its cubes are solved."""
    old = {4: ("scrambles-1000.txt", 100), 5: ("scrambles555-200.txt", 100),
           6: ("scrambles666-100.txt", 20), 7: ("scrambles777-100.txt", 20)}
    if n in old:
        name, count = old[n]
    else:
        count = 100 if n < 4 else 20 if n <= 10 else 5
        name = "scrambles%s-%d.txt" % (str(n) * 3, count)
    path = os.path.join(ROOT, "bench", name)
    if not os.path.exists(path):
        # Random moves, more of them on the larger cubes; the seed is the program's own.
        length = 40 if n < 4 else 50 * n
        text = subprocess.run([BIN, "scrambles", "--size", str(n), "--count", str(count),
                               "--length", str(length)], check=True, capture_output=True, text=True).stdout
        with open(path, "w") as f:
            f.write(text)
    return path, count


def rows():
    if not os.path.exists(DATA):
        return []
    with open(DATA) as f:
        return [line.rstrip("\n").split("\t") for line in f.read().splitlines()[1:] if line.strip()]


def save(all_rows):
    with open(DATA, "w") as f:
        f.write(HEAD + "\n" + "".join("\t".join(r) + "\n" for r in all_rows))


def renamed(name):
    """A minor release: the rows of the newest release now carry this name."""
    data = rows()
    if not data or data[-1][0] == name:
        return
    newest = data[-1][0]
    save([[name] + r[1:] if r[0] == newest else r for r in data])
    print("rows of %s are now %s" % (newest, name), flush=True)


def measure(name, sizes, wanted):
    commit = subprocess.run(["git", "-C", ROOT, "rev-parse", "--short", "HEAD"],
                            check=True, capture_output=True, text=True).stdout.strip()
    date = datetime.date.today().isoformat()
    for n in sizes:
        path, count = scrambles(n)
        for search in [s for s in searches(n) if s in wanted]:
            engine, mode = search.split()
            if n >= ONE and search == "classic normal" and "classic fast" in wanted:
                continue
            run = subprocess.run(["/usr/bin/time", "-l", BIN, "row", path, "--size", str(n), "--limit", str(count),
                                  "--engine", engine, "--mode", mode], cwd=ROOT, capture_output=True, text=True)
            # A cube that the other engine had to solve is not one of this search.
            if run.returncode != 0 or engine == "neural" and "classic" in run.stderr:
                print("size %d, %s failed: %s" % (n, search, run.stderr.strip().splitlines()[-1:]), flush=True)
                continue
            size, cubes, moves, seconds, longest = run.stdout.strip().split("\t")
            memory = int(re.search(r"(\d+)\s+maximum resident set size", run.stderr).group(1)) / 2 ** 20
            # Written at once, so that a run cut short keeps what it measured.
            for s in ["classic fast", "classic normal"] if n >= ONE and engine == "classic" else [search]:
                row = [name, commit, date, size, cubes, moves, seconds, longest, "%.0f" % memory, s]
                save([r for r in rows() if (r[0], r[3], r[9]) != (name, size, s)] + [row])
                print("\t".join(row), flush=True)


def secs(text):
    s = float(text)
    return "%.2f" % s if s < 1 else "%.1f" % s if s < 100 else "%.0f" % s


def released():
    """The rows by (release, size, search) and the names of the releases, the newest first."""
    data = rows()
    names = []
    for r in data:
        if r[0] not in names:
            names.append(r[0])
    names.reverse()
    return {(r[0], int(r[3]), r[9]): r for r in data}, names


def one(text):
    """One decimal, halves rounded up (108.85 is 108.9), as a reader would round the full table."""
    return str(decimal.Decimal(text).quantize(decimal.Decimal("0.1"), rounding=decimal.ROUND_HALF_UP))


def cell(r):
    """Mean moves, and the mean seconds after them."""
    return "%s (%s)" % (one(r[5]), secs(r[6])) if r else ""


def table(head, lines):
    return "\n".join(["| Cube | " + " | ".join(head) + " |", "|---|" + "---:|" * len(head)]
                     + ["| %dx%dx%d | " % (n, n, n) + " | ".join(cells) + " |" for n, cells in lines])


def newest():
    """The newest release: a row per size, a column per search."""
    by, names = released()
    first = next(r for (name, _, _), r in by.items() if name == names[0])
    lines = [(n, [cell(by.get((names[0], n, s))) or "–" for s in SEARCHES] + [next(r[4] for (a, m, _), r in by.items() if (a, m) == (names[0], n))])
             for n in SIZES if any((names[0], n, s) in by for s in SEARCHES)]
    return ("Release **%s** (commit `%s`, %s), mean moves and, in brackets, mean seconds per cube:\n\n" % (names[0], first[1], first[2])
            + table([s.capitalize() for s in SEARCHES] + ["Cubes"], lines))


def history():
    """What every release did with a cube when nothing was asked for: a column per release."""
    by, names = released()
    default = lambda name, n: by.get((name, n, usual(n))) or by.get((name, n, "classic normal"))
    return table(["**%s**" % name for name in names], [(n, [cell(default(name, n)) for name in names]) for n in SIZES if any(default(name, n) for name in names)])


def memory():
    """The most memory that the newest release took on sizes that take about the same."""
    by, names = released()
    lines = []
    for first, last in [(2, 2), (3, 3), (4, 4), (5, 5), (6, 7), (8, 21)]:
        took = [[float(by[names[0], n, s][8]) / 1024 for n in range(first, last + 1) if (names[0], n, s) in by] for s in SEARCHES]
        name = {0: "", 1: " and %dx%dx%d" % ((last,) * 3)}.get(last - first, " to %dx%dx%d" % ((last,) * 3))
        cells = ["–" if not t else "%.1f" % max(t) if max(t) >= 0.05 else "%.2f" % max(t) for t in took]
        lines.append("| %dx%dx%d%s | " % (first, first, first, name) + " | ".join(cells) + " |")
    return "\n".join(["| Cube | " + " | ".join(s.capitalize() for s in SEARCHES) + " |", "|---|" + "---:|" * len(SEARCHES)] + lines)


def measured():
    """The newest release for the app."""
    by, names = released()
    lines = []
    for s in SEARCHES:
        found = [(n, by[names[0], n, s]) for n in SIZES if (names[0], n, s) in by]
        lines.append('  "%s": { %s },' % (s, ", ".join('%d: ["%s", "%s"]' % (n, one(r[5]), secs(r[6])) for n, r in found)))
    with open(APP, "w") as f:
        f.write("// Mean moves and mean seconds per cube of the newest release, by engine and\n// speed and then by size. Written by scripts/release.py.\n"
                "export const MEASURED = {\n" + "\n".join(lines) + "\n};\n")


def between(path, begin, end, body):
    with open(path) as f:
        text = f.read()
    a, b = text.index(begin) + len(begin), text.index(end)
    with open(path, "w") as f:
        f.write(text[:a] + "\n" + body + "\n" + text[b:])


def readme():
    between(README, BEGIN, END, newest() + "\n\nMemory in GB at the peak of these runs, lookup tables included:\n\n" + memory()
            + "\n\nThe default of every release, the newest first:\n\n" + history())
    measured()


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "measure":
        rest = [a for a in sys.argv[3:] if a != "--minor"]
        if len(rest) < len(sys.argv[3:]):
            renamed(sys.argv[2])
        sizes = [int(a) for a in rest if a.isdigit()]
        wanted = [a.replace("-", " ") for a in rest if not a.isdigit()]
        if any(w not in SEARCHES for w in wanted):
            sys.exit(__doc__)
        measure(sys.argv[2], sizes or list(SIZES), wanted or SEARCHES)
    elif sys.argv[1:] == ["readme"]:
        readme()
    else:
        sys.exit(__doc__)
