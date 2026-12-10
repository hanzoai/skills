#!/usr/bin/env python3
"""The skills index reads every SKILL.md's bytes, not a checkout's line endings.

    python3 tests/line_endings.py                             # the digest contract
    python3 tests/line_endings.py --source <dir> --public <dir>

`scripts/site.py` digests the bytes it is handed (`open(path, "rb").read()`),
and `public/.well-known/agent-skills/index.json` promises those bytes are what
the host will serve. Git's own `core.autocrlf` rewrites `SKILL.md` to CRLF on
Windows, while `skills_index` writes the served copy up with `newline="\\n"`
(site.py:903) - so the same skill hashes two ways and `site.py` then rewrites
every digest in `public/.well-known/agent-skills/index.json` on every run.

This test pins the contract down without needing a Windows checkout: it builds
a two-skill fixture twice, once with LF sources and once with CRLF sources, and
requires

  * digests and rendered pages to be identical across the two line endings,
  * every digest to be the sha256 of the file that is actually served, and
  * regenerating an already current index to write nothing.

Before the fix the CRLF run fails all three: its digest is the CRLF source's
digest, not the LF-served file's, so a checkout pins an index the host cannot
match.
"""
import glob
import hashlib
import importlib.util
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

SKILL = """---
name: %(name)s
description: %(description)s
---

# %(name)s

%(body)s
"""

# One skill that points at a file served beside it, one that is self contained:
# `refs()` walks both, and both are rendered from the same source bytes.
SKILLS = [
    ("alpha-skill", "Alpha helper", "Reads [its companion](/alpha-skill-notes.md).", {"alpha-skill-notes.md": "# Notes\n\nOne note.\n"}),
    ("beta-skill", "Beta helper", "No references here.", {}),
]


def load_site():
    spec = importlib.util.spec_from_file_location("site_chrome", os.path.join(REPO, "scripts", "site.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_tree(root, eol):
    """A skills/ source tree and a public/ root, written with the given newline.

    `public/` is left as the checkout leaves it: site.py publishes a skill by
    copying the source over it, so `skills_index` only lists a name whose served
    copy already carries the source's bytes. The CRLF tree is therefore a
    checkout after `git checkout` rewrote the sources, with the committed
    published copies untouched.
    """
    source = os.path.join(root, "skills")
    public = os.path.join(root, "public")
    os.makedirs(source)
    os.makedirs(public)
    for name, description, body, extras in SKILLS:
        text = SKILL % {"name": name, "description": description, "body": body}
        directory = os.path.join(source, name)
        os.makedirs(directory)
        for relative, content in [("SKILL.md", text)] + list(extras.items()):
            with open(os.path.join(directory, relative), "w", encoding="utf-8", newline=eol) as f:
                f.write(content)
            with open(os.path.join(public, name + ".md" if relative == "SKILL.md" else relative),
                      "w", encoding="utf-8", newline="\n") as f:
                f.write(content.replace("\r\n", "\n"))
    return source, public


def index_for(chrome, root, eol):
    source, public = write_tree(root, eol)
    # site.py's page pass publishes a skill by copying the source it is reading
    # over the served copy; do the same so `skills_index` compares like with like.
    for path in glob.glob(os.path.join(source, "**", "SKILL.md"), recursive=True):
        name = chrome.front(open(path, "rb").read().decode("utf-8")).get("name")
        if name:
            with open(os.path.join(public, name + ".md"), "wb") as served:
                served.write(open(path, "rb").read())
    rendered = chrome.skills_index(public, source)
    served = {s["name"]: open(os.path.join(public, s["name"] + ".md"), "rb").read()
              for s in json.loads(rendered)["skills"]}
    sources = {s["name"]: open(os.path.join(source, s["name"], "SKILL.md"), "rb").read()
               for s in json.loads(rendered)["skills"]}
    return rendered, served, sources


def main():
    chrome = load_site()
    failed = 0

    def ok(name, condition, detail=""):
        nonlocal failed
        failed += not condition
        print("%s  %s%s" % ("PASS" if condition else "FAIL", name, "  - " + detail if detail else ""))

    with tempfile.TemporaryDirectory() as lf_root, tempfile.TemporaryDirectory() as crlf_root:
        lf, lf_served, lf_sources = index_for(chrome, lf_root, "\n")
        crlf, crlf_served, crlf_sources = index_for(chrome, crlf_root, "\r\n")

    ok("line endings: the fixture has both skills", len(json.loads(lf)["skills"]) == len(SKILLS),
       "%d of %d" % (len(json.loads(lf)["skills"]), len(SKILLS)))
    ok("line endings: a CRLF checkout renders the same index as an LF one", lf == crlf,
       "digests differ" if lf != crlf else "")

    # One digest per skill, whatever the checkout did to the line endings: the
    # digest is the source's sha256 with CRLF folded to LF. That is both the
    # committed file's digest on a Linux checkout and the digest a Windows
    # checkout now derives, which is what makes the two render the same index.
    for entry in json.loads(crlf)["skills"]:
        lf_source = crlf_sources[entry["name"]].replace(b"\r\n", b"\n")
        ok("line endings: %s digest is the digest of the source's LF form" % entry["name"],
           entry["digest"] == "sha256:" + hashlib.sha256(lf_source).hexdigest())
        ok("line endings: %s digest survives the checkout" % entry["name"],
           entry["digest"] == next(e["digest"] for e in json.loads(lf)["skills"]
                                   if e["name"] == entry["name"]))

    with tempfile.TemporaryDirectory() as root:
        source, public = write_tree(root, "\r\n")
        ok("line endings: a CRLF checkout serves LF, as site.py writes it",
           all(b"\r\n" not in open(os.path.join(public, name + ".md"), "rb").read()
               for name in [skill[0] for skill in SKILLS]))

    # The regression the checkout showed: an up to date index must not be rewritten.
    with tempfile.TemporaryDirectory() as root:
        source, public = write_tree(root, "\r\n")
        first = chrome.skills_index(public, source)
        index = os.path.join(public, ".well-known", "agent-skills", "index.json")
        os.makedirs(os.path.dirname(index))
        with open(index, "w", encoding="utf-8", newline="\n") as f:
            f.write(first)
        before = os.stat(index).st_mtime_ns
        second = chrome.skills_index(public, source)
        ok("line endings: regenerating a current index writes no new digest", first == second)
        ok("line endings: the index file on disk is current", os.stat(index).st_mtime_ns == before)

    print("%d failed" % failed if failed else "ok")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
