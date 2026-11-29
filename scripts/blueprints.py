#!/usr/bin/env python3
"""Blueprint sources -> the registry catalog and the build manifests.

A blueprint lives at blueprints/<id>/blueprint.json: the WorkspaceBlueprint
manifest (hanzo.ai/blueprint/v1) minus two things only a build knows, the file
list with hashes and the commit it was built from, plus `include`, the paths
under the repository root it carries.

  python3 scripts/blueprints.py            write public/blueprints/index.{json,md}
  python3 scripts/blueprints.py --check    exit 1 if they are stale or a source is wrong
  python3 scripts/blueprints.py build OUT  write OUT/<id>.json, each stamped with HEAD,
                                           ready for `skill blueprint pack`

Bundling, signing, verifying and installing are not here. They are
@hanzo/skill (`skill blueprint ...`), the one implementation App, Command and
this repository's CI all call.

A source is refused unless every skill it includes is one this repository may
redistribute inside a bundle: Hanzo's own (source hanzoai/skills, or no source
and `license: MIT`, with no licence file of its own), or a skill from an
upstream listed in UPSTREAMS whose notice file the blueprint also includes.
Anything else, including the Apache-2.0 skills NOTICE lists, stays out until
someone adds its terms here on purpose.
"""
import json
import os
import re
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "blueprints")
OUT = os.path.join(ROOT, "public", "blueprints")

# upstream `source:` value -> the notice file a bundle must carry with it
UPSTREAMS = {"phuryn/pm-skills": "blueprints/NOTICE"}
OURS = {"hanzoai/skills"}
MODES = ["local", "hybrid", "cloud", "self-hosted"]
MODE_TEXT = {
    "local": "Local: on this machine, no account, no hosted inference",
    "hybrid": "Hybrid: local, with hosted tools you allow",
    "cloud": "Cloud: Hanzo Cloud",
    "self-hosted": "Self-hosted: your own Hanzo deployment",
}


def die(msg):
    print(f"blueprints: {msg}", file=sys.stderr)
    sys.exit(1)


def frontmatter(path):
    with open(path, encoding="utf-8") as f:
        text = f.read()
    m = re.match(r"---\r?\n(.*?)\r?\n---", text, re.S)
    out = {}
    for line in (m.group(1) if m else "").splitlines():
        k, sep, v = line.partition(":")
        if sep and not line.startswith((" ", "\t")):
            out[k.strip()] = v.strip().strip('"')
    return out


def check_include(bp_id, include):
    skills = []
    for rel in include:
        if rel.startswith("/") or ".." in rel.split("/"):
            die(f"{bp_id}: include {rel!r} must be a relative path inside the repository")
        if not os.path.exists(os.path.join(ROOT, rel)):
            die(f"{bp_id}: include {rel!r} does not exist")
        if not rel.startswith("skills/"):
            continue
        name = rel.split("/")[1]
        doc = os.path.join(ROOT, "skills", name, "SKILL.md")
        if rel != f"skills/{name}" or not os.path.isfile(doc):
            die(f"{bp_id}: include {rel!r} must be a whole skill directory, skills/<name>")
        fm = frontmatter(doc)
        source = fm.get("source", "").split(" ")[0]
        own_licence = [f for f in os.listdir(os.path.dirname(doc)) if f.upper().startswith("LICEN")]
        if source in UPSTREAMS:
            if UPSTREAMS[source] not in include:
                die(f"{bp_id}: {name} is from {source}; include {UPSTREAMS[source]} so its notice travels with it")
        elif own_licence:
            die(f"{bp_id}: {name} carries its own {own_licence[0]}; add its terms to UPSTREAMS before bundling it")
        elif source in OURS or (source == "" and fm.get("license") == "MIT"):
            pass
        else:
            die(f"{bp_id}: {name} has source {source or '(none)'} and no MIT licence line; its rights are not established")
        skills.append(name)
    return skills


def load_sources():
    out = []
    for bp_id in sorted(os.listdir(SRC)):
        path = os.path.join(SRC, bp_id, "blueprint.json")
        if not os.path.isfile(path):
            continue
        with open(path, encoding="utf-8") as f:
            bp = json.load(f)
        if bp.get("id") != bp_id:
            die(f"{path}: id must be {bp_id!r}, the directory it is in")
        for key in ("files",):
            if key in bp:
                die(f"{path}: {key} is computed by the build; remove it")
        if "commit" in bp.get("source", {}):
            die(f"{path}: source.commit is stamped by the build; remove it")
        if bp.get("source", {}).get("path") != f"blueprints/{bp_id}":
            die(f"{path}: source.path must be blueprints/{bp_id}")
        modes = bp.get("deploymentModes", [])
        if not modes or any(m not in MODES for m in modes):
            die(f"{path}: deploymentModes must be drawn from {', '.join(MODES)}")
        bp["_skills"] = check_include(bp_id, bp.get("include", []))
        out.append(bp)
    ids = {b["id"]: b for b in out}
    for b in out:
        for d in b.get("dependencies", []):
            if d["id"] not in ids:
                die(f"{b['id']}: depends on {d['id']}, which is not a blueprint here")
    return out


def catalog(sources):
    return {
        "format": "hanzo-blueprint-catalog/1",
        "engine": "@hanzo/skill (skill blueprint)",
        "deploymentModes": [{"id": m, "label": MODE_TEXT[m]} for m in MODES],
        "blueprints": [
            {
                "id": b["id"],
                "version": b["version"],
                "title": b["title"],
                "description": b["description"],
                "license": b["license"],
                "deploymentModes": b["deploymentModes"],
                "dependencies": b["dependencies"],
                "permissions": b["permissions"],
                "skills": b["_skills"],
                "notices": b["notices"],
                "source": f"{b['source']['repository']}/tree/main/{b['source']['path']}",
            }
            for b in sources
        ],
    }


def render_md(cat):
    lines = [
        "# Hanzo starter blueprints",
        "",
        "A blueprint is a signed starter workspace in one offline file. The installer",
        "is a library, @hanzo/skill, so an app can call it with no shell; from a",
        "terminal it is `skill blueprint plan` then `skill blueprint install`.",
        "Install refuses an unsigned or altered bundle, an unsupported mode, a",
        "missing dependency and any permission you have not approved. Updates keep",
        "files you changed; rollback and uninstall work offline.",
        "",
        "| Blueprint | Version | Local | Hybrid | Cloud | Self-hosted | Needs |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for b in cat["blueprints"]:
        cells = ["yes" if m in b["deploymentModes"] else "no" for m in MODES]
        needs = ", ".join(f"{d['id']} {d['version']}" for d in b["dependencies"]) or "nothing"
        lines.append(f"| {b['title']} (`{b['id']}`) | {b['version']} | {' | '.join(cells)} | {needs} |")
    for b in cat["blueprints"]:
        lines += ["", f"## {b['title']}", "", b["description"], "", f"License: {b['license']}. Source: {b['source']}", ""]
        lines.append("Asks for:")
        lines += [f"- `{p['scope']}`: {p['reason']}" for p in b["permissions"]]
        lines += ["", "Skills: " + ", ".join(f"`{s}`" for s in b["skills"])]
        for n in b["notices"]:
            lines += ["", f"Notice: {n}"]
    return "\n".join(lines) + "\n"


def rendered(sources):
    cat = catalog(sources)
    return {
        os.path.join(OUT, "index.json"): json.dumps(cat, indent=2, ensure_ascii=False) + "\n",
        os.path.join(OUT, "index.md"): render_md(cat),
    }


def head_commit():
    return subprocess.run(["git", "-C", ROOT, "rev-parse", "HEAD"], check=True, capture_output=True, text=True).stdout.strip()


def main(argv):
    sources = load_sources()
    if argv[:1] == ["build"]:
        if len(argv) != 2:
            die("usage: blueprints.py build <out-dir>")
        os.makedirs(argv[1], exist_ok=True)
        commit = head_commit()
        for b in sources:
            m = {k: v for k, v in b.items() if not k.startswith("_")}
            m["source"] = {**m["source"], "commit": commit}
            with open(os.path.join(argv[1], f"{b['id']}.json"), "w", encoding="utf-8") as f:
                json.dump(m, f, indent=2, ensure_ascii=False)
                f.write("\n")
            print(f"{b['id']}@{b['version']} -> {argv[1]}/{b['id']}.json ({commit[:12]})")
        return
    files = rendered(sources)
    if argv[:1] == ["--check"]:
        stale = []
        for path, text in files.items():
            try:
                with open(path, encoding="utf-8") as f:
                    if f.read() == text:
                        continue
            except FileNotFoundError:
                pass
            stale.append(os.path.relpath(path, ROOT))
        if stale:
            die(f"stale: {', '.join(stale)}; run python3 scripts/blueprints.py")
        print(f"{len(sources)} blueprints, catalog current")
        return
    if argv:
        die(f"unknown arguments {' '.join(argv)}")
    os.makedirs(OUT, exist_ok=True)
    for path, text in files.items():
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main(sys.argv[1:])
