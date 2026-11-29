#!/usr/bin/env python3
"""Starter blueprints: HIP-1471 documents, their HIP-1335 listings, and offline bundles.

A source at blueprints/<id>/blueprint.json is a HIP-1471 WorkspaceBlueprint
(workspace.hanzo.ai/v1) with the digests left out: each `skills[].ref` names a
skill listing and its version, and each `dependencies[]` names a blueprint and
its version. This script fills in every digest, validates the result with the
HIP's own reference implementation, and publishes:

  public/blueprints/<id>-<version>.json        the WorkspaceBlueprint
  public/listings/skill/<name>-<version>.json  HIP-1335 skill listing (artifact = SKILL.md)
  public/listings/pack/<id>-<version>.json     HIP-1335 pack listing (artifact = the blueprint)
  public/blueprints/registry.json              every (name, version) -> digest ever published
  public/blueprints/index.json, index.md       the catalog: modes, permissions, skills, digests

Commands (all need HANZO_HIPS, a hanzoai/hips checkout at HIPS_COMMIT):

  blueprints.py                                write everything above
  blueprints.py --check                        exit 1 if any of it is stale or a rule fails
  blueprints.py bundle <id> <out>              an unsigned offline bundle
  blueprints.py sign <bundle> <key.pem> <id>   add an Ed25519 signature (key never stored)
  blueprints.py verify <bundle> <keys.json>    exit 1 unless everything in it checks

Two rules a registry must keep, and this one does:

- (name, version) is immutable (HIP-1471 section 3). registry.json records every
  digest ever published; a source whose bytes changed without a new version is
  refused.
- Only skills Hanzo may redistribute are carried: exactly one `source:` line,
  reading `hanzoai/skills` or `hanzoai/skills (Hanzo Team Seat N — ...)`, and
  no file beside the SKILL.md. A marketplace install copies one SKILL.md and
  nothing else (HIP-1335), so a skill from another upstream, whose licence
  needs its notice to travel with it, cannot be a listing here.

The offline bundle ("hanzo-blueprint-bundle/1") is everything a device needs to
install a blueprint with no network: the blueprint, the blueprints it depends
on, and every listing artifact's bytes, plus detached signatures:

  { "format": "hanzo-blueprint-bundle/1",
    "digest": "<root blueprint digest>",
    "blueprints": { "<digest>": <WorkspaceBlueprint>, ... },   root and its dependencies
    "listings":   { "<digest>": <HIP-1335 listing manifest>, ... },
    "artifacts":  { "<digest>": "<base64 bytes>", ... },
    "signatures": [ { "keyId": "...", "alg": "ed25519", "sig": "<base64>" } ] }

  signature = Ed25519( utf8("hanzo-blueprint-bundle/1\\n" + digest) )

The root digest pins its dependencies' digests and every skill's artifact
digest, so one signature over it covers every byte in the bundle. The prefix
keeps a blueprint signature from ever being valid for anything else.
"""
import base64
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "blueprints")
PUBLIC = os.path.join(ROOT, "public")
SITE = "https://hanzoskills.com"
PUBLISHER = "hanzo"
# hanzoai/hips#45 (HIP-1471, Draft) at the commit this was built against.
HIPS_COMMIT = "65476bdc706cebaa18c1dd7564efa213ed12d860"
# The only two forms Hanzo writes; anything else ("adapted from ...") is not ours.
OURS = re.compile(r"hanzoai/skills( \(Hanzo Team Seat [0-9]+ — [^()]+\))?")
BUNDLE_FORMAT = "hanzo-blueprint-bundle/1"
MODES = ["local", "hybrid", "sovereign", "cloud"]
MODE_TEXT = {
    "local": "Local: on this device only, no hosted inference, no network after setup",
    "hybrid": "Hybrid: on this device, with named Hanzo Cloud capabilities you consent to",
    "sovereign": "Sovereign: infrastructure you control, no Hanzo-hosted dependency",
    "cloud": "Cloud: Hanzo Cloud",
}
SPKI_ED25519 = bytes.fromhex("302a300506032b6570032100")


class Refused(Exception):
    pass


def die(msg):
    print(f"blueprints: {msg}", file=sys.stderr)
    sys.exit(1)


def wb():
    """The HIP-1471 reference implementation, pinned."""
    hips = os.environ.get("HANZO_HIPS")
    if not hips:
        raise Refused("set HANZO_HIPS to a hanzoai/hips checkout at " + HIPS_COMMIT)
    head = subprocess.run(["git", "-C", hips, "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    if head != HIPS_COMMIT:
        raise Refused(f"HANZO_HIPS is at {head or '?'}, not {HIPS_COMMIT}")
    spec = importlib.util.spec_from_file_location("workspace_blueprint", os.path.join(hips, "scripts", "workspace_blueprint.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sha256(data):
    return "sha256:" + hashlib.sha256(data).hexdigest()


def frontmatter(text, where):
    """Top-level `key: value` lines. A key given twice is refused, not resolved."""
    m = re.match(r"---\r?\n(.*?)\r?\n---", text, re.S)
    out = {}
    for line in (m.group(1) if m else "").splitlines():
        k, sep, v = line.partition(":")
        if sep and not line.startswith((" ", "\t", "#")):
            k = k.strip()
            if k in out:
                raise Refused(f"{where}: frontmatter gives {k} twice")
            out[k] = v.strip().strip('"')
    return out


# ── listings ──────────────────────────────────────────────

def skill_listing(name, version):
    d = os.path.join(ROOT, "skills", name)
    doc = os.path.join(d, "SKILL.md")
    if not re.fullmatch(r"[a-z][a-z0-9-]{0,62}", name) or not os.path.isfile(doc):
        raise Refused(f"skill {name!r} is not a skill directory, skills/<name>/SKILL.md")
    files = sorted(os.listdir(d))
    if files != ["SKILL.md"]:
        # A skill listing's artifact is one SKILL.md (HIP-1335); the rest would not install.
        raise Refused(f"skill {name} has files beyond SKILL.md ({', '.join(f for f in files if f != 'SKILL.md')}); a skill listing carries one SKILL.md")
    with open(doc, "rb") as f:
        data = f.read()
    fm = frontmatter(data.decode("utf-8"), f"skills/{name}/SKILL.md")
    source = fm.get("source", "")
    if not OURS.fullmatch(source):
        raise Refused(f"skill {name} has source {source or '(none)'}; Hanzo's right to redistribute it is not established")
    if fm.get("name") != name or not fm.get("description"):
        raise Refused(f"skill {name}: SKILL.md needs name: {name} and a description")
    return {
        "kind": "skill",
        "name": name,
        "version": version,
        "title": name,
        "summary": fm["description"],
        "publisher": PUBLISHER,
        "license": "MIT",
        "permissions": [],
        "artifact": {"hash": sha256(data), "size": len(data), "url": f"{SITE}/skills/{name}/SKILL.md"},
    }, data


def pack_listing(doc, digest, size):
    m = doc["metadata"]
    return {
        "kind": "pack",
        "name": m["name"],
        "version": m["version"],
        "title": m["title"],
        "summary": m["summary"],
        "publisher": m["publisher"],
        "license": m["license"],
        "permissions": doc.get("permissions", []),
        "artifact": {"hash": digest, "size": size, "url": f"{SITE}/blueprints/{m['name']}-{m['version']}.json"},
    }


# ── build ─────────────────────────────────────────────────

def load_sources():
    out = {}
    for bp_id in sorted(os.listdir(SRC)):
        path = os.path.join(SRC, bp_id, "blueprint.json")
        if os.path.isfile(path):
            with open(path, encoding="utf-8") as f:
                src = json.load(f)
            if src.get("metadata", {}).get("name") != bp_id:
                raise Refused(f"{path}: metadata.name must be {bp_id!r}, the directory it is in")
            out[bp_id] = src
    return out


def build(mod):
    """Every published object, keyed by its path under public/."""
    sources = load_sources()
    docs, digests, listings, artifacts = {}, {}, {}, {}

    def resolve(bp_id, stack=()):
        if bp_id in docs:
            return
        if bp_id in stack:
            raise Refused(f"dependency cycle: {' -> '.join(stack + (bp_id,))}")
        if bp_id not in sources:
            raise Refused(f"{stack[-1] if stack else '?'} depends on {bp_id}, which is not a blueprint here")
        doc = json.loads(json.dumps(sources[bp_id]))
        for dep in doc.get("dependencies", []):
            if "digest" in dep:
                raise Refused(f"{bp_id}: dependency digests are computed; remove {dep['blueprint']}'s")
            resolve(dep["blueprint"], stack + (bp_id,))
            got = docs[dep["blueprint"]]["metadata"]["version"]
            if got != dep["version"]:
                raise Refused(f"{bp_id} pins {dep['blueprint']} {dep['version']}, but the source is {got}")
            dep["digest"] = digests[dep["blueprint"]]
        for s in doc.get("skills", []):
            ref = s["ref"]
            if "digest" in ref:
                raise Refused(f"{bp_id}: skill digests are computed; remove {ref['listing']}'s")
            listing, data = skill_listing(ref["listing"], ref["version"])
            ref["digest"] = listing["artifact"]["hash"]
            listings[f"skill/{ref['listing']}-{ref['version']}"] = listing
            artifacts[ref["digest"]] = data
        errors = mod.validate(doc)
        if errors:
            raise Refused(f"{bp_id} is not a valid HIP-1471 blueprint: " + "; ".join(f"{e.code} {e.where}: {e.msg}" for e in errors))
        docs[bp_id] = doc
        digests[bp_id] = mod.digest(doc)

    for bp_id in sources:
        resolve(bp_id)
    for bp_id, doc in docs.items():
        listings[f"pack/{bp_id}-{doc['metadata']['version']}"] = pack_listing(doc, digests[bp_id], len(mod.canonical(doc)))
    return docs, digests, listings, artifacts


def registry_update(old, listings):
    """(kind/name-version) -> digest, append-only."""
    new = dict(old)
    for key, listing in listings.items():
        h = listing["artifact"]["hash"]
        if key in old and old[key] != h:
            kind, nv = key.split("/", 1)
            raise Refused(f"{kind} {nv} was published as {old[key]}; its bytes are now {h}. A published version is immutable: give it a new version")
        new[key] = h
    return dict(sorted(new.items()))


def render(mod):
    docs, digests, listings, _ = build(mod)
    reg_path = os.path.join(PUBLIC, "blueprints", "registry.json")
    try:
        with open(reg_path, encoding="utf-8") as f:
            old = json.load(f)["published"]
    except FileNotFoundError:
        old = {}
    files = {}

    def put(rel, obj):
        files[os.path.join(PUBLIC, rel)] = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"

    for bp_id, doc in docs.items():
        put(f"blueprints/{bp_id}-{doc['metadata']['version']}.json", doc)
    for key, listing in listings.items():
        put(f"listings/{key}.json", listing)
    put("blueprints/registry.json", {
        "format": "hanzo-registry/1",
        "rule": "a (kind, name, version) once published keeps its digest forever (HIP-1471 section 3)",
        "published": registry_update(old, listings),
    })
    catalog = {
        "format": "hanzo-blueprint-catalog/1",
        "contract": "HIP-1471 workspace.hanzo.ai/v1",
        "bundle": BUNDLE_FORMAT,
        "deploymentModes": [{"id": m, "label": MODE_TEXT[m]} for m in MODES],
        "blueprints": [
            {
                "name": bp_id,
                "version": doc["metadata"]["version"],
                "title": doc["metadata"]["title"],
                "summary": doc["metadata"]["summary"],
                "license": doc["metadata"]["license"],
                "digest": digests[bp_id],
                "deploymentModes": doc["deployment"]["modes"],
                "defaultMode": doc["deployment"]["default"],
                "dependencies": doc.get("dependencies", []),
                "permissions": doc.get("permissions", []),
                "skills": [s["ref"] for s in doc.get("skills", [])],
                "blueprint": f"{SITE}/blueprints/{bp_id}-{doc['metadata']['version']}.json",
                "pack": f"{SITE}/listings/pack/{bp_id}-{doc['metadata']['version']}.json",
            }
            for bp_id, doc in docs.items()
        ],
    }
    put("blueprints/index.json", catalog)
    files[os.path.join(PUBLIC, "blueprints", "index.md")] = render_md(catalog)
    return files


def render_md(cat):
    lines = [
        "# Hanzo starter blueprints",
        "",
        "Each blueprint is a HIP-1471 WorkspaceBlueprint, published as the artifact of a",
        "HIP-1335 `pack` listing whose hash is the blueprint's digest. Every skill it",
        "carries is a `skill` listing pinned by the sha256 of its SKILL.md. A published",
        "version never changes; a change is a new version.",
        "",
        "| Blueprint | Version | Local | Hybrid | Sovereign | Cloud | Default | Needs |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for b in cat["blueprints"]:
        cells = ["yes" if m in b["deploymentModes"] else "no" for m in MODES]
        needs = ", ".join(f"{d['blueprint']} {d['version']}" for d in b["dependencies"]) or "nothing"
        lines.append(f"| {b['title']} (`{b['name']}`) | {b['version']} | {' | '.join(cells)} | {b['defaultMode']} | {needs} |")
    for b in cat["blueprints"]:
        lines += ["", f"## {b['title']} {b['version']}", "", b["summary"], "",
                  f"- Licence: {b['license']}",
                  f"- Digest: `{b['digest']}`",
                  f"- Blueprint: {b['blueprint']}",
                  f"- Pack listing: {b['pack']}",
                  "- Asks for: " + (", ".join(f"`{p}`" for p in b["permissions"]) or "no permissions"),
                  "- Skills: " + ", ".join(f"`{s['listing']}` {s['version']}" for s in b["skills"])]
    return "\n".join(lines) + "\n"


# ── bundle, sign, verify ─────────────────────────────────

def _closure(docs, digests, bp_id, out):
    out[digests[bp_id]] = docs[bp_id]
    for dep in docs[bp_id].get("dependencies", []):
        _closure(docs, digests, dep["blueprint"], out)


def make_bundle(mod, bp_id):
    docs, digests, listings, artifacts = build(mod)
    if bp_id not in docs:
        raise Refused(f"no blueprint {bp_id}")
    blueprints = {}
    _closure(docs, digests, bp_id, blueprints)
    want = {s["ref"]["digest"] for d in blueprints.values() for s in d.get("skills", [])}
    return {
        "format": BUNDLE_FORMAT,
        "digest": digests[bp_id],
        "blueprints": dict(sorted(blueprints.items())),
        "listings": {l["artifact"]["hash"]: l for l in sorted(listings.values(), key=lambda l: l["artifact"]["hash"]) if l["kind"] == "skill" and l["artifact"]["hash"] in want},
        "artifacts": {h: base64.b64encode(artifacts[h]).decode() for h in sorted(want)},
        "signatures": [],
    }


def message(digest):
    return f"{BUNDLE_FORMAT}\n{digest}".encode()


def _openssl(args, data=None):
    return subprocess.run(["openssl", *args], input=data, capture_output=True)


def sign_bundle(bundle, key_pem, key_id):
    with tempfile.TemporaryDirectory() as t:
        m = os.path.join(t, "m")
        with open(m, "wb") as f:
            f.write(message(bundle["digest"]))
        r = _openssl(["pkeyutl", "-sign", "-inkey", key_pem, "-rawin", "-in", m])
        if r.returncode != 0:
            raise Refused("signing failed: " + r.stderr.decode().strip())
    sig = base64.b64encode(r.stdout).decode()
    return {**bundle, "signatures": [s for s in bundle["signatures"] if s["keyId"] != key_id] + [{"keyId": key_id, "alg": "ed25519", "sig": sig}]}


def _verify_sig(public_b64, msg, sig_b64):
    raw = base64.b64decode(public_b64, validate=True)
    if len(raw) != 32:
        raise Refused("a trusted key is not a 32-byte Ed25519 public key")
    pem = "-----BEGIN PUBLIC KEY-----\n" + base64.b64encode(SPKI_ED25519 + raw).decode() + "\n-----END PUBLIC KEY-----\n"
    with tempfile.TemporaryDirectory() as t:
        paths = {n: os.path.join(t, n) for n in ("k", "m", "s")}
        for n, data in (("k", pem.encode()), ("m", msg), ("s", base64.b64decode(sig_b64))):
            with open(paths[n], "wb") as f:
                f.write(data)
        r = _openssl(["pkeyutl", "-verify", "-pubin", "-inkey", paths["k"], "-rawin", "-in", paths["m"], "-sigfile", paths["s"]])
    return r.returncode == 0


def verify_bundle(mod, bundle, trusted):
    """Refused with the first problem, or the key ids that signed it."""
    if not isinstance(bundle, dict) or bundle.get("format") != BUNDLE_FORMAT:
        raise Refused(f"not a {BUNDLE_FORMAT} bundle")
    for k in ("blueprints", "listings", "artifacts"):
        if not isinstance(bundle.get(k), dict):
            raise Refused(f"{k} must be an object")
    root = bundle.get("digest")
    for d, doc in bundle["blueprints"].items():
        errors = mod.validate(doc)
        if errors:
            raise Refused(f"blueprint {d} is invalid: {errors[0].code} {errors[0].where}: {errors[0].msg}")
        if mod.digest(doc) != d:
            raise Refused(f"blueprint filed under {d} has digest {mod.digest(doc)}")
    if root not in bundle["blueprints"]:
        raise Refused("the root blueprint is not in the bundle")
    reached, want = set(), set()

    def walk(d):
        if d in reached:
            return
        if d not in bundle["blueprints"]:
            raise Refused(f"dependency {d} is not in the bundle")
        reached.add(d)
        doc = bundle["blueprints"][d]
        for s in doc.get("skills", []):
            want.add(s["ref"]["digest"])
        for dep in doc.get("dependencies", []):
            walk(dep["digest"])

    walk(root)
    if set(bundle["blueprints"]) != reached:
        raise Refused("the bundle carries blueprints its root does not depend on")
    if set(bundle["artifacts"]) != want or set(bundle["listings"]) != want:
        raise Refused("the bundle's artifacts and listings are not exactly the ones its blueprints pin")
    for h, b64 in bundle["artifacts"].items():
        data = base64.b64decode(b64, validate=True)
        if sha256(data) != h:
            raise Refused(f"artifact filed under {h} hashes to {sha256(data)}")
        art = bundle["listings"][h].get("artifact", {})
        if art.get("hash") != h or art.get("size") != len(data):
            raise Refused(f"listing for {h} does not describe its artifact")
    keys = {k["keyId"]: k["publicKey"] for k in trusted}
    signed, bad = [], False
    for s in bundle.get("signatures", []):
        if s.get("alg") != "ed25519" or s.get("keyId") not in keys:
            continue
        if _verify_sig(keys[s["keyId"]], message(root), s.get("sig", "")):
            signed.append(s["keyId"])
        else:
            bad = True
    if not signed:
        if bad:
            raise Refused("a trusted key's signature does not match this bundle")
        raise Refused("bundle is unsigned" if not bundle.get("signatures") else "no signature from a trusted key")
    return signed


# ── main ──────────────────────────────────────────────────

def _read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main(argv):
    mod = wb()
    if argv[:1] == ["bundle"] and len(argv) == 3:
        b = make_bundle(mod, argv[1])
        with open(argv[2], "w", encoding="utf-8") as f:
            json.dump(b, f)
        print(f"{argv[1]} {b['digest']} ({len(b['artifacts'])} artifacts, unsigned)")
        return
    if argv[:1] == ["sign"] and len(argv) == 4:
        b = sign_bundle(_read(argv[1]), argv[2], argv[3])
        with open(argv[1], "w", encoding="utf-8") as f:
            json.dump(b, f)
        print(f"signed {b['digest']} as {argv[3]}")
        return
    if argv[:1] == ["verify"] and len(argv) == 3:
        signed = verify_bundle(mod, _read(argv[1]), _read(argv[2])["keys"])
        print(f"ok {_read(argv[1])['digest']} signed by {', '.join(signed)}")
        return
    files = render(mod)
    if argv == ["--check"]:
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
            raise Refused(f"stale: {', '.join(stale)}; run python3 scripts/blueprints.py")
        print(f"{sum(1 for p in files if '/blueprints/' in p and re.search(r'-[0-9.]+\.json$', p))} blueprints, catalog and registry current")
        return
    if argv:
        raise Refused("usage: see the docstring at the top of scripts/blueprints.py")
    for path, text in files.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(text)
        print(f"wrote {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Refused as e:
        die(str(e))
