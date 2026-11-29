#!/usr/bin/env python3
"""Starter blueprints: HIP-1471 documents, their HIP-1335 listings, and offline bundles.

A source at blueprints/<id>/blueprint.json is a HIP-1471 WorkspaceBlueprint
(workspace.hanzo.ai/v1) whose `skills[].ref` omit `digest`. This script fills
each digest in, validates the result with the HIP's own reference
implementation (pinned, HIPS_COMMIT), and publishes, every file immutable once
its version is in the registry:

  public/blueprints/<id>-<version>.json             the blueprint, in canonical form:
                                                    exactly the bytes its digest is of
  public/listings/skill/<name>/<version>/SKILL.md   a skill listing's artifact
  public/listings/skill/<name>-<version>.json       HIP-1335 skill listing
  public/listings/pack/<id>-<version>.json          HIP-1335 pack listing (artifact = the blueprint)
  public/blueprints/registry.json                   every (kind/name-version) -> digest published
  public/blueprints/index.json, index.md            the catalog: modes, skills, digests

Commands (all need HANZO_HIPS, a hanzoai/hips checkout at HIPS_COMMIT; and
OpenSSL 3, whose `pkeyutl -rawin` signs and verifies Ed25519):

  blueprints.py                                write everything above
  blueprints.py --check [--base <git-ref>]     exit 1 if anything is stale, a rule fails, a
                                               published file no longer matches its digest, or
                                               (with --base) a row published at <git-ref> is
                                               missing or changed
  blueprints.py bundle <id> <out>              an unsigned offline bundle
  blueprints.py sign <bundle> <key.pem> <id>   add an Ed25519 signature (the key is never stored)
  blueprints.py verify <bundle> <keys.json>    exit 1 unless every byte in it checks

Rules a registry keeps, and this one does:

- (name, version) is immutable (HIP-1471 section 3). registry.json records every
  digest ever published, each one's files stay served at a path that names the
  version, and CI compares against the base branch so a row cannot be dropped
  to republish a version with new bytes.
- Only skills Hanzo may redistribute are carried: frontmatter with exactly one
  `source:` reading `hanzoai/skills` or `hanzoai/skills (Hanzo Team Seat N — ...)`,
  no `license:` other than MIT, no continuation or indented lines, and no file
  beside the SKILL.md. A marketplace install copies one SKILL.md and nothing
  else (HIP-1335), so a skill whose licence needs a notice to travel with it
  cannot be a listing here.

The offline bundle ("hanzo-blueprint-bundle/1") is everything a device needs to
install a blueprint with no network:

  { "format": "hanzo-blueprint-bundle/1",
    "digest": "<the blueprint's digest>",
    "blueprint": "<the WorkspaceBlueprint's canonical text>",
    "artifacts": { "<digest>": "<base64 bytes>", ... },     exactly the skills it pins
    "signatures": [ { "keyId": "...", "alg": "ed25519", "sig": "<base64>" } ] }

  signature = Ed25519( utf8("hanzo-blueprint-bundle/1\\n" + digest) )

The blueprint pins every artifact by digest and the signature is over the
blueprint's digest, so one signature covers every byte in the bundle. The
bundle carries no listing manifests: a verifier derives each one from the
signed blueprint and the artifact's own bytes (`listings_of`), so there is
nothing unsigned to tamper with. The prefix keeps a blueprint signature from
being valid for anything else.
"""
import base64
import binascii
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
# hanzoai/hips#45 (HIP-1471, Draft) at the commit this was built against.
HIPS_COMMIT = "aa73bf7d6e9e39c66682306a4aecbf2f4ff25a66"
# The only two forms Hanzo writes; anything else ("adapted from ...") is not ours.
OURS = re.compile(r"hanzoai/skills( \(Hanzo Team Seat [0-9]+ — [^()]+\))?")
NAME = re.compile(r"[a-z][a-z0-9-]{0,62}")
VERSION = re.compile(r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)")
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


def b64decode(s, what):
    if not isinstance(s, str):
        raise Refused(f"{what} must be a base64 string")
    try:
        raw = base64.b64decode(s, validate=True)
    except (binascii.Error, ValueError):
        raise Refused(f"{what} is not base64")
    if base64.b64encode(raw).decode() != s:
        raise Refused(f"{what} is not canonical base64")
    return raw


# ── a skill, from its bytes ───────────────────────────────

def frontmatter(data, where):
    """Flat `key: value` lines only. Anything YAML could read differently is refused."""
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise Refused(f"{where} is not UTF-8")
    m = re.match(r"---\r?\n(.*?)\r?\n---\r?\n", text, re.S)
    if not m:
        raise Refused(f"{where} has no frontmatter")
    out = {}
    for line in m.group(1).splitlines():
        if not line.strip():
            continue
        k, sep, v = line.partition(":")
        if line[:1] in (" ", "\t", "#", "-") or not sep or not NAME.fullmatch(k):
            raise Refused(f"{where}: frontmatter line {line!r} is not a flat key: value")
        if k in out:
            raise Refused(f"{where}: frontmatter gives {k} twice")
        v = v.strip()
        if v[:1] in ("|", ">", "&", "*", "!", "[", "{", "'"):
            raise Refused(f"{where}: {k} must be a plain or double-quoted value")
        if v.startswith('"'):
            if len(v) < 2 or not v.endswith('"'):
                raise Refused(f"{where}: {k} has an unterminated quote")
            v = v[1:-1]
        out[k] = v
    return out


def skill_listing(name, version, data, metadata):
    """The HIP-1335 skill listing for these bytes, or Refused. A pure function of
    its inputs, so a verifier holding only a signed blueprint and the bytes
    derives exactly what the registry published."""
    where = f"skill {name}"
    if not isinstance(name, str) or not NAME.fullmatch(name) or not isinstance(version, str) or not VERSION.fullmatch(version):
        raise Refused(f"{where}: listing name or version is malformed")
    fm = frontmatter(data, where)
    if fm.get("name") != name:
        raise Refused(f"{where}: its SKILL.md is named {fm.get('name')!r}")
    if not fm.get("description"):
        raise Refused(f"{where}: SKILL.md has no description")
    source = fm.get("source", "")
    if not OURS.fullmatch(source):
        raise Refused(f"{where} has source {source or '(none)'}; Hanzo's right to redistribute it is not established")
    if fm.get("license", "MIT") != "MIT":
        raise Refused(f"{where} is licensed {fm['license']}; only MIT skills are published here")
    if metadata.get("license") != "MIT":
        raise Refused(f"{where}: the blueprint carrying it must be MIT")
    return {
        "kind": "skill",
        "name": name,
        "version": version,
        "title": name,
        "summary": fm["description"],
        "publisher": metadata["publisher"],
        "license": "MIT",
        "permissions": [],
        "artifact": {"hash": sha256(data), "size": len(data), "url": f"{SITE}/listings/skill/{name}/{version}/SKILL.md"},
    }


def skill_bytes(name):
    d = os.path.join(ROOT, "skills", name)
    if not NAME.fullmatch(name) or not os.path.isfile(os.path.join(d, "SKILL.md")):
        raise Refused(f"skill {name!r} is not a skill directory, skills/<name>/SKILL.md")
    files = sorted(os.listdir(d))
    if files != ["SKILL.md"]:
        # A skill listing's artifact is one SKILL.md (HIP-1335); the rest would not install.
        raise Refused(f"skill {name} has files beyond SKILL.md ({', '.join(f for f in files if f != 'SKILL.md')}); a skill listing carries one SKILL.md")
    with open(os.path.join(d, "SKILL.md"), "rb") as f:
        return f.read()


def pack_listing(mod, doc, digest):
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
        "contents": [s["ref"] for s in doc.get("skills", [])],
        "artifact": {"hash": digest, "size": len(mod.canonical(doc)), "url": f"{SITE}/blueprints/{m['name']}-{m['version']}.json"},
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
    docs, digests, listings, artifacts = {}, {}, {}, {}
    for bp_id, src in load_sources().items():
        doc = json.loads(json.dumps(src))
        for s in doc.get("skills", []):
            ref = s["ref"]
            if "digest" in ref:
                raise Refused(f"{bp_id}: skill digests are computed; remove {ref['listing']}'s")
            data = skill_bytes(ref["listing"])
            listing = skill_listing(ref["listing"], ref["version"], data, doc["metadata"])
            ref["digest"] = listing["artifact"]["hash"]
            key = f"skill/{ref['listing']}-{ref['version']}"
            if key in listings and listings[key] != listing:
                raise Refused(f"{key} is described two ways by two blueprints")
            listings[key] = listing
            artifacts[ref["digest"]] = data
        # Judged on the exact bytes published, as HIP-1471 requires (validate_text).
        errors = mod.validate_text(mod.canonical(doc).decode("utf-8"))
        if errors:
            raise Refused(f"{bp_id} is not a valid HIP-1471 blueprint: " + "; ".join(f"{e.code} {e.where}: {e.msg}" for e in errors))
        docs[bp_id] = doc
        digests[bp_id] = mod.digest(doc)
        listings[f"pack/{bp_id}-{doc['metadata']['version']}"] = pack_listing(mod, doc, digests[bp_id])
    return docs, digests, listings, artifacts


def artifact_path(key):
    kind, nv = key.split("/", 1)
    name, version = nv.rsplit("-", 1)
    if kind == "skill":
        return os.path.join(PUBLIC, "listings", "skill", name, version, "SKILL.md")
    return os.path.join(PUBLIC, "blueprints", f"{name}-{version}.json")


def read_registry(text):
    reg = json.loads(text)["published"]
    if not isinstance(reg, dict):
        raise Refused("registry.json: published must be an object")
    return reg


def base_registry(ref):
    r = subprocess.run(["git", "-C", ROOT, "show", f"{ref}:public/blueprints/registry.json"], capture_output=True)
    if r.returncode != 0:
        # The base has no registry yet: nothing was published before this change.
        if b"does not exist" in r.stderr or b"exists on disk, but not in" in r.stderr:
            return {}
        raise Refused(f"cannot read the registry at {ref}: {r.stderr.decode().strip()}")
    return read_registry(r.stdout.decode())


def render(mod):
    """Every file this script owns, path -> bytes, plus the registry it implies."""
    docs, digests, listings, artifacts = build(mod)
    reg_path = os.path.join(PUBLIC, "blueprints", "registry.json")
    try:
        with open(reg_path, encoding="utf-8") as f:
            published = read_registry(f.read())
    except FileNotFoundError:
        published = {}
    for key, listing in listings.items():
        h = listing["artifact"]["hash"]
        if key in published and published[key] != h:
            kind, nv = key.split("/", 1)
            raise Refused(f"{kind} {nv} was published as {published[key]}; its bytes are now {h}. A published version is immutable: give it a new version")
        published[key] = h
    files = {}

    def put_json(rel, obj):
        files[os.path.join(PUBLIC, rel)] = (json.dumps(obj, indent=2, ensure_ascii=False) + "\n").encode()

    for bp_id, doc in docs.items():
        files[artifact_path(f"pack/{bp_id}-{doc['metadata']['version']}")] = mod.canonical(doc)
    for key, listing in listings.items():
        put_json(f"listings/{key}.json", listing)
        if key.startswith("skill/"):
            files[artifact_path(key)] = artifacts[listing["artifact"]["hash"]]
    put_json("blueprints/registry.json", {
        "format": "hanzo-registry/1",
        "rule": "a (kind, name, version) once published keeps its digest, and its files, forever (HIP-1471 section 3)",
        "published": dict(sorted(published.items())),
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
                "permissions": doc.get("permissions", []),
                "skills": [s["ref"] for s in doc.get("skills", [])],
                "blueprint": f"{SITE}/blueprints/{bp_id}-{doc['metadata']['version']}.json",
                "pack": f"{SITE}/listings/pack/{bp_id}-{doc['metadata']['version']}.json",
            }
            for bp_id, doc in docs.items()
        ],
    }
    put_json("blueprints/index.json", catalog)
    files[os.path.join(PUBLIC, "blueprints", "index.md")] = render_md(catalog).encode()
    return files, published


def check_published(published):
    """Every version ever published is still served, byte for byte."""
    for key, h in published.items():
        path = artifact_path(key)
        try:
            with open(path, "rb") as f:
                data = f.read()
        except FileNotFoundError:
            raise Refused(f"{key} is in the registry but {os.path.relpath(path, ROOT)} is gone")
        if sha256(data) != h:
            raise Refused(f"{os.path.relpath(path, ROOT)} no longer hashes to {h}, which {key} was published as")
        manifest = os.path.join(PUBLIC, "listings", f"{key}.json")
        if not os.path.isfile(manifest):
            raise Refused(f"{key} is in the registry but its listing {os.path.relpath(manifest, ROOT)} is gone")


def render_md(cat):
    lines = [
        "# Hanzo starter blueprints",
        "",
        "Each blueprint is a HIP-1471 WorkspaceBlueprint, published as the artifact of a",
        "HIP-1335 `pack` listing whose hash is the blueprint's digest. Every skill it",
        "carries is a `skill` listing pinned by the sha256 of its SKILL.md. A published",
        "version never changes; a change is a new version.",
        "",
        "These are skill packs: guidance an agent follows. They name no agents, models or",
        "routines yet; those arrive with the first agent and its model (hanzoai/bot#95,",
        "hanzoai/engine#163).",
        "",
        "| Blueprint | Version | Local | Hybrid | Sovereign | Cloud | Default |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for b in cat["blueprints"]:
        cells = ["yes" if m in b["deploymentModes"] else "no" for m in MODES]
        lines.append(f"| {b['title']} (`{b['name']}`) | {b['version']} | {' | '.join(cells)} | {b['defaultMode']} |")
    for b in cat["blueprints"]:
        lines += ["", f"## {b['title']} {b['version']}", "", b["summary"], "",
                  f"- Licence: {b['license']}",
                  f"- Digest: `{b['digest']}`",
                  f"- Blueprint: {b['blueprint']}",
                  f"- Pack listing: {b['pack']}",
                  "- Asks for: " + (", ".join(f"`{p}`" for p in b["permissions"]) or "no permissions"),
                  "- Skills: " + ", ".join(f"`{s['listing']}` {s['version']}" for s in b["skills"])]
    return "\n".join(lines) + "\n"


def check(mod, base=None):
    """Refused unless everything is current, every published version is still
    served byte for byte, and (with base) nothing published at base changed."""
    files, published = render(mod)
    stale = []
    for path, data in files.items():
        try:
            with open(path, "rb") as f:
                if f.read() == data:
                    continue
        except FileNotFoundError:
            pass
        stale.append(os.path.relpath(path, ROOT))
    if stale:
        raise Refused(f"stale: {', '.join(stale)}; run python3 scripts/blueprints.py")
    check_published(published)
    if base is not None:
        for key, h in base_registry(base).items():
            if published.get(key) != h:
                raise Refused(f"{key} was published at {base} as {h}; it is now {published.get(key, 'gone')}. Published versions are never removed or changed")
    return len(published)


# ── bundle, sign, verify ─────────────────────────────────

def make_bundle(mod, bp_id):
    docs, digests, _, artifacts = build(mod)
    if bp_id not in docs:
        raise Refused(f"no blueprint {bp_id}")
    doc = docs[bp_id]
    want = sorted({s["ref"]["digest"] for s in doc.get("skills", [])})
    return {
        "format": BUNDLE_FORMAT,
        "digest": digests[bp_id],
        "blueprint": mod.canonical(doc).decode("utf-8"),
        "artifacts": {h: base64.b64encode(artifacts[h]).decode() for h in want},
        "signatures": [],
    }


def message(digest):
    return f"{BUNDLE_FORMAT}\n{digest}".encode()


def _openssl(args):
    return subprocess.run(["openssl", *args], capture_output=True)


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
    raw = b64decode(public_b64, "a trusted key")
    if len(raw) != 32:
        raise Refused("a trusted key is not a 32-byte Ed25519 public key")
    sig = b64decode(sig_b64, "a signature")
    if len(sig) != 64:
        return False
    pem = "-----BEGIN PUBLIC KEY-----\n" + base64.b64encode(SPKI_ED25519 + raw).decode() + "\n-----END PUBLIC KEY-----\n"
    with tempfile.TemporaryDirectory() as t:
        paths = {n: os.path.join(t, n) for n in ("k", "m", "s")}
        for n, data in (("k", pem.encode()), ("m", msg), ("s", sig)):
            with open(paths[n], "wb") as f:
                f.write(data)
        r = _openssl(["pkeyutl", "-verify", "-pubin", "-inkey", paths["k"], "-rawin", "-in", paths["m"], "-sigfile", paths["s"]])
    return r.returncode == 0


def listings_of(mod, bundle):
    """The skill listings a verified bundle installs, derived, never read from it."""
    doc, _ = mod.parse(bundle["blueprint"])
    return [skill_listing(s["ref"]["listing"], s["ref"]["version"], base64.b64decode(bundle["artifacts"][s["ref"]["digest"]]), doc["metadata"])
            for s in doc.get("skills", [])]


def verify_bundle(mod, bundle, trusted):
    """Refused with the first problem, or the key ids that signed it."""
    if not isinstance(bundle, dict) or bundle.get("format") != BUNDLE_FORMAT:
        raise Refused(f"not a {BUNDLE_FORMAT} bundle")
    if set(bundle) != {"format", "digest", "blueprint", "artifacts", "signatures"}:
        raise Refused("a bundle holds exactly format, digest, blueprint, artifacts and signatures")
    text, artifacts, sigs = bundle["blueprint"], bundle["artifacts"], bundle["signatures"]
    if not isinstance(text, str) or not isinstance(artifacts, dict) or not isinstance(sigs, list) or not isinstance(bundle["digest"], str):
        raise Refused("blueprint must be its canonical text, artifacts an object, signatures a list and digest a string")
    # The blueprint travels as text and is judged as text: duplicate members,
    # fractions and lone surrogates would not survive a JSON round trip.
    errors = mod.validate_text(text)
    if errors:
        raise Refused(f"the blueprint is invalid: {errors[0].code} {errors[0].where}: {errors[0].msg}")
    doc, _ = mod.parse(text)
    if mod.canonical(doc) != text.encode("utf-8"):
        raise Refused("the blueprint is not in canonical form")
    if sha256(text.encode("utf-8")) != bundle["digest"]:
        raise Refused(f"the blueprint has digest {sha256(text.encode('utf-8'))}, not {bundle['digest']}")
    want = {s["ref"]["digest"] for s in doc.get("skills", [])}
    if set(artifacts) != want:
        raise Refused("the bundle's artifacts are not exactly the ones its blueprint pins")
    for h, b64 in artifacts.items():
        data = b64decode(b64, f"artifact {h}")
        if sha256(data) != h:
            raise Refused(f"artifact filed under {h} hashes to {sha256(data)}")
    listings_of(mod, bundle)  # every artifact is a skill this registry would publish, under the name it is pinned as
    if not isinstance(trusted, list) or not all(isinstance(k, dict) and isinstance(k.get("keyId"), str) for k in trusted):
        raise Refused("the keyring must be a list of { keyId, publicKey }")
    keys = {k["keyId"]: k.get("publicKey") for k in trusted}
    signed, bad = [], False
    for s in sigs:
        if not isinstance(s, dict):
            raise Refused("each signature must be an object")
        if s.get("alg") != "ed25519" or s.get("keyId") not in keys:
            continue
        if _verify_sig(keys[s["keyId"]], message(bundle["digest"]), s.get("sig")):
            signed.append(s["keyId"])
        else:
            bad = True
    if not signed:
        if bad:
            raise Refused("a trusted key's signature does not match this bundle")
        raise Refused("bundle is unsigned" if not sigs else "no signature from a trusted key")
    return signed


# ── main ──────────────────────────────────────────────────

def _no_duplicates(pairs):
    keys = [k for k, _ in pairs]
    if len(keys) != len(set(keys)):
        raise Refused(f"duplicate member in JSON: {sorted(k for k in keys if keys.count(k) > 1)[0]}")
    return dict(pairs)


def _read(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f, object_pairs_hook=_no_duplicates)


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
        b = _read(argv[1])
        signed = verify_bundle(mod, b, _read(argv[2]).get("keys"))
        print(f"ok {b['digest']} signed by {', '.join(signed)}")
        return
    if argv[:1] == ["--check"] and (len(argv) == 1 or (len(argv) == 3 and argv[1] == "--base")):
        n = check(mod, argv[2] if len(argv) == 3 else None)
        print(f"{n} published versions intact; catalog current")
        return
    files, _ = render(mod)
    if argv:
        raise Refused("usage: see the docstring at the top of scripts/blueprints.py")
    for path, data in files.items():
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        print(f"wrote {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    try:
        main(sys.argv[1:])
    except Refused as e:
        print(f"blueprints: {e}", file=sys.stderr)
        sys.exit(1)
