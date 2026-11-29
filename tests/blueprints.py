#!/usr/bin/env python3
"""scripts/blueprints.py: what it publishes, what it refuses, and the offline bundle.

Needs HANZO_HIPS (a hanzoai/hips checkout at the commit the script pins) and
openssl. Signing keys are made per test in a scratch directory and deleted with
it; no private key exists in this repository.
"""
import base64
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPT = os.path.join(HERE, "scripts", "blueprints.py")


def load(root=None):
    spec = importlib.util.spec_from_file_location("blueprints_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if root:
        mod.ROOT = root
        mod.SRC = os.path.join(root, "blueprints")
        mod.PUBLIC = os.path.join(root, "public")
    return mod


BP = load()
WB = BP.wb()


def keypair(d, name="k"):
    pem = os.path.join(d, f"{name}.pem")
    subprocess.run(["openssl", "genpkey", "-algorithm", "ed25519", "-out", pem], check=True, capture_output=True)
    der = subprocess.run(["openssl", "pkey", "-in", pem, "-pubout", "-outform", "DER"], check=True, capture_output=True).stdout
    return pem, {"keyId": name, "publicKey": base64.b64encode(der[-32:]).decode()}


class Scratch(unittest.TestCase):
    """A throwaway repository with two skills and two blueprints."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.bp = load(self.root)
        self.skill("tutor", "source: hanzoai/skills")
        self.skill("fin", "source: hanzoai/skills (Hanzo Team Seat 24 — Financial & Commercial Infrastructure)")
        self.blueprint("personal", ["tutor"], modes=["local", "cloud"], default="local")
        self.blueprint("business", ["fin"], deps=[("personal", "1.0.0")])

    def tearDown(self):
        shutil.rmtree(self.root)

    def skill(self, name, line, body="body\n", extra=()):
        d = os.path.join(self.root, "skills", name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "SKILL.md"), "w") as f:
            f.write(f"---\nname: {name}\ndescription: The {name} skill.\n{line}\n---\n\n{body}")
        for e in extra:
            open(os.path.join(d, e), "w").close()

    def blueprint(self, name, skills, modes=("cloud",), default="cloud", deps=(), version="1.0.0", **over):
        doc = {
            "apiVersion": "workspace.hanzo.ai/v1", "kind": "WorkspaceBlueprint",
            "metadata": {"name": name, "version": version, "title": name.title(), "summary": "s",
                         "publisher": "hanzo", "license": "MIT", "contract": "1.0"},
            "deployment": {"modes": list(modes), "default": default},
            "skills": [{"id": s, "ref": {"listing": s, "version": "1.0.0"}} for s in skills],
        }
        if deps:
            doc["dependencies"] = [{"blueprint": b, "version": v} for b, v in deps]
        doc.update(over)
        d = os.path.join(self.root, "blueprints", name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "blueprint.json"), "w") as f:
            json.dump(doc, f)

    def refused(self, fn, needle):
        with self.assertRaises(self.bp.Refused) as cm:
            fn()
        self.assertIn(needle, str(cm.exception))

    def publish(self):
        for path, text in self.bp.render(WB).items():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "w") as f:
                f.write(text)


class Publishing(Scratch):
    def test_blueprints_are_valid_hip_1471_with_every_digest_filled(self):
        docs, digests, listings, _ = self.bp.build(WB)
        for doc in docs.values():
            self.assertEqual(WB.validate(doc), [])
        self.assertEqual(docs["business"]["dependencies"][0]["digest"], digests["personal"])
        tutor = open(os.path.join(self.root, "skills/tutor/SKILL.md"), "rb").read()
        self.assertEqual(docs["personal"]["skills"][0]["ref"]["digest"], self.bp.sha256(tutor))
        self.assertEqual(listings["pack/personal-1.0.0"]["artifact"]["hash"], digests["personal"])
        self.assertEqual(listings["skill/tutor-1.0.0"]["artifact"]["size"], len(tutor))

    def test_a_published_version_is_immutable(self):
        self.publish()
        self.skill("tutor", "source: hanzoai/skills", body="changed\n")
        self.refused(lambda: self.bp.render(WB), "skill tutor-1.0.0 was published as")

    def test_a_new_version_publishes_beside_the_old(self):
        self.publish()
        self.skill("tutor", "source: hanzoai/skills", body="changed\n")
        with open(os.path.join(self.root, "blueprints/personal/blueprint.json")) as f:
            doc = json.load(f)
        doc["skills"][0]["ref"]["version"] = "1.1.0"
        doc["metadata"]["version"] = "1.1.0"
        with open(os.path.join(self.root, "blueprints/personal/blueprint.json"), "w") as f:
            json.dump(doc, f)
        self.blueprint("business", ["fin"], deps=[("personal", "1.1.0")], version="1.1.0")
        files = self.bp.render(WB)
        reg = json.loads(files[os.path.join(self.root, "public/blueprints/registry.json")])["published"]
        self.assertIn("skill/tutor-1.0.0", reg)
        self.assertIn("skill/tutor-1.1.0", reg)

    def test_an_invalid_blueprint_is_refused_with_the_hip_code(self):
        self.blueprint("personal", ["tutor"], modes=["cloud"], default="local")
        self.refused(lambda: self.bp.build(WB), "WB004")

    def test_a_dependency_pinned_at_the_wrong_version_is_refused(self):
        self.blueprint("business", ["fin"], deps=[("personal", "2.0.0")])
        self.refused(lambda: self.bp.build(WB), "pins personal 2.0.0")

    def test_a_dependency_cycle_is_refused(self):
        self.blueprint("personal", ["tutor"], deps=[("business", "1.0.0")])
        self.refused(lambda: self.bp.build(WB), "cycle")

    def test_a_hand_written_digest_is_refused(self):
        self.blueprint("personal", ["tutor"])
        with open(os.path.join(self.root, "blueprints/personal/blueprint.json")) as f:
            doc = json.load(f)
        doc["skills"][0]["ref"]["digest"] = "sha256:" + "0" * 64
        with open(os.path.join(self.root, "blueprints/personal/blueprint.json"), "w") as f:
            json.dump(doc, f)
        self.refused(lambda: self.bp.build(WB), "digests are computed")


class Rights(Scratch):
    def test_unknown_provenance_is_refused(self):
        self.skill("tutor", "")
        self.refused(lambda: self.bp.build(WB), "right to redistribute it is not established")

    def test_mit_with_no_source_is_not_assumed_to_be_ours(self):
        self.skill("tutor", "license: MIT")
        self.refused(lambda: self.bp.build(WB), "source (none)")

    def test_a_source_that_only_starts_with_ours_is_refused(self):
        self.skill("tutor", "source: hanzoai/skills (adapted from someone/else)")
        self.refused(lambda: self.bp.build(WB), "adapted from someone/else")

    def test_a_second_source_line_cannot_override_the_first(self):
        self.skill("tutor", "source: someone/else\nsource: hanzoai/skills")
        self.refused(lambda: self.bp.build(WB), "gives source twice")

    def test_a_hanzo_team_seat_source_is_ours(self):
        self.skill("tutor", "source: hanzoai/skills (Hanzo Team Seat 24 — Financial & Commercial Infrastructure)")
        self.assertIn("personal", self.bp.build(WB)[0])

    def test_an_outside_upstream_is_refused(self):
        self.skill("tutor", "source: phuryn/pm-skills")
        self.refused(lambda: self.bp.build(WB), "source phuryn/pm-skills")

    def test_a_skill_with_its_own_licence_file_is_refused(self):
        self.skill("tutor", "source: hanzoai/skills", extra=["LICENSE.txt"])
        self.refused(lambda: self.bp.build(WB), "files beyond SKILL.md")

    def test_a_skill_with_files_a_listing_would_drop_is_refused(self):
        self.skill("tutor", "source: hanzoai/skills", extra=["reference.md"])
        self.refused(lambda: self.bp.build(WB), "files beyond SKILL.md")


class Bundle(Scratch):
    def setUp(self):
        super().setUp()
        self.keys = tempfile.mkdtemp()
        self.pem, self.key = keypair(self.keys, "release")
        self.bundle = self.bp.sign_bundle(self.bp.make_bundle(WB, "business"), self.pem, "release")

    def tearDown(self):
        shutil.rmtree(self.keys)
        super().tearDown()

    def verify(self, b, keys=None):
        return self.bp.verify_bundle(WB, b, [self.key] if keys is None else keys)

    def test_a_signed_bundle_carries_its_dependencies_and_verifies(self):
        self.assertEqual(self.verify(self.bundle), ["release"])
        self.assertEqual(len(self.bundle["blueprints"]), 2)
        self.assertEqual(len(self.bundle["artifacts"]), 2)

    def test_unsigned_is_refused(self):
        self.refused(lambda: self.verify({**self.bundle, "signatures": []}), "unsigned")

    def test_no_keyring_trusts_nothing(self):
        self.refused(lambda: self.verify(self.bundle, keys=[]), "no signature from a trusted key")

    def test_a_key_nobody_trusts_is_refused(self):
        pem, _ = keypair(self.keys, "stranger")
        b = self.bp.sign_bundle({**self.bundle, "signatures": []}, pem, "stranger")
        self.refused(lambda: self.verify(b), "no signature from a trusted key")

    def test_altered_skill_bytes_are_refused(self):
        b = json.loads(json.dumps(self.bundle))
        h = next(iter(b["artifacts"]))
        b["artifacts"][h] = base64.b64encode(b"evil").decode()
        self.refused(lambda: self.verify(b), "hashes to")

    def test_an_altered_blueprint_is_refused(self):
        b = json.loads(json.dumps(self.bundle))
        b["blueprints"][b["digest"]]["metadata"]["title"] = "Evil"
        self.refused(lambda: self.verify(b), "has digest")

    def test_a_rebuilt_bundle_under_a_new_digest_fails_the_signature(self):
        b = json.loads(json.dumps(self.bundle))
        doc = b["blueprints"].pop(b["digest"])
        doc["metadata"]["title"] = "Evil"
        b["digest"] = WB.digest(doc)
        b["blueprints"][b["digest"]] = doc
        self.refused(lambda: self.verify(b), "signature does not match")

    def test_a_missing_dependency_is_refused(self):
        b = json.loads(json.dumps(self.bundle))
        dep = b["blueprints"][b["digest"]]["dependencies"][0]["digest"]
        del b["blueprints"][dep]
        self.refused(lambda: self.verify(b), "is not in the bundle")

    def test_an_extra_artifact_is_refused(self):
        b = json.loads(json.dumps(self.bundle))
        data = b"extra"
        b["artifacts"][self.bp.sha256(data)] = base64.b64encode(data).decode()
        self.refused(lambda: self.verify(b), "not exactly the ones its blueprints pin")

    def test_a_listing_that_misdescribes_its_artifact_is_refused(self):
        b = json.loads(json.dumps(self.bundle))
        h = next(iter(b["listings"]))
        b["listings"][h]["artifact"]["size"] += 1
        self.refused(lambda: self.verify(b), "does not describe its artifact")


class ThisRepository(unittest.TestCase):
    def test_sources_valid_and_everything_published_is_current(self):
        r = subprocess.run([sys.executable, SCRIPT, "--check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_catalog_lists_modes(self):
        with open(os.path.join(HERE, "public", "blueprints", "index.json")) as f:
            cat = {b["name"]: b for b in json.load(f)["blueprints"]}
        self.assertEqual(sorted(cat), ["business", "personal"])
        self.assertEqual(cat["personal"]["deploymentModes"], ["local", "hybrid", "sovereign", "cloud"])
        self.assertNotIn("local", cat["business"]["deploymentModes"])

    def test_the_published_signed_vector_verifies(self):
        d = os.path.join(HERE, "tests", "fixtures", "blueprint-bundle")
        with open(os.path.join(d, "personal.bundle.json")) as f:
            b = json.load(f)
        with open(os.path.join(d, "keys.json")) as f:
            keys = json.load(f)["keys"]
        self.assertEqual(BP.verify_bundle(WB, b, keys), ["vector-2026-11"])
        b["signatures"][0]["sig"] = base64.b64encode(bytes(64)).decode()
        with self.assertRaises(BP.Refused):
            BP.verify_bundle(WB, b, keys)


if __name__ == "__main__":
    unittest.main(verbosity=2)
