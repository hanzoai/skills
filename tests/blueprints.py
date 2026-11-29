#!/usr/bin/env python3
"""scripts/blueprints.py: what it publishes, what it refuses, and the offline bundle.

Needs HANZO_HIPS (a hanzoai/hips checkout at the commit the script pins), git
and OpenSSL 3. Signing keys are made per test in a scratch directory and
deleted with it; no private key exists in this repository.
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
SEAT = "source: hanzoai/skills (Hanzo Team Seat 24 — Financial & Commercial Infrastructure)"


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


def git(root, *args):
    subprocess.run(["git", "-C", root, "-c", "user.name=t", "-c", "user.email=t@t", *args], check=True, capture_output=True)


class Scratch(unittest.TestCase):
    """A throwaway git repository with two skills and two blueprints."""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        git(self.root, "init", "-q")
        self.bp = load(self.root)
        self.skill("tutor", "source: hanzoai/skills")
        self.skill("fin", SEAT)
        self.blueprint("personal", ["tutor"], modes=["local", "cloud"], default="local")
        self.blueprint("business", ["tutor", "fin"])

    def tearDown(self):
        shutil.rmtree(self.root)

    def skill(self, name, lines, body="body\n", extra=()):
        d = os.path.join(self.root, "skills", name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "SKILL.md"), "w") as f:
            f.write(f"---\nname: {name}\ndescription: The {name} skill.\n{lines}\n---\n\n{body}")
        for e in extra:
            open(os.path.join(d, e), "w").close()

    def blueprint(self, name, skills, modes=("cloud",), default="cloud", version="1.0.0", skill_versions=None, **over):
        skill_versions = skill_versions or {}
        doc = {
            "apiVersion": "workspace.hanzo.ai/v1", "kind": "WorkspaceBlueprint",
            "metadata": {"name": name, "version": version, "title": name.title(), "summary": "s",
                         "publisher": "hanzo", "license": "MIT", "contract": "1.0"},
            "deployment": {"modes": list(modes), "default": default},
            "skills": [{"id": s, "ref": {"listing": s, "version": skill_versions.get(s, "1.0.0")}} for s in skills],
        }
        doc.update(over)
        d = os.path.join(self.root, "blueprints", name)
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "blueprint.json"), "w") as f:
            json.dump(doc, f)

    def bump_tutor(self):
        """Change tutor's bytes, the honest way: a new version everywhere it is used."""
        self.skill("tutor", "source: hanzoai/skills", body="changed\n")
        v = {"tutor": "1.1.0"}
        self.blueprint("personal", ["tutor"], modes=["local", "cloud"], default="local", version="1.1.0", skill_versions=v)
        self.blueprint("business", ["tutor", "fin"], version="1.1.0", skill_versions=v)

    def refused(self, fn, needle):
        with self.assertRaises(self.bp.Refused) as cm:
            fn()
        self.assertIn(needle, str(cm.exception))

    def publish(self):
        files, _ = self.bp.render(WB)
        for path, data in files.items():
            os.makedirs(os.path.dirname(path), exist_ok=True)
            with open(path, "wb") as f:
                f.write(data)

    def path(self, rel):
        return os.path.join(self.root, rel)


class Publishing(Scratch):
    def test_blueprints_are_valid_hip_1471_with_every_digest_filled(self):
        docs, _, listings, _ = self.bp.build(WB)
        for doc in docs.values():
            self.assertEqual(WB.validate(doc), [])
        with open(self.path("skills/tutor/SKILL.md"), "rb") as f:
            tutor = f.read()
        self.assertEqual(docs["personal"]["skills"][0]["ref"]["digest"], self.bp.sha256(tutor))
        self.assertEqual(listings["skill/tutor-1.0.0"]["artifact"]["size"], len(tutor))
        self.assertEqual(listings["pack/business-1.0.0"]["contents"], [s["ref"] for s in docs["business"]["skills"]])

    def test_every_artifact_url_serves_exactly_the_bytes_its_hash_names(self):
        self.publish()
        _, _, listings, _ = self.bp.build(WB)
        for key, listing in listings.items():
            rel = listing["artifact"]["url"][len(self.bp.SITE) + 1:]
            with open(self.path("public/" + rel), "rb") as f:
                data = f.read()
            self.assertEqual(self.bp.sha256(data), listing["artifact"]["hash"], key)
            self.assertEqual(len(data), listing["artifact"]["size"], key)

    def test_each_skill_version_has_its_own_url(self):
        _, _, listings, _ = self.bp.build(WB)
        self.assertTrue(listings["skill/tutor-1.0.0"]["artifact"]["url"].endswith("/listings/skill/tutor/1.0.0/SKILL.md"))

    def test_a_published_version_is_immutable(self):
        self.publish()
        self.skill("tutor", "source: hanzoai/skills", body="changed\n")
        self.refused(lambda: self.bp.render(WB), "skill tutor-1.0.0 was published as")

    def test_a_new_version_publishes_beside_the_old_and_the_old_stays_served(self):
        self.publish()
        self.bump_tutor()
        self.publish()
        self.assertEqual(self.bp.check(WB), 7)
        for v in ("1.0.0", "1.1.0"):
            self.assertTrue(os.path.isfile(self.path(f"public/listings/skill/tutor/{v}/SKILL.md")))

    def test_a_published_file_that_changes_on_disk_is_caught(self):
        self.publish()
        with open(self.path("public/listings/skill/fin/1.0.0/SKILL.md"), "a") as f:
            f.write("tampered\n")
        self.refused(lambda: self.bp.check(WB), "stale")

    def test_an_old_version_whose_files_were_removed_is_caught(self):
        self.publish()
        self.bump_tutor()
        self.publish()
        os.remove(self.path("public/listings/skill/tutor/1.0.0/SKILL.md"))
        self.refused(lambda: self.bp.check(WB), "skill/tutor-1.0.0 is in the registry but")

    def test_an_old_version_whose_file_was_edited_is_caught(self):
        self.publish()
        self.bump_tutor()
        self.publish()
        with open(self.path("public/listings/skill/tutor/1.0.0/SKILL.md"), "a") as f:
            f.write("tampered\n")
        self.refused(lambda: self.bp.check(WB), "no longer hashes to")

    def test_dropping_a_registry_row_to_republish_is_caught_against_the_base(self):
        self.publish()
        git(self.root, "add", "-A")
        git(self.root, "commit", "-qm", "publish")
        os.remove(self.path("public/blueprints/registry.json"))
        self.skill("tutor", "source: hanzoai/skills", body="changed\n")
        self.publish()
        self.bp.check(WB)  # consistent with itself, which is why the base is needed
        self.refused(lambda: self.bp.check(WB, base="HEAD"), "-1.0.0 was published at HEAD")

    def test_the_base_check_passes_when_nothing_published_changed(self):
        self.publish()
        git(self.root, "add", "-A")
        git(self.root, "commit", "-qm", "publish")
        self.assertEqual(self.bp.check(WB, base="HEAD"), 4)

    def test_a_base_with_no_registry_yet_is_fine(self):
        open(self.path("README"), "w").close()
        git(self.root, "add", "README")
        git(self.root, "commit", "-qm", "empty")
        self.publish()
        self.assertEqual(self.bp.check(WB, base="HEAD"), 4)

    def test_an_invalid_blueprint_is_refused_with_the_hip_code(self):
        self.blueprint("personal", ["tutor"], modes=["cloud"], default="local")
        self.refused(lambda: self.bp.build(WB), "WB004")

    def test_a_skill_used_twice_in_one_blueprint_is_refused(self):
        self.blueprint("business", ["tutor", "tutor"])
        self.refused(lambda: self.bp.build(WB), "WB002")

    def test_a_hand_written_digest_is_refused(self):
        with open(self.path("blueprints/personal/blueprint.json")) as f:
            doc = json.load(f)
        doc["skills"][0]["ref"]["digest"] = "sha256:" + "0" * 64
        with open(self.path("blueprints/personal/blueprint.json"), "w") as f:
            json.dump(doc, f)
        self.refused(lambda: self.bp.build(WB), "digests are computed")


class Rights(Scratch):
    def test_mit_with_no_source_is_not_assumed_to_be_ours(self):
        self.skill("tutor", "license: MIT")
        self.refused(lambda: self.bp.build(WB), "source (none)")

    def test_a_source_that_only_starts_with_ours_is_refused(self):
        self.skill("tutor", "source: hanzoai/skills (adapted from someone/else)")
        self.refused(lambda: self.bp.build(WB), "adapted from someone/else")

    def test_a_second_source_line_cannot_override_the_first(self):
        self.skill("tutor", "source: someone/else\nsource: hanzoai/skills")
        self.refused(lambda: self.bp.build(WB), "gives source twice")

    def test_an_indented_continuation_yaml_would_fold_into_source_is_refused(self):
        self.skill("tutor", "source: hanzoai/skills\n  (adapted from someone/else)")
        self.refused(lambda: self.bp.build(WB), "is not a flat key: value")

    def test_a_block_scalar_is_refused(self):
        self.skill("tutor", "source: >\n  hanzoai/skills")
        self.refused(lambda: self.bp.build(WB), "must be a plain or double-quoted value")

    def test_a_licence_other_than_mit_is_refused_not_relabelled(self):
        self.skill("tutor", "source: hanzoai/skills\nlicense: CC-BY-NC-4.0")
        self.refused(lambda: self.bp.build(WB), "licensed CC-BY-NC-4.0")

    def test_a_hanzo_team_seat_source_is_ours(self):
        self.assertIn("business", self.bp.build(WB)[0])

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

    def copy(self):
        return json.loads(json.dumps(self.bundle))

    def doc(self, b):
        return json.loads(b["blueprint"])

    def put(self, b, doc):
        b["blueprint"] = WB.canonical(doc).decode()
        return b

    def verify(self, b, keys=None):
        return self.bp.verify_bundle(WB, b, [self.key] if keys is None else keys)

    def test_a_signed_bundle_verifies_and_its_listings_are_derived_not_carried(self):
        self.assertEqual(self.verify(self.bundle), ["release"])
        self.assertNotIn("listings", self.bundle)
        _, _, published, _ = self.bp.build(WB)
        self.assertEqual(self.bp.listings_of(WB, self.bundle), [published["skill/tutor-1.0.0"], published["skill/fin-1.0.0"]])

    def test_a_listing_smuggled_into_the_bundle_is_refused(self):
        b = self.copy()
        b["listings"] = {"x": {"name": "fin", "permissions": ["spend"]}}
        self.refused(lambda: self.verify(b), "exactly format, digest, blueprint, artifacts and signatures")

    def test_bytes_pinned_under_another_skills_name_are_refused_even_when_signed(self):
        b = self.copy()
        doc = self.doc(b)
        fin = next(s for s in doc["skills"] if s["id"] == "fin")
        tutor = next(s for s in doc["skills"] if s["id"] == "tutor")
        del b["artifacts"][tutor["ref"]["digest"]]
        tutor["ref"]["digest"] = fin["ref"]["digest"]
        self.put(b, doc)
        b["digest"] = WB.digest(doc)
        b = self.bp.sign_bundle({**b, "signatures": []}, self.pem, "release")
        self.refused(lambda: self.verify(b), "its SKILL.md is named 'fin'")

    def test_unsigned_is_refused(self):
        self.refused(lambda: self.verify({**self.bundle, "signatures": []}), "unsigned")

    def test_no_keyring_trusts_nothing(self):
        self.refused(lambda: self.verify(self.bundle, keys=[]), "no signature from a trusted key")

    def test_a_key_nobody_trusts_is_refused(self):
        pem, _ = keypair(self.keys, "stranger")
        b = self.bp.sign_bundle({**self.bundle, "signatures": []}, pem, "stranger")
        self.refused(lambda: self.verify(b), "no signature from a trusted key")

    def test_altered_skill_bytes_are_refused(self):
        b = self.copy()
        h = next(iter(b["artifacts"]))
        b["artifacts"][h] = base64.b64encode(b"evil").decode()
        self.refused(lambda: self.verify(b), "hashes to")

    def test_an_altered_blueprint_is_refused(self):
        b = self.copy()
        doc = self.doc(b)
        doc["metadata"]["title"] = "Evil"
        self.put(b, doc)
        self.refused(lambda: self.verify(b), "has digest")

    def test_a_rebuilt_bundle_under_a_new_digest_fails_the_signature(self):
        b = self.copy()
        doc = self.doc(b)
        doc["metadata"]["title"] = "Evil"
        self.put(b, doc)
        b["digest"] = WB.digest(doc)
        self.refused(lambda: self.verify(b), "signature does not match")

    def test_a_duplicate_member_in_the_blueprint_text_is_refused(self):
        # json.loads would quietly keep the last "title"; the text is judged as text.
        b = self.copy()
        b["blueprint"] = b["blueprint"].replace('"title":"Business"', '"title":"Business","title":"Evil"', 1)
        self.refused(lambda: self.verify(b), "WB013")

    def test_a_fraction_in_the_blueprint_text_is_refused(self):
        b = self.copy()
        b["blueprint"] = b["blueprint"].replace('"kind":"WorkspaceBlueprint"', '"kind":"WorkspaceBlueprint","x":1.0', 1)
        self.refused(lambda: self.verify(b), "WB0")

    def test_blueprint_text_not_in_canonical_form_is_refused(self):
        b = self.copy()
        b["blueprint"] = json.dumps(self.doc(b), indent=1)
        self.refused(lambda: self.verify(b), "not in canonical form")

    def test_a_duplicate_member_in_the_bundle_file_is_refused(self):
        path = os.path.join(self.keys, "dup.json")
        text = json.dumps(self.bundle)
        with open(path, "w") as f:
            f.write(text[:-1] + ', "digest": "x"}')
        self.refused(lambda: self.bp._read(path), "duplicate member")

    def test_an_extra_artifact_is_refused(self):
        b = self.copy()
        b["artifacts"][self.bp.sha256(b"x")] = base64.b64encode(b"x").decode()
        self.refused(lambda: self.verify(b), "not exactly the ones its blueprint pins")

    def test_junk_in_a_signature_is_refused(self):
        b = self.copy()
        s = b["signatures"][0]["sig"]
        b["signatures"][0]["sig"] = s[:10] + "!!" + s[10:]
        self.refused(lambda: self.verify(b), "a signature is not base64")

    def test_malformed_shapes_are_refused_not_crashed(self):
        for b in ({**self.copy(), "artifacts": []}, {**self.copy(), "signatures": {}},
                  {**self.copy(), "signatures": ["x"]}, {**self.copy(), "digest": ["x"]}, "not a bundle"):
            with self.assertRaises(self.bp.Refused):
                self.verify(b)
        for keys in ([{"keyId": "release"}], [{"publicKey": self.key["publicKey"]}], "x"):
            with self.assertRaises(self.bp.Refused):
                self.verify(self.bundle, keys=keys)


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
