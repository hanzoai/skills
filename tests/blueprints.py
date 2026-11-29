#!/usr/bin/env python3
"""The blueprint sources may only carry skills whose rights are established.

Runs scripts/blueprints.py against a scratch repository so each refusal is
exercised on its own, then once against this repository's real sources.
"""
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


def load(root):
    spec = importlib.util.spec_from_file_location("blueprints_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.ROOT = root
    mod.SRC = os.path.join(root, "blueprints")
    mod.OUT = os.path.join(root, "public", "blueprints")
    return mod


def skill(root, name, frontmatter, extra=None):
    d = os.path.join(root, "skills", name)
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "SKILL.md"), "w") as f:
        f.write("---\n" + "\n".join(f"{k}: {v}" for k, v in frontmatter.items()) + "\n---\n\nbody\n")
    for fname in extra or []:
        open(os.path.join(d, fname), "w").close()


def blueprint(root, include, **over):
    bp = {
        "apiVersion": "hanzo.ai/blueprint/v1", "kind": "WorkspaceBlueprint", "id": "personal", "version": "1.0.0",
        "title": "Personal", "description": "d", "license": "MIT",
        "source": {"repository": "https://github.com/hanzoai/skills", "path": "blueprints/personal"},
        "notices": [], "requires": {"engine": ">=1.0.0 <2.0.0"}, "deploymentModes": ["local"],
        "dependencies": [], "permissions": [], "workspace": {}, "migrations": [], "include": include,
    }
    bp.update(over)
    d = os.path.join(root, "blueprints", bp["id"])
    os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, "blueprint.json"), "w") as f:
        json.dump(bp, f)


class Rights(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp()
        os.makedirs(os.path.join(self.root, "blueprints"))
        open(os.path.join(self.root, "blueprints", "NOTICE"), "w").close()

    def tearDown(self):
        shutil.rmtree(self.root)

    def refused(self, needle):
        mod = load(self.root)
        with self.assertRaises(SystemExit):
            from io import StringIO
            err, sys.stderr = sys.stderr, StringIO()
            try:
                mod.load_sources()
            finally:
                captured, sys.stderr = sys.stderr.getvalue(), err
        self.assertIn(needle, captured)

    def test_hanzo_skill_is_accepted(self):
        skill(self.root, "fin", {"name": "fin", "source": "hanzoai/skills (Seat 24)"})
        skill(self.root, "tutor", {"name": "tutor", "license": "MIT"})
        blueprint(self.root, ["skills/fin", "skills/tutor"])
        self.assertEqual(load(self.root).load_sources()[0]["_skills"], ["fin", "tutor"])

    def test_upstream_skill_needs_its_notice(self):
        skill(self.root, "nda", {"name": "nda", "source": "phuryn/pm-skills"})
        blueprint(self.root, ["skills/nda"])
        self.refused("include blueprints/NOTICE")

    def test_upstream_skill_with_notice_is_accepted(self):
        skill(self.root, "nda", {"name": "nda", "source": "phuryn/pm-skills"})
        blueprint(self.root, ["blueprints/NOTICE", "skills/nda"])
        self.assertEqual(load(self.root).load_sources()[0]["_skills"], ["nda"])

    def test_skill_with_its_own_licence_is_refused(self):
        skill(self.root, "art", {"name": "art", "license": "Apache-2.0. Copyright Anthropic, PBC."}, ["LICENSE.txt"])
        blueprint(self.root, ["skills/art"])
        self.refused("carries its own LICENSE.txt")

    def test_unknown_provenance_is_refused(self):
        skill(self.root, "weather", {"name": "weather"})
        blueprint(self.root, ["skills/weather"])
        self.refused("rights are not established")

    def test_unknown_upstream_is_refused(self):
        skill(self.root, "pricing", {"name": "pricing", "source": "Cesarjoquin/Marketing-Skills"})
        blueprint(self.root, ["skills/pricing"])
        self.refused("rights are not established")

    def test_path_outside_the_repository_is_refused(self):
        blueprint(self.root, ["../etc"])
        self.refused("relative path inside the repository")

    def test_build_fields_in_a_source_are_refused(self):
        skill(self.root, "fin", {"name": "fin", "source": "hanzoai/skills"})
        blueprint(self.root, ["skills/fin"], source={"repository": "r", "path": "blueprints/personal", "commit": "a" * 40})
        self.refused("stamped by the build")

    def test_unknown_mode_is_refused(self):
        skill(self.root, "fin", {"name": "fin", "source": "hanzoai/skills"})
        blueprint(self.root, ["skills/fin"], deploymentModes=["sovereign"])
        self.refused("deploymentModes")

    def test_dependency_on_a_missing_blueprint_is_refused(self):
        skill(self.root, "fin", {"name": "fin", "source": "hanzoai/skills"})
        blueprint(self.root, ["skills/fin"], dependencies=[{"id": "nope", "version": ">=1.0.0"}])
        self.refused("not a blueprint here")


class ThisRepository(unittest.TestCase):
    def test_sources_are_valid_and_catalog_is_current(self):
        r = subprocess.run([sys.executable, SCRIPT, "--check"], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)

    def test_catalog_lists_modes_for_every_blueprint(self):
        with open(os.path.join(HERE, "public", "blueprints", "index.json")) as f:
            cat = json.load(f)
        ids = {b["id"]: b for b in cat["blueprints"]}
        self.assertEqual(sorted(ids), ["business", "personal"])
        self.assertEqual(ids["personal"]["deploymentModes"], ["local", "hybrid", "cloud", "self-hosted"])
        self.assertNotIn("local", ids["business"]["deploymentModes"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
