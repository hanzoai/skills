#!/usr/bin/env bash
# The real blueprints, end to end, the way a customer gets them: built from
# this checkout, signed, copied as one file, installed with no network,
# installed again, refused when altered, uninstalled.
#
#   tests/blueprints-e2e.sh <skill-cli.js>
#
# The signing key is made here, lives only in a scratch directory, and is
# deleted on exit. It proves the bundles install; it is not Hanzo's release
# key, and nothing it signs is published.
set -euo pipefail

cli=$(realpath "${1:?usage: blueprints-e2e.sh <path to @hanzo/skill dist/cli.js>}")
repo=$(cd "$(dirname "$0")/.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
skill() { node "$cli" "$@"; }
dirs=(--skills-dir "$work/skills" --state-dir "$work/state")

node --input-type=module -e '
import crypto from "node:crypto"; import fs from "node:fs";
const k = crypto.generateKeyPairSync("ed25519");
fs.writeFileSync(process.argv[1] + "/key.pem", k.privateKey.export({ format: "pem", type: "pkcs8" }), { mode: 0o600 });
const x = Buffer.from(k.publicKey.export({ format: "jwk" }).x, "base64url").toString("base64");
fs.writeFileSync(process.argv[1] + "/keys.json", JSON.stringify({ keys: [{ keyId: "ci-ephemeral", publicKey: x }] }));
' "$work"

python3 "$repo/scripts/blueprints.py" build "$work/manifests"
for id in personal business; do
  skill blueprint pack "$work/manifests/$id.json" --root "$repo" --out "$work/$id.bundle.json"
  if skill blueprint verify "$work/$id.bundle.json" --trust "$work/keys.json"; then
    echo "::error::an unsigned $id bundle verified"; exit 1
  fi
  skill blueprint sign "$work/$id.bundle.json" --key "$work/key.pem" --key-id ci-ephemeral
  skill blueprint verify "$work/$id.bundle.json" --trust "$work/keys.json"
done
rm "$work/key.pem"

# An altered copy is refused.
python3 - "$work/personal.bundle.json" "$work/tampered.bundle.json" <<'PY'
import base64, json, sys
b = json.load(open(sys.argv[1]))
p = next(iter(b["files"]))
b["files"][p] = base64.b64encode(b"altered\n").decode()
json.dump(b, open(sys.argv[2], "w"))
PY
if skill blueprint verify "$work/tampered.bundle.json" --trust "$work/keys.json"; then
  echo "::error::a tampered bundle verified"; exit 1
fi

# Unapproved permissions are refused; approved, it installs.
if skill blueprint install "$work/personal.bundle.json" --trust "$work/keys.json" --mode local "${dirs[@]}"; then
  echo "::error::installed without approving its permissions"; exit 1
fi
skill blueprint install "$work/personal.bundle.json" --trust "$work/keys.json" --mode local --grant files.read "${dirs[@]}"
test -s "$work/skills/personal/skills/summarize-meeting/SKILL.md"
test -s "$work/skills/personal/blueprints/NOTICE"
skill blueprint install "$work/personal.bundle.json" --trust "$work/keys.json" --mode local --grant files.read "${dirs[@]}" \
  | grep -q "Already installed; nothing to change."

# Business is not local, and needs Personal.
if skill blueprint install "$work/business.bundle.json" --trust "$work/keys.json" --mode local --grant files.read,files.write "${dirs[@]}"; then
  echo "::error::business installed in local mode"; exit 1
fi
skill blueprint install "$work/business.bundle.json" --trust "$work/keys.json" --mode hybrid --grant files.read,files.write "${dirs[@]}"
skill blueprint list "${dirs[@]}"

skill blueprint uninstall business "${dirs[@]}"
skill blueprint uninstall personal "${dirs[@]}"
test ! -e "$work/skills/personal"
test ! -e "$work/skills/business"
test -z "$(ls -A "$work/state")"
echo "blueprints: built, signed, refused when altered, installed, idempotent, uninstalled clean"
