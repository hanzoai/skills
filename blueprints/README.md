# Blueprints

Starter workspaces, published in the platform's own formats: each is a
HIP-1471 WorkspaceBlueprint (`workspace.hanzo.ai/v1`), the artifact of a
HIP-1335 `pack` listing, and every skill it carries is a HIP-1335 `skill`
listing pinned by the sha256 of its SKILL.md.

| name | modes | default | needs |
| --- | --- | --- | --- |
| `personal` | local, hybrid, sovereign, cloud | local | nothing |
| `business` | hybrid, sovereign, cloud | cloud | — (carries Personal's skills itself) |

Install, update, rollback and uninstall are the platform's, not this
repository's: `hanzo workspace plan|apply|rollback` against `/v1/workspace`
(HIP-1471 section 9; hanzoai/cli#109 locally, hanzo-inc/cloud#1050 in the
cloud), and skills land through the marketplace ledger (HIP-1335). This
repository is where the documents, listings and signed bundles come from.

## A source

`<id>/blueprint.json` is the WorkspaceBlueprint with the digests left out.
`python3 scripts/blueprints.py` fills them in, validates with the HIP's
reference implementation, and writes `public/blueprints/` and
`public/listings/`. It needs `HANZO_HIPS`, a hanzoai/hips checkout at the
commit the script pins, and refuses:

- a skill Hanzo's right to redistribute is not established for (see the top
  of the script), or one with files a one-SKILL.md listing would drop;
- a document HIP-1471 rejects (its WB codes are in the message);
- a changed listing or blueprint at a version already in
  `public/blueprints/registry.json`, a published version whose served file
  is gone or changed, and (in CI, `--check --base HEAD^1`) a row the base
  branch published that is missing or different. Published versions never
  change; bump the version in the source.

These are skill packs: they name no agents, models or routines yet. Those
arrive with the first agent and its model (hanzoai/bot#95,
hanzoai/engine#163); until then the skills are guidance an agent follows.

## The offline bundle

`hanzo-blueprint-bundle/1`: the blueprint, every artifact's bytes, and
detached Ed25519 signatures over `"hanzo-blueprint-bundle/1\n" + digest`. The
blueprint pins every artifact, so one signature covers every byte. Listing
manifests are not carried; a verifier derives each from the signed blueprint
and the artifact's own bytes, so there is nothing unsigned to alter. Needs
OpenSSL 3 (`pkeyutl -rawin`). The full definition is at the top of
`scripts/blueprints.py`; `tests/fixtures/blueprint-bundle/` is a signed vector
with its public key (its private key was deleted after signing) for other
runtimes to check themselves against.

    python3 scripts/blueprints.py bundle personal personal.bundle.json
    python3 scripts/blueprints.py sign personal.bundle.json <ed25519 key.pem> <key id>
    python3 scripts/blueprints.py verify personal.bundle.json keys.json

No Hanzo release key exists yet, and none will ever be in this repository.
Until one is made and its public keyring published, nothing here is signed
for customers.

## Undo

A published version is never edited or withdrawn by changing it. To stop
offering one, remove its source and its files under `public/`, and keep its
row in `registry.json` so the version can never be reused for other bytes.
